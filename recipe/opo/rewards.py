# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import copy
import base64
import logging
import re
from typing import Any

import requests
from omegaconf import open_dict
from PIL import Image

import verl.utils.torch_functional as verl_F
from recipe.opo.crop_feedback import read_source_rgb
from recipe.opo.judge_client import request_verdict, FatalJudgeError
from recipe.opo.judge_prompts import EVIDENCE_JUDGE_PROMPT
from recipe.opo.prompt_modes import (
    DEFAULT_PROMPT_MODE,
    build_user_content,
    get_system_prompt_for_mode,
    get_tool_config_path_for_mode,
    normalize_prompt_mode,
)
from recipe.opo.prompts import OPO_FORMAT_INSTRUCTION, think_start_tag, think_end_tag
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)

EVIDENCE_LABEL_TO_REWARD = {
    "insufficient": -1.0,
    "partial": 0.0,
    "sufficient": 1.0,
}


def _extract_answer_text(solution_str: str) -> tuple[str, bool]:
    is_format_error = False

    count_think_1 = solution_str.count(think_start_tag)
    count_think_2 = solution_str.count(think_end_tag)
    if count_think_1 != count_think_2:
        is_format_error = True

    answer_text = ""
    predict_no_think = solution_str.split(think_end_tag)[-1].strip() if think_end_tag in solution_str else solution_str.strip()

    count_answer_1 = predict_no_think.count("<answer>")
    count_answer_2 = predict_no_think.count("</answer>")
    if count_answer_1 != count_answer_2:
        is_format_error = True

    answer_match = re.search(r"<answer>(.*?)</answer>", predict_no_think, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip()
    else:
        is_format_error = True
        tool_response_match = re.search(
            r"</tool_response>\s*assistant\s*\n(.*?)$",
            predict_no_think,
            re.DOTALL | re.MULTILINE,
        )
        if tool_response_match:
            answer_text = tool_response_match.group(1).strip()
        elif think_end_tag in solution_str:
            remaining_content = predict_no_think
            remaining_content = re.sub(r"<tool_call>.*?</tool_call>", "", remaining_content, flags=re.DOTALL)
            remaining_content = re.sub(r"<tool_response>.*?</tool_response>", "", remaining_content, flags=re.DOTALL)
            remaining_content = re.sub(r"\b(user|assistant)\b", "", remaining_content)
            answer_text = remaining_content.strip()
        else:
            answer_text = solution_str.strip()

    answer_text = answer_text.strip()
    if not answer_text:
        is_format_error = True
        answer_text = solution_str.strip()

    return answer_text, is_format_error


def _has_rewarded_tool_usage(extra_info: dict[str, Any]) -> bool:
    # Only the tool executor supplies these serialized crop images.
    crops = extra_info.get("evidence_crops")
    if not isinstance(crops, list):
        return False
    return any(
        isinstance(crop, dict)
        and crop.get("context_delivered") is True
        and isinstance(crop.get("image_png_bytes"), bytes)
        and bool(crop["image_png_bytes"])
        for crop in crops
    )


def _compute_final_reward(solution_str: str, ground_truth: str, extra_info: dict[str, Any]) -> dict[str, Any]:
    answer_text, is_format_error = _extract_answer_text(solution_str)
    question_text = extra_info.get("question", "")

    system_prompt = (
        "You are an expert evaluator. Your task is to determine if a model's answer is semantically equivalent to a "
        "provided standard answer, given a specific question.\n"
        "Your evaluation must be strict. The model's answer is only correct if it fully matches the meaning of the "
        "standard answer.\n"
        'You must provide your final judgement as a single word: either "CORRECT" or "INCORRECT". Do not provide '
        "any explanation or other text."
    )
    user_prompt = (
        f"I will provide a question, a standard answer, and a model's answer. You must evaluate if the model's "
        f"answer is correct.\n\n"
        f"---\n"
        f"**Example 1:**\n"
        f"[Question]: Is the countertop tan or blue?\n"
        f"[Standard Answer]: The countertop is tan.\n"
        f"[Model's Answer]: tan\n"
        f"[Your Judgement]: CORRECT\n"
        f"---\n"
        f"**Example 2:**\n"
        f"[Question]: Is the man phone both blue and closed?\n"
        f"[Standard Answer]: Yes, the man phone is both blue and closed.\n"
        f"[Model's Answer]: No.\n"
        f"[Your Judgement]: INCORRECT\n"
        f"---\n"
        f"**Task:**\n"
        f"[Question]: {question_text}\n"
        f"[Standard Answer]: {ground_truth}\n"
        f"[Model's Answer]: {answer_text}\n"
        f"[Your Judgement]:"
    )

    has_tool_usage = _has_rewarded_tool_usage(extra_info)

    try:
        response = request_verdict(f"{system_prompt}\n\n{user_prompt}")
    except (requests.exceptions.RequestException, ValueError, RuntimeError, KeyError, IndexError, TypeError) as e:
        if isinstance(e, FatalJudgeError):
            raise
        logger.warning("Judge API request failed: %s", e)
        return {
            "final_reward": 0.0,
            "acc_reward": 0.0,
            "tool_reward": 0.0,
            "format_reward": -1.0 if is_format_error or not answer_text or len(answer_text) >= 1000 else 0.0,
            "answer_text": answer_text,
            "judge_failed": True,
            "has_tool_usage": has_tool_usage,
            "is_format_error": is_format_error,
        }

    if re.search(r"\bCORRECT\b", response, re.IGNORECASE):
        acc_reward = 1.0
    elif re.search(r"\bINCORRECT\b", response, re.IGNORECASE):
        acc_reward = 0.0
    else:
        logger.warning(
            "Judgement format error. Expected 'CORRECT' or 'INCORRECT'. Response=%r Model Answer=%r Ground Truth=%r",
            response,
            answer_text,
            ground_truth,
        )
        raise RuntimeError("Final judge returned an invalid label")

    if len(answer_text) >= 1000:
        acc_reward = 0.0
        is_format_error = True

    tool_reward = 1.0 if has_tool_usage and acc_reward > 0.5 else 0.0
    format_reward = -1.0 if is_format_error else 0.0

    if is_format_error or not answer_text:
        logger.debug(
            "Format issue detected: solution=%r extracted_answer=%r format_error=%s tool_usage=%s",
            solution_str[:200],
            answer_text,
            is_format_error,
            has_tool_usage,
        )

    return {
        "final_reward": 0.8 * acc_reward + 0.2 * format_reward + 1.2 * tool_reward,
        "acc_reward": acc_reward,
        "tool_reward": tool_reward,
        "format_reward": format_reward,
        "answer_text": answer_text,
        "judge_failed": False,
        "has_tool_usage": has_tool_usage,
        "is_format_error": is_format_error,
    }


def _parse_evidence_label(response_text: str) -> str:
    label = str(response_text).strip().lower()
    if label not in EVIDENCE_LABEL_TO_REWARD:
        raise ValueError("Unexpected evidence label; content suppressed")
    return label


def _judge_crop_evidence(question_text: str, ground_truth: str, image_url: str) -> str:
    query = (
        f"Question: {question_text}\n"
        f"Ground-truth answer: {ground_truth}\n"
        "Output exactly one label."
    )
    query = EVIDENCE_JUDGE_PROMPT + "\n\n" + query
    return _parse_evidence_label(request_verdict(query, image=image_url))


def _score_evidence_crops(
    *,
    question_text: str,
    ground_truth: str,
    evidence_crops: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for crop_idx, crop in enumerate(evidence_crops):
        source_crop_idx = crop.get("_source_crop_idx", crop_idx)
        image_png_bytes = crop.get("image_png_bytes")
        if not isinstance(image_png_bytes, (bytes, bytearray)) or not image_png_bytes:
            continue
        try:
            image_url = "data:image/png;base64," + base64.b64encode(bytes(image_png_bytes)).decode("ascii")
            label = _judge_crop_evidence(question_text, ground_truth, image_url)
        except (requests.exceptions.RequestException, ValueError, RuntimeError, KeyError, TypeError) as exc:
            if isinstance(exc, FatalJudgeError):
                raise
            logger.warning("Evidence judge failed for crop %s: %s", source_crop_idx, exc)
            continue
        results.append(
            {
                "crop_idx": source_crop_idx,
                "label": label,
                "reward": EVIDENCE_LABEL_TO_REWARD[label],
                "branch_event_id": crop.get("branch_event_id"),
                "img_idx": crop.get("img_idx"),
                "bbox": crop.get("bbox"),
            }
        )
    return results


def _local_evidence_crops(evidence_crops: list[dict[str, Any]], local_adv: dict[str, Any]) -> list[dict[str, Any]]:
    """Select the single delivered observation corresponding to the supervised tool action."""
    event_id = local_adv.get("event_id")
    target_id = local_adv.get("crop_id")
    if not event_id or not target_id:
        return []
    matches = [
        dict(crop, _source_crop_idx=index)
        for index, crop in enumerate(evidence_crops)
        if crop.get("context_delivered") is True
        and crop.get("branch_event_id") == event_id
        and crop.get("crop_id") == target_id
    ]
    return matches if len(matches) == 1 else []


class CustomRLHFDataset(RLHFDataset):
    def __init__(self, data_files, tokenizer, config, processor=None, max_samples: int = -1):
        prompt_mode = normalize_prompt_mode(config.get("prompt_mode", DEFAULT_PROMPT_MODE))
        configured_tool_path = config.get("tool_config_path")
        with open_dict(config):
            config.prompt_mode = prompt_mode
            if not configured_tool_path:
                config.tool_config_path = str(get_tool_config_path_for_mode(prompt_mode))
        self.prompt_mode = prompt_mode
        super().__init__(data_files=data_files, tokenizer=tokenizer, config=config, processor=processor, max_samples=max_samples)

    def _replace_media_placeholders(self, example: dict) -> list[dict]:
        messages: list = example[self.prompt_key]
        images = example.pop(self.image_key, None) or []
        video_key = getattr(self, "video_key", "videos")
        videos = example.pop(video_key, None) or []

        image_offset, video_offset = 0, 0
        for message in messages:
            if not images and not videos:
                continue

            content = message["content"]
            if not isinstance(content, str):
                continue

            content_list = []
            segments = re.split(r"(<image>|<video>)", content)
            segments = [segment for segment in segments if segment]
            for segment in segments:
                if segment == "<image>":
                    assert image_offset < len(images), f"image_offset {image_offset} >= len(images) {len(images)}"
                    image = images[image_offset]
                    if isinstance(image, Image.Image):
                        content_list.append({"type": "image", "image": read_source_rgb(image)})
                    elif isinstance(image, dict):
                        image_dict = dict(image)
                        if "bytes" in image_dict:
                            image_dict["image"] = read_source_rgb(image_dict["bytes"])
                        content_list.append({"type": "image", **image_dict})
                    else:
                        raise TypeError(f"image must be dict or PIL.Image, unsupported image type: {type(image)}")
                    image_offset += 1
                elif segment == "<video>":
                    assert video_offset < len(videos), f"video_offset {video_offset} >= len(videos) {len(videos)}"
                    content_list.append({"type": "video", **videos[video_offset]})
                    video_offset += 1
                else:
                    content_list.append({"type": "text", "text": segment})
            message["content"] = content_list

        assert image_offset == len(images), f"image_offset {image_offset} != len(images) {len(images)}"
        assert video_offset == len(videos), f"video_offset {video_offset} != len(videos) {len(videos)}"
        return messages

    def _build_messages(self, example: dict):
        prompt = example[self.prompt_key]
        if not prompt:
            raise ValueError("Prompt is empty.")

        user_content = None
        for message in prompt:
            if message.get("role") == "user":
                user_content = copy.deepcopy(message.get("content", ""))
                break
        if user_content is None:
            user_content = copy.deepcopy(prompt[-1].get("content", ""))
        if isinstance(user_content, (str, list)):
            user_content = build_user_content(
                user_content=user_content,
                format_instruction=OPO_FORMAT_INSTRUCTION,
                prompt_mode=self.prompt_mode,
            )

        opo_example = dict(example)
        opo_example[self.prompt_key] = [
            {
                "role": "system",
                # The custom chat template will inject tool descriptions separately.
                "content": get_system_prompt_for_mode(self.prompt_mode),
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]
        return self._replace_media_placeholders(opo_example)

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe[item]
        images = []
        row_dict_images = row_dict.get(self.image_key, None)
        if row_dict_images:
            images = [read_source_rgb(image["bytes"]) for image in row_dict_images]
        messages = self._build_messages(row_dict)

        if self.processor is not None:
            apply_kwargs = {"add_generation_prompt": True, "tokenize": False}
            if self.tool_schemas is not None:
                apply_kwargs["tools"] = self.tool_schemas
            raw_prompt = self.processor.apply_chat_template(messages, **apply_kwargs)
            model_inputs = self.processor(text=[raw_prompt], images=images, return_tensors="pt")

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            if "second_per_grid_ts" in model_inputs:
                model_inputs.pop("second_per_grid_ts")

        else:
            apply_kwargs = {"add_generation_prompt": True, "tokenize": False}
            if self.tool_schemas is not None:
                apply_kwargs["tools"] = self.tool_schemas
            raw_prompt = self.tokenizer.apply_chat_template(messages, **apply_kwargs)
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        # get prompts with chat template
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt  # array of strings

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = build_tools_kwargs_for_images(images)
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["agent_name"] = "tool_agent"
        return row_dict


def build_tools_kwargs_for_images(images: list[Image.Image]) -> dict[str, Any]:
    if not images:
        raise ValueError("OPO requires at least one image for image_zoom_in_tool.")
    return {
        "image_zoom_in_tool": {
            "create_kwargs": {
                "images": [read_source_rgb(image) for image in images],
            }
        }
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info=None,
) -> dict[str, Any]:
    """
    Compute OPO reward components and return the combined reward dict.

    `score` is the global reward used by PPO/GRPO.
    `local_reward` is the local scalar used by OPO `local_hard_global_soft`.
    The global reward excludes evidence reward. Evidence judging is
    performed only for crops tied to the current local OPO branch event.
    """

    reward_context = dict(extra_info or {})
    question_text = str(reward_context.get("question", "") or "")
    evidence_crops = reward_context.get("evidence_crops")
    if not isinstance(evidence_crops, list):
        evidence_crops = []
    opo_info = reward_context.get("opo_info")
    local_adv = opo_info.get("local_adv") if isinstance(opo_info, dict) else None
    if not isinstance(local_adv, dict):
        local_adv = {}
    local_event_id = local_adv.get("event_id")
    local_evidence_crops = _local_evidence_crops(evidence_crops, local_adv)
    invalid_tool_turn = (
        isinstance(opo_info, dict)
        and opo_info.get("invalid_tool_turn") is True
    )
    if invalid_tool_turn:
        answer_text, _ = _extract_answer_text(solution_str)
        final_reward_info = {
            "final_reward": -0.2,
            "acc_reward": 0.0,
            "tool_reward": 0.0,
            "format_reward": -1.0,
            "answer_text": answer_text,
            "judge_failed": False,
            "has_tool_usage": _has_rewarded_tool_usage(reward_context),
            "is_format_error": True,
        }
    else:
        final_reward_info = _compute_final_reward(solution_str, ground_truth, reward_context)
    local_evidence_results = _score_evidence_crops(
        question_text=question_text,
        ground_truth=ground_truth,
        evidence_crops=local_evidence_crops,
    )
    local_evidence = local_evidence_results[0] if local_evidence_results else None
    if local_evidence is not None:
        local_evidence_source = "event_match"
    elif local_evidence_crops:
        local_evidence_source = "judge_failed"
    else:
        local_evidence_source = "event_missing" if local_event_id else "global_fallback"

    global_valid = not final_reward_info["judge_failed"]
    components = [
        0.8 * final_reward_info["acc_reward"],
        0.2 * final_reward_info["format_reward"],
        1.2 * final_reward_info["tool_reward"],
    ]
    component_valid = [global_valid, True, global_valid]
    final_reward = sum(value for value, valid in zip(components, component_valid) if valid)
    evidence_valid = not local_event_id or local_evidence is not None
    local_evidence_reward = float(local_evidence["reward"]) if local_evidence is not None else 0.0

    return {
        **final_reward_info,
        "score": final_reward,
        "invalid_tool_turn": invalid_tool_turn,
        "final_reward": final_reward,
        "evidence_num_crops": len(evidence_crops),
        "local_reward": local_evidence_reward,
        "local_evidence_reward": local_evidence_reward,
        "local_evidence_label": local_evidence["label"] if local_evidence is not None else None,
        "local_evidence_crop_idx": local_evidence["crop_idx"] if local_evidence is not None else None,
        "local_evidence_scored_crops": len(local_evidence_crops),
        "local_evidence_source": local_evidence_source,
        "local_evidence_event_id": local_event_id,
        "global_reward_valid": global_valid,
        "local_reward_valid": evidence_valid,
        "reward_components": components,
        "reward_component_valid": component_valid,
        "local_reward_components": [local_evidence_reward],
        "local_reward_component_valid": [evidence_valid],
        "judge_evidence_attempted": len(local_evidence_crops),
        "judge_evidence_failed": len(local_evidence_crops) - len(local_evidence_results),
    }
