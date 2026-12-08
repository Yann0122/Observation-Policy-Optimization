"""Shared prompt, model loading and crop logic for V* and HR-Bench."""

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from recipe.opo.crop_feedback import (
    build_tool_response_message,
    build_tool_response_print_message,
    INVALID_CROP_MESSAGE,
    crop_argument_error,
    image_index_error,
    qwen3vl_crop_box,
    normalized_bbox_to_pixels,
    crop_and_resize_qwen3vl,
)
from recipe.opo.prompts import OPO_FORMAT_INSTRUCTION
from recipe.opo.prompt_modes import (
    DEFAULT_PROMPT_MODE,
    build_question_prompt as build_mode_question_prompt,
    get_system_prompt_for_mode,
    normalize_prompt_mode,
)


ABC_MAP = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F"}

OPO_CONFIG_PATH = PROJECT_ROOT / "configs/opo_8b.yaml"


def load_training_chat_template() -> str:
    with open(OPO_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["actor_rollout_ref"]["model"]["custom_chat_template"]


OPO_CHAT_TEMPLATE = load_training_chat_template()

START_TOKEN = "<tool_call>"
END_TOKEN = "</tool_call>"


def parse_json_like(text: str) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return None


def _parse_crop_request(response):
    """Return a parsed tool call, a retryable error, or neither for ordinary text."""
    _, opening, tail = response.partition(START_TOKEN)
    raw, closing, _ = tail.partition(END_TOKEN)
    if not opening or not closing:
        return None, None
    raw = raw.strip()
    obj = parse_json_like(raw)
    if obj is None:
        return None, None
    if obj.get("name") != "image_zoom_in_tool":
        return None, "Error: Unknown tool. Use image_zoom_in_tool."
    arguments = obj.get("arguments")
    error = crop_argument_error(arguments)
    if error:
        return None, error
    return {
        "bbox_2d": [float(value) for value in arguments["bbox_2d"]],
        "img_idx": int(arguments["img_idx"]),
    }, None


def build_question_prompt(
    question: str,
    options: List[str],
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> str:
    return build_mode_question_prompt(
        question=question,
        options=options,
        format_instruction=OPO_FORMAT_INSTRUCTION,
        prompt_mode=prompt_mode,
        abc_map=ABC_MAP,
    )


def prepare_first_image(image: Image.Image, processor, prompt_mode: str) -> Image.Image:
    """Use the same first-turn PIL view that the rollout sends to its visual processor."""
    normalize_prompt_mode(prompt_mode)
    from qwen_vl_utils import fetch_image

    return fetch_image({"image": image}, image_patch_size=processor.image_processor.patch_size)


def build_initial_messages(
    image: Image.Image,
    question: str,
    options: List[str],
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> List[Dict[str, Any]]:
    prompt = build_question_prompt(question, options, prompt_mode=prompt_mode)
    return [
        {"role": "system", "content": get_system_prompt_for_mode(prompt_mode)},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def build_initial_print_messages(
    question: str,
    options: List[str],
    prompt_mode: str = DEFAULT_PROMPT_MODE,
) -> List[Dict[str, Any]]:
    prompt = build_question_prompt(question, options, prompt_mode=prompt_mode)
    return [
        {"role": "system", "content": get_system_prompt_for_mode(prompt_mode)},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def configure_processor_for_opo(processor) -> None:
    processor.chat_template = OPO_CHAT_TEMPLATE
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.chat_template = OPO_CHAT_TEMPLATE


def load_vlm_model(model_path: Path, dtype: Any, trust_remote_code: bool):
    from transformers import AutoConfig
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if config.model_type != "qwen3_vl":
        raise ValueError(f"Expected a Qwen3-VL checkpoint, got {config.model_type!r}")
    return Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
    )


def append_crop_turn(response, messages, crop_images, *, print_messages=None):
    """Append an attempted call and its receipt. Return True/False for success/failure, None for no call."""
    call, error = _parse_crop_request(response)
    if call is None and error is None:
        return None

    crop = None
    if call is not None:
        idx = call["img_idx"]
        if not 0 <= idx < len(crop_images):
            error = image_index_error(idx, len(crop_images))
        else:
            image = crop_images[idx]
            coords = normalized_bbox_to_pixels(call["bbox_2d"], image.width, image.height)
            box = qwen3vl_crop_box(coords, image.width, image.height)
            if box is None:
                error = INVALID_CROP_MESSAGE
            else:
                crop = crop_and_resize_qwen3vl(image, box)

    if error is not None:
        reply = printed = {"role": "tool", "content": error}
    else:
        crop_images.append(crop)
        reply = build_tool_response_message(crop)
        printed = build_tool_response_print_message()
    messages.extend([{"role": "assistant", "content": response}, reply])
    if print_messages is not None:
        print_messages.append(printed)
    return crop is not None
