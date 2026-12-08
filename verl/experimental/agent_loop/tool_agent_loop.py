# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import asyncio
import io
import json
import logging
import math
import os
import re
from copy import deepcopy
from enum import Enum
from itertools import groupby
from typing import Any, Optional
from uuid import uuid4

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AsyncLLMServerManager,
    DictConfigWrap,
    register,
)
from verl.experimental.agent_loop.tool_parser import FunctionCall, HermesToolParser, ToolParser
from verl.tools.schemas import ToolResponse
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput
from recipe.opo.crop_feedback import has_valid_crop_label
from recipe.opo.prompts import think_end_tag, think_start_tag

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

TOOL_CALL_START_TOKEN = "<tool_call>"
TOOL_CALL_END_TOKEN = "</tool_call>"
_THINK_BLOCK = re.compile(re.escape(think_start_tag) + r".*?" + re.escape(think_end_tag), re.DOTALL)
_SUBMITTED_ANSWER = re.compile(r"<answer>.*?</answer>", re.DOTALL)
# Qwen3-VL configures both im_end and endoftext as EOS.
_TOOL_TURN_END = re.compile(r"(?:\s|<\|im_end\|>|<\|endoftext\|>)*")


def bounded_sampling_params(params, *, response_limit, used_response_tokens, prefix_tokens=0):
    result = dict(params)
    remaining = max(0, response_limit - used_response_tokens - prefix_tokens)
    requested = result.pop("max_new_tokens", result.pop("max_tokens", remaining))
    result["max_new_tokens"] = max(0, min(int(requested), remaining))
    return result


class AgentState(Enum):
    PENDING = "pending"
    GENERATING = "generating"
    PROCESSING_TOOLS = "processing_tools"
    TERMINATED = "terminated"


def _message_image_sources(messages):
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image":
                if item.get("image") is not None:
                    yield item["image"]
                elif item.get("bytes") is not None or item.get("path"):
                    yield item
            elif item.get("type") == "image_url":
                url = item.get("image_url")
                yield url["url"] if isinstance(url, dict) else url


class AgentData:
    """Encapsulates all state variables for the agent loop. AgentData is passed to tool calling in case that
    tool may need to access full history state. User can store any tool session data in `extra_fields`."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        image_data: list[Image.Image],
        video_data: list[tuple[torch.Tensor, dict[str, Any]]],
        metrics: dict[str, Any],
        request_id: str,
        tools_kwargs: dict[str, Any],
        original_crop_images: tuple[Image.Image, ...] = (),
    ):
        self.messages = messages
        self.image_data = image_data
        self.original_crop_images = original_crop_images
        self.video_data = video_data
        self.metrics = metrics
        self.request_id = request_id
        self.tools_kwargs = tools_kwargs

        # State variables
        self.prompt_ids: list[int] = []
        self.response_ids: list[int] = []
        self.response_mask: list[int] = []
        self.response_logprobs: list[float] = []
        self.turn_scores: list[float] = []
        self.tool_rewards: list[float] = []
        self.user_turns = 0
        self.assistant_turns = 0

        # Temporary state for tool calls
        self.tool_calls: list[FunctionCall] = []

        # Extra fields for dynamic addition, e.g., tool session data
        self.extra_fields: dict[str, Any] = {}

    @property
    def crop_images(self) -> list[Image.Image]:
        # The visible suffix contains only crops delivered to this particular rollout.
        visible = self.image_data or []
        return [*self.original_crop_images, *visible[len(self.original_crop_images):]]


@register("tool_agent")
class ToolAgentLoop(AgentLoopBase):
    def __init__(
        self,
        trainer_config: DictConfigWrap,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        super().__init__(trainer_config, server_manager, tokenizer, processor, **kwargs)
        config = trainer_config.config

        # Initialize tools from config file
        self.max_user_turns = config.actor_rollout_ref.rollout.multi_turn.max_user_turns
        self.max_assistant_turns = config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns
        self.max_parallel_calls = config.actor_rollout_ref.rollout.multi_turn.max_parallel_calls
        self.max_tool_response_length = config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length
        self.tool_response_truncate_side = config.actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side
        tool_config_path = config.actor_rollout_ref.rollout.multi_turn.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        self.tools = {tool.name: tool for tool in tool_list}
        self.qwen_tool_turn_boundary = (
            self.tokenizer.encode("<|im_end|>", add_special_tokens=False),
            self.tokenizer.encode("\n", add_special_tokens=False),
        )
        self.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]
        self.tool_parser = ToolParser.get_tool_parser(
            config.actor_rollout_ref.rollout.multi_turn.format, self.tokenizer
        )
        multi_turn = config.actor_rollout_ref.rollout.multi_turn
        self.opo_enable = bool(multi_turn.get("opo_enable", False))
        self.opo_sample_baseline_window_tokens = int(multi_turn.opo_sample_baseline_window_tokens)
        self.opo_top_logprobs_num = int(multi_turn.opo_top_logprobs_num)
        self.opo_partial_budget = int(multi_turn.opo_partial_budget)
        self.opo_initial_rollouts = int(multi_turn.opo_initial_rollouts)
        self.opo_sibling_iou_threshold = float(multi_turn.opo_sibling_iou_threshold)
        self.opo_sibling_max_attempt_multiplier = multi_turn.opo_sibling_max_attempt_multiplier
        self.opo_sibling_baseline_epsilon = float(multi_turn.opo_sibling_baseline_epsilon)
        self.opo_sibling_light_threshold = float(multi_turn.opo_sibling_light_threshold)
        self.opo_sibling_heavy_threshold = float(multi_turn.opo_sibling_heavy_threshold)
        if not math.isfinite(self.opo_sibling_baseline_epsilon) or self.opo_sibling_baseline_epsilon <= 0:
            raise ValueError("opo_sibling_baseline_epsilon must be finite and positive.")
        if not -math.inf < self.opo_sibling_light_threshold < self.opo_sibling_heavy_threshold < math.inf:
            raise ValueError("Sibling thresholds must be finite and satisfy light < heavy.")
        if (isinstance(self.opo_sibling_max_attempt_multiplier, bool)
                or not isinstance(self.opo_sibling_max_attempt_multiplier, int)
                or self.opo_sibling_max_attempt_multiplier < 1):
            raise ValueError("opo_sibling_max_attempt_multiplier must be a positive integer.")
        if not math.isfinite(self.opo_sibling_iou_threshold) or not 0 <= self.opo_sibling_iou_threshold <= 1:
            raise ValueError("opo_sibling_iou_threshold must be finite and in [0, 1].")

        self.response_length = config.actor_rollout_ref.rollout.response_length

    def _init_agent_data(
        self,
        *,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        videos: list[tuple[torch.Tensor, dict[str, Any]]],
        tools_kwargs: dict[str, Any],
        request_id: Optional[str] = None,
    ) -> AgentData:
        original_crop_images = ()
        zoom_tool = self.tools.get("image_zoom_in_tool")
        if zoom_tool is not None:
            create_kwargs = tools_kwargs.get("image_zoom_in_tool", {}).get("create_kwargs", {})
            if create_kwargs.get("images") is None and create_kwargs.get("image") is None:
                # Direct callers may supply their original image only in the raw chat.
                sources = list(_message_image_sources(messages))
                create_kwargs = {"images": sources} if sources else {}
            if create_kwargs:
                original_crop_images = tuple(zoom_tool._load_images_from_kwargs(create_kwargs))
                if len(original_crop_images) != len(images or []):
                    raise ValueError("Original crop sources must match the number of initial model images")
        agent_data = AgentData(
            messages=messages,
            image_data=images,
            video_data=videos,
            metrics={},
            request_id=request_id or uuid4().hex,
            tools_kwargs=tools_kwargs,
            original_crop_images=original_crop_images,
        )
        # `opo_info` is the persistent audit trail carried with each trajectory so later stages
        # can reconstruct where branching happened and which child came from which event.
        agent_data.extra_fields["opo_info"] = {
            "enabled": self.opo_enable,
            "score_mode": "sample_baseline_v2",
            "mode": "bbox_only",
            "local_adv": {
                "enabled": False,
                "event_id": None,
                "parent_request_id": None,
                "spans": {},
            },
            "branches": [],
            "generate_events": [],
            "lineage": {
                "request_id": agent_data.request_id,
                "root_request_id": agent_data.request_id,
                "parent_request_id": None,
                "branch_depth": 0,
                "is_branch_trajectory": False,
                "last_branch_event_id": None,
                "last_branch_stage": None,
            },
            "params": {
                "score_mode": "sample_baseline_v2",
                "partial_budget": self.opo_partial_budget,
                "sample_baseline_window_tokens": self.opo_sample_baseline_window_tokens,
                "sibling_filter": True,
                "sibling_iou_threshold": self.opo_sibling_iou_threshold,
                "sibling_max_attempt_multiplier": self.opo_sibling_max_attempt_multiplier,
                "sibling_baseline_epsilon": self.opo_sibling_baseline_epsilon,
                "sibling_light_threshold": self.opo_sibling_light_threshold,
                "sibling_heavy_threshold": self.opo_sibling_heavy_threshold,
            },
        }
        agent_data.extra_fields["used_tool"] = False
        return agent_data

    def _clone_agent_data(self, source: AgentData) -> AgentData:
        # Branches never mutate source pixels. Copying an 8K image for every sibling is costly.
        shared_pixels = {id(img): img for img in source.original_crop_images}
        if source.original_crop_images:
            shared_pixels.update(
                (id(img), img) for img in _message_image_sources(source.messages) if isinstance(img, Image.Image)
            )
        image_data = source.image_data
        if isinstance(image_data, list):
            image_data = list(image_data)
        video_data = source.video_data
        if isinstance(video_data, list):
            video_data = list(video_data)
        cloned = AgentData(
            messages=deepcopy(source.messages, shared_pixels.copy()),
            image_data=image_data,
            video_data=video_data,
            metrics={},
            request_id=uuid4().hex,
            tools_kwargs=deepcopy(source.tools_kwargs, shared_pixels.copy()),
            original_crop_images=source.original_crop_images,
        )
        cloned.prompt_ids = list(source.prompt_ids)
        cloned.response_ids = list(source.response_ids)
        cloned.response_mask = list(source.response_mask)
        cloned.response_logprobs = list(source.response_logprobs)
        cloned.turn_scores = list(source.turn_scores)
        cloned.tool_rewards = list(source.tool_rewards)
        cloned.user_turns = source.user_turns
        cloned.assistant_turns = source.assistant_turns
        cloned.tool_calls = deepcopy(source.tool_calls)
        cloned.extra_fields = deepcopy(source.extra_fields)
        opo_info = cloned.extra_fields.get("opo_info")
        if isinstance(opo_info, dict):
            lineage = dict(opo_info.get("lineage", {}) or {})
            lineage["request_id"] = cloned.request_id
            lineage["root_request_id"] = lineage.get("root_request_id") or source.request_id
            lineage["parent_request_id"] = source.request_id
            opo_info["lineage"] = lineage
            cloned.extra_fields["opo_info"] = opo_info
        return cloned

    async def _tracked_generate(
        self,
        agent_data: AgentData,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        request_id: Optional[str] = None,
        extra_branch: bool = False,
    ) -> Any:
        # Branch suffix prompts already contain a retained prefix that is not
        # yet in the snapshot's response_mask. Charge it to the same budget.
        params = bounded_sampling_params(
            sampling_params, response_limit=self.response_length,
            used_response_tokens=len(agent_data.response_mask),
            prefix_tokens=max(0, len(prompt_ids) - len(agent_data.prompt_ids)),
        )
        if params["max_new_tokens"] <= 0:
            return TokenOutput(token_ids=[], log_probs=[], top_logprobs=[])
        self._record_generate_event(agent_data, kind="extra_branch" if extra_branch else "standard")
        output = await self.server_manager.generate(
            request_id=request_id or agent_data.request_id,
            prompt_ids=prompt_ids,
            sampling_params=params,
            image_data=image_data,
            video_data=video_data,
        )
        return output

    @staticmethod
    def _make_branch_request_id(agent_data: AgentData, stage: str) -> str:
        return f"{agent_data.request_id}:{stage}:{uuid4().hex}"

    @staticmethod
    def _serialize_image_to_png_bytes(image: Image.Image) -> bytes:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()

    def _has_invalid_tool_turn(self, response_ids: list[int], response_mask: list[int]) -> bool:
        for generated, turn in groupby(zip(response_mask, response_ids, strict=True), key=lambda pair: pair[0]):
            if not generated:
                continue
            text = self.tokenizer.decode([token for _, token in turn], skip_special_tokens=False)
            for (start, end), _ in self.tool_parser.iter_tool_calls(text):
                if not _TOOL_TURN_END.fullmatch(text[end:]):
                    return True
                if _SUBMITTED_ANSWER.search(_THINK_BLOCK.sub("", text[:start])):
                    return True
        return False

    def _finalize_output(self, agent_data: AgentData) -> AgentLoopOutput:
        prompt_length = len(agent_data.prompt_ids) - len(agent_data.response_mask)
        response_ids = agent_data.prompt_ids[prompt_length:]
        prompt_ids = agent_data.prompt_ids[:prompt_length]
        multi_modal_data = {}
        if agent_data.image_data is not None:
            multi_modal_data["images"] = agent_data.image_data
        if agent_data.video_data is not None:
            multi_modal_data["videos"] = agent_data.video_data
        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=agent_data.response_mask[: self.response_length],
            multi_modal_data=multi_modal_data,
            response_logprobs=agent_data.response_logprobs[: self.response_length]
            if agent_data.response_logprobs
            else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=agent_data.metrics,
            extra_fields={},
        )
        opo_info = dict(agent_data.extra_fields.get("opo_info", {}))
        if self.opo_enable and isinstance(self.tool_parser, HermesToolParser):
            opo_info["invalid_tool_turn"] = self._has_invalid_tool_turn(output.response_ids, output.response_mask)
        output.extra_fields.update(
            {
                "turn_scores": agent_data.turn_scores,
                "tool_rewards": agent_data.tool_rewards,
                "opo_info": opo_info,
                "evidence_crops": agent_data.extra_fields.get("evidence_crops", []),
                "used_tool": bool(agent_data.extra_fields.get("used_tool", False)),
            }
        )
        return output

    def _record_generate_event(self, agent_data: AgentData, *, kind: str) -> None:
        opo_info = agent_data.extra_fields.setdefault("opo_info", {})
        opo_info.setdefault("generate_events", []).append({"event_id": uuid4().hex, "kind": kind})
        agent_data.extra_fields["opo_info"] = opo_info

    def _resolve_initial_rollouts(self, rollout_size: int) -> int:
        if rollout_size <= 0:
            return 1
        if self.opo_initial_rollouts > 0:
            return min(rollout_size, self.opo_initial_rollouts)
        return min(rollout_size, max(1, rollout_size // 2))

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])

        # extract images and videos from messages
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        tools_kwargs = kwargs.get("tools_kwargs", {})

        request_id = uuid4().hex
        agent_data = self._init_agent_data(
            messages=messages,
            images=images,
            videos=videos,
            tools_kwargs=tools_kwargs,
            request_id=request_id,
        )

        return await self._run_to_completion(agent_data, AgentState.PENDING, sampling_params)

    @rollout_trace_op
    async def run_opo_group(
        self, sampling_params: dict[str, Any], rollout_size: int, **kwargs
    ) -> list[AgentLoopOutput]:
        if rollout_size <= 1:
            return [await self.run(sampling_params, **kwargs)]

        messages = list(kwargs["raw_prompt"])
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        tools_kwargs = kwargs.get("tools_kwargs", {})

        template = self._init_agent_data(
            messages=messages,
            images=images,
            videos=videos,
            tools_kwargs=tools_kwargs,
        )
        base_rollouts = self._resolve_initial_rollouts(rollout_size)
        configured_partial_budget = (
            self.opo_partial_budget if self.opo_partial_budget > 0 else max(0, rollout_size - base_rollouts)
        )
        partial_budget = min(max(0, rollout_size - base_rollouts), max(0, configured_partial_budget))
        outputs: list[AgentLoopOutput] = []
        candidates: list[dict[str, Any]] = []

        base_tasks = [self._run_until_first_zoom_or_terminated(self._clone_agent_data(template), sampling_params)
                      for _ in range(base_rollouts)]
        base_results = await asyncio.gather(*base_tasks)
        for result in base_results:
            if result.get("candidate") is not None:
                candidates.append(result["candidate"])
            else:
                outputs.append(result["final_output"])

        return await self._complete_sibling_filtered_group(
            candidates, outputs, sampling_params, rollout_size, base_rollouts, partial_budget,
            **kwargs
        )

    async def _complete_sibling_filtered_group(
        self, candidates, outputs, sampling_params, rollout_size, base_rollouts, partial_budget,
        **kwargs
    ):
        """Reserve accepted-child targets, retry within a bounded cap, then complete/backfill.

        Each group reserves Z final-trajectory slots and may sample at most multiplier*Z proposals.
        Stop when Z candidates are accepted; unused reserved slots are filled by ordinary rollouts,
        not reassigned to other branch groups. Parallel rounds preserve greedy proposal order.
        """
        mu_q, sigma_q, fallback_count = self._compute_sample_baseline_stats(candidates)
        remaining_budget = partial_budget
        completion_tasks = []
        total_proposals = total_accepted = total_redundant = total_invalid = 0
        total_targets = total_attempt_limit = 0
        for candidate in candidates:
            parent = candidate["agent_data"]
            z_score = (candidate["h_box"] - mu_q) / sigma_q if sigma_q > 0 else 0.0
            requested = int(z_score >= self.opo_sibling_light_threshold) + int(
                z_score >= self.opo_sibling_heavy_threshold
            )
            # Reserve final child slots independently from proposal attempts. Do not refund targets.
            target_count = min(requested, remaining_budget)
            original = self._sibling_crop_spec(candidate["tool_call_info"], candidate["snapshot"])
            if original is None:
                target_count = 0
            remaining_budget -= target_count
            attempt_limit = target_count * self.opo_sibling_max_attempt_multiplier
            total_targets += target_count
            total_attempt_limit += attempt_limit
            info = parent.extra_fields.setdefault("opo_info", {})
            info.update({
                "sample_mu": mu_q, "sample_sigma": sigma_q,
                "sample_baseline_fallback_count": fallback_count,
                "base_rollouts_per_root": base_rollouts, "partial_budget_per_root": partial_budget,
                "partial_budget_used": partial_budget - remaining_budget,
                "h_img": candidate["h_img"], "h_box": candidate["h_box"],
                "e_score": candidate["h_box"], "z_score": z_score,
                "branch_tier": "heavy" if requested == 2 else ("light" if requested else "none"),
                "pre_bbox_prefix_token_count": candidate["prefix_token_count"],
                "sibling_filter": True, "sibling_iou_threshold": self.opo_sibling_iou_threshold,
                "branch_budget_unit": "accepted_child_targets", "sibling_target_count": target_count,
                "sibling_attempt_limit": attempt_limit,
                "sibling_filter_skip_reason": "invalid_original_crop" if original is None else None,
            })
            references = [original] if original is not None else []
            accepted = []
            decisions = []
            proposal_count = 0
            while len(accepted) < target_count and proposal_count < attempt_limit:
                round_size = min(target_count - len(accepted), attempt_limit - proposal_count)
                proposal_tasks = [self._prepare_sibling_proposal(candidate, parent, sampling_params)
                                  for _ in range(round_size)]
                proposals = await asyncio.gather(*proposal_tasks)
                proposal_count += len(proposals)
                for proposal in proposals:
                    crop = proposal["crop"]
                    iou = None
                    if crop is None:
                        reason = "invalid_observation"
                    elif proposal["state"] != AgentState.PROCESSING_TOOLS:
                        reason = "trajectory_limit"
                    else:
                        same_image = [ref for ref in references if ref["img_idx"] == crop["img_idx"]]
                        iou = max((self._compute_bbox_iou(crop["bbox"], ref["bbox"])
                                   for ref in same_image), default=0.0)
                        reason = "redundant" if iou > self.opo_sibling_iou_threshold else "accepted"
                    decision = {"proposal_index": len(decisions), "accepted": reason == "accepted", "reason": reason,
                                "redundancy_iou": iou, "crop": crop, "comparison_count": len(references)}
                    decisions.append(decision)
                    proposal["agent"].extra_fields.setdefault("opo_info", {})["sibling_decision"] = decision
                    if reason == "accepted":
                        references.append(crop)
                        accepted.append(proposal)
                    elif reason == "redundant":
                        total_redundant += 1
                    else:
                        total_invalid += 1
            info["sibling_decisions"] = decisions
            info["sibling_proposed_count"] = proposal_count
            info["sibling_accepted_count"] = len(accepted)
            info["sibling_rejected_count"] = proposal_count - len(accepted)
            total_proposals += proposal_count
            total_accepted += len(accepted)
            # A parent with no retained child has no meaningful local comparison group.
            if accepted:
                branch = self._record_branch_event(parent, {
                    "stage": "bbox", "trigger_uncertainty": candidate["h_box"],
                    "initial_uncertainty": mu_q, "entropy_delta": z_score, "z_score": z_score,
                    "branch_tier": info["branch_tier"],
                    "pre_bbox_prefix_token_count": candidate["prefix_token_count"],
                    "sibling_filter": True, "target_children": target_count,
                    "attempt_limit": attempt_limit, "proposed_children": proposal_count,
                    "accepted_children": len(accepted), "k": len(accepted) + 1,
                })
                event_id = branch["event_id"]
                self._set_local_adv_metadata(parent, await self._build_local_adv_metadata(
                    request_id=parent.request_id,
                    response_ids=candidate["output_token_ids"], tool_call_info=candidate["tool_call_info"],
                    response_offset=candidate["response_token_offset"], event_id=event_id,
                    parent_request_id=parent.request_id))
                for proposal in accepted:
                    child = proposal["agent"]
                    self._mark_branch_child(child, stage="bbox", event_id=event_id)
                    self._set_local_adv_metadata(child, await self._build_local_adv_metadata(
                        request_id=child.request_id,
                        response_ids=proposal["output"].token_ids, tool_call_info=proposal["tool_call_info"],
                        response_offset=candidate["response_token_offset"], event_id=event_id,
                        parent_request_id=parent.request_id))
            completion_tasks.append(self._run_to_completion(parent, AgentState.GENERATING, sampling_params))
            completion_tasks.extend(self._run_to_completion(proposal["agent"], proposal["state"], sampling_params)
                                    for proposal in accepted)

        backfill_count = rollout_size - len(outputs) - len(completion_tasks)
        assert backfill_count >= 0, "Sibling filtering exceeded the completed-trajectory budget."
        completion_tasks.extend(self.run(sampling_params, **kwargs) for _ in range(backfill_count))
        outputs.extend(await asyncio.gather(*completion_tasks))
        counters = {"sibling_targets_total": total_targets, "sibling_attempt_limit_total": total_attempt_limit,
                    "sibling_proposals_total": total_proposals, "sibling_accepted_total": total_accepted,
                    "sibling_redundant_total": total_redundant, "sibling_invalid_total": total_invalid}
        for output in outputs:
            info = output.extra_fields.setdefault("opo_info", {})
            info.update(counters)
            info.update({"global_backfill_count": backfill_count, "base_rollouts_per_root": base_rollouts,
                         "partial_budget_per_root": partial_budget, "branch_budget_unit": "accepted_child_targets",
                         "sibling_filter": True, "sibling_iou_threshold": self.opo_sibling_iou_threshold})
        return outputs

    async def _prepare_sibling_proposal(self, candidate, parent, sampling_params):
        """Generate/parse one proposal without executing its tool or continuing the trajectory."""
        child = self._clone_agent_data(candidate["snapshot"])
        suffix = await self._tracked_generate(
            child, prompt_ids=candidate["truncated_prompt_ids"], sampling_params=dict(sampling_params),
            image_data=child.image_data, video_data=child.video_data,
            request_id=self._make_branch_request_id(parent, "bbox"), extra_branch=True)
        output = self._prepend_prefix_to_output(
            prefix_token_ids=candidate["prefix_token_ids"], prefix_log_probs=candidate["prefix_log_probs"],
            prefix_top_logprobs=candidate["prefix_top_logprobs"], suffix_output=suffix)
        tool_call_info = await self._extract_first_tool_call_info(output.token_ids)
        crop = self._sibling_crop_spec(tool_call_info, child)
        # Applying an observation updates token bookkeeping and parses calls, but executes no tool.
        # Skip this for malformed/direct-answer proposals (which must not trigger other fallbacks).
        state = (await self._apply_generation_output(child, output)
                 if crop is not None else AgentState.TERMINATED)
        return {"agent": child, "output": output, "tool_call_info": tool_call_info, "crop": crop, "state": state}

    def _sibling_crop_spec(self, tool_call_info, agent_data):
        """Resolve the effective crop box for IoU, retaining generated coordinates for audit."""
        if not tool_call_info:
            return None
        call = tool_call_info.get("tool_call")
        if not isinstance(call, FunctionCall) or call.name != "image_zoom_in_tool":
            return None
        try:
            args = json.loads(call.arguments)
            tool = self.tools.get(call.name)
            if not isinstance(args, dict) or not has_valid_crop_label(args):
                return None
            bbox = args.get("bbox_2d")
            img_idx = args.get("img_idx")
            if isinstance(img_idx, bool) or not isinstance(img_idx, (int, float)) or int(img_idx) != img_idx:
                return None
            img_idx = int(img_idx)
            images = agent_data.crop_images
            if not 0 <= img_idx < len(images) or not isinstance(bbox, list) or len(bbox) != 4:
                return None
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox):
                return None
            bbox = [float(v) for v in bbox]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                return None
            raw_bbox = list(bbox)
            if tool is None:
                return None
            width, height = images[img_idx].size
            image_bbox = tool._convert_bbox_to_image_space(bbox, width, height)
            effective_bbox = tool._maybe_resize_bbox(image_bbox, width, height)
            if effective_bbox is None:
                return None
            return {"img_idx": img_idx, "bbox": [float(value) for value in effective_bbox],
                    "raw_bbox": raw_bbox, "bbox_space": "image_pixels"}
        except (TypeError, ValueError, OverflowError):
            return None

    async def _run_to_completion(
        self, agent_data: AgentData, state: AgentState, sampling_params: dict[str, Any]
    ) -> AgentLoopOutput:
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating_state(agent_data, sampling_params)
            elif state == AgentState.PROCESSING_TOOLS:
                state = await self._handle_processing_tools_state(agent_data)
            else:
                state = AgentState.TERMINATED
        return self._finalize_output(agent_data)

    async def _run_until_first_zoom_or_terminated(
        self, agent_data: AgentData, sampling_params: dict[str, Any]
    ) -> dict[str, Any]:
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
                continue
            if state == AgentState.GENERATING:
                snapshot = self._clone_agent_data(agent_data)
                with simple_timer("generate_sequences", agent_data.metrics):
                    output = await self._tracked_generate(
                        agent_data,
                        prompt_ids=agent_data.prompt_ids,
                        sampling_params=sampling_params,
                        image_data=agent_data.image_data,
                        video_data=agent_data.video_data,
                    )
                tool_call_info = await self._extract_first_tool_call_info(output.token_ids)
                if tool_call_info is not None and tool_call_info["tool_call"].name == "image_zoom_in_tool":
                    candidate = await self._prepare_sample_baseline_candidate(
                        agent_data=agent_data,
                        snapshot=snapshot,
                        output=output,
                        tool_call_info=tool_call_info,
                    )
                    if candidate is not None:
                        if "continuation_state" in candidate:
                            state = candidate["continuation_state"]
                            continue
                        return {"candidate": candidate}
                state = await self._apply_generation_output(agent_data, output)
                continue
            if state == AgentState.PROCESSING_TOOLS:
                state = await self._handle_processing_tools_state(agent_data)
                continue
            state = AgentState.TERMINATED
        return {"candidate": None, "final_output": self._finalize_output(agent_data)}

    async def _prepare_sample_baseline_candidate(
        self,
        *,
        agent_data: AgentData,
        snapshot: AgentData,
        output: Any,
        tool_call_info: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        prefix_len_cache: dict[int, int] = {}
        prefix_token_count = await self._extract_prefix_token_count_before_first_tool_call(
            output.token_ids, tool_call_info=tool_call_info, prefix_len_cache=prefix_len_cache
        )
        bbox_span = await self._extract_bbox_token_span(output.token_ids, tool_call_info, prefix_len_cache=prefix_len_cache)
        if prefix_token_count is None or bbox_span is None:
            return None
        bbox_start, _ = bbox_span
        digit_offsets = await self._bbox_digit_token_offsets(output.token_ids, bbox_span, tool_call_info)
        token_uncertainties = self._compute_token_uncertainties(output.log_probs, getattr(output, "top_logprobs", None))
        h_box = self._compute_bbox_score([token_uncertainties[bbox_start + i] for i in digit_offsets])
        if h_box is None:
            return None
        baseline_h = self._compute_prefix_window_uncertainty(token_uncertainties, bbox_start)
        if baseline_h is None:
            return None
        img_idx, h_img = await self._extract_img_idx_uncertainty(
            output.token_ids,
            tool_call_info,
            token_uncertainties,
            prefix_len_cache=prefix_len_cache,
        )
        next_state = await self._apply_generation_output(agent_data, output)
        if next_state != AgentState.PROCESSING_TOOLS:
            return {"continuation_state": next_state}
        next_state = await self._handle_processing_tools_state(agent_data)
        if next_state != AgentState.GENERATING:
            return {"continuation_state": next_state}

        # A text-only error also resumes generation. Branch only on the scored call's delivered crop.
        response_offset = len(snapshot.response_mask)
        crop_id = self._crop_id(agent_data.request_id, response_offset, 0, 0)
        if not any(crop.get("crop_id") == crop_id for crop in agent_data.extra_fields.get("evidence_crops", [])):
            return {"continuation_state": next_state}

        return {
            "agent_data": agent_data,
            "snapshot": snapshot,
            "tool_call_info": tool_call_info,
            "output_token_ids": list(output.token_ids),
            "response_token_offset": response_offset,
            "prefix_token_count": prefix_token_count,
            "prefix_token_ids": output.token_ids[:prefix_token_count],
            "prefix_log_probs": output.log_probs[:prefix_token_count] if output.log_probs is not None else None,
            "prefix_top_logprobs": output.top_logprobs[:prefix_token_count]
            if output.top_logprobs is not None
            else None,
            "truncated_prompt_ids": list(snapshot.prompt_ids) + list(output.token_ids[:prefix_token_count]),
            "baseline_h": baseline_h,
            "h_img": h_img,
            "h_box": h_box,
            "img_idx": img_idx,
        }

    def _compute_sample_baseline_stats(self, candidates: list[dict[str, Any]]) -> tuple[float, float, int]:
        values = [float(candidate["baseline_h"]) for candidate in candidates if candidate.get("baseline_h") is not None]
        if not values:
            return 0.0, 1.0, 1
        mu_q = float(sum(values) / len(values))
        variance = sum((value - mu_q) ** 2 for value in values) / len(values)
        denominator = math.sqrt(variance) + self.opo_sibling_baseline_epsilon
        return mu_q, denominator, 0

    def _compute_prefix_window_uncertainty(self, token_uncertainties: list[float], bbox_start: int) -> Optional[float]:
        if bbox_start <= 0:
            return None
        start = max(0, bbox_start - max(1, self.opo_sample_baseline_window_tokens))
        return self._mean_uncertainty(token_uncertainties[start:bbox_start])

    def _compute_bbox_score(self, bbox_uncertainties: list[float]) -> Optional[float]:
        if not bbox_uncertainties:
            return None
        mean_val = float(sum(bbox_uncertainties) / len(bbox_uncertainties))
        variance = sum((value - mean_val) ** 2 for value in bbox_uncertainties) / len(bbox_uncertainties)
        return mean_val + 0.3 * math.sqrt(max(variance, 0.0))

    async def _extract_img_idx_uncertainty(
        self,
        response_ids: list[int],
        tool_call_info: dict[str, Any],
        token_uncertainties: list[float],
        prefix_len_cache: Optional[dict[int, int]] = None,
    ) -> tuple[Optional[int], Optional[float]]:
        try:
            tool_call = tool_call_info.get("tool_call")
            arguments = json.loads(tool_call.arguments) if isinstance(tool_call, FunctionCall) else {}
        except Exception:
            arguments = {}
        img_idx = arguments.get("img_idx")
        try:
            img_idx = int(img_idx) if img_idx is not None else None
        except (TypeError, ValueError):
            img_idx = None
        if img_idx is None:
            return None, None

        img_span = await self._extract_integer_arg_token_span(
            response_ids=response_ids,
            tool_call_info=tool_call_info,
            key="img_idx",
            prefix_len_cache=prefix_len_cache,
        )
        if img_span is None:
            return img_idx, None
        span_start, span_end = img_span
        return img_idx, self._mean_uncertainty(token_uncertainties[span_start:span_end])

    async def _extract_integer_arg_token_span(
        self,
        *,
        response_ids: list[int],
        tool_call_info: dict[str, Any],
        key: str,
        prefix_len_cache: Optional[dict[int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        value_match = re.search(rf'"{re.escape(key)}"\s*:\s*(-?\d+)', tool_call_info["payload_text"])
        if value_match is None:
            return None
        value_text = value_match.group(1)
        value_start = tool_call_info["payload_start_idx"] + value_match.start(1)
        value_end = tool_call_info["payload_start_idx"] + value_match.end(1)
        start_prefix = await self._find_first_prefix_count_exceeding_char(
            response_ids, value_start, cache=prefix_len_cache
        )
        end_prefix = await self._find_first_prefix_count_reaching_char(response_ids, value_end, cache=prefix_len_cache)
        if start_prefix is not None and end_prefix is not None:
            span_start = start_prefix - 1
            span_end = end_prefix
            if span_end > span_start >= 0:
                return span_start, span_end
        candidate_token_ids = await self.loop.run_in_executor(
            None, lambda text=value_text: self.tokenizer.encode(text, add_special_tokens=False)
        )
        token_start = self._find_token_subsequence(response_ids, candidate_token_ids)
        if token_start is None:
            return None
        return token_start, token_start + len(candidate_token_ids)

    async def _extract_string_arg_token_span(
        self,
        *,
        response_ids: list[int],
        tool_call_info: dict[str, Any],
        key: str,
        prefix_len_cache: Optional[dict[int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        value_match = re.search(rf'"{re.escape(key)}"\s*:\s*("(?:[^"\\\\]|\\\\.)*")', tool_call_info["payload_text"])
        if value_match is None:
            return None
        value_text = value_match.group(1)
        value_start = tool_call_info["payload_start_idx"] + value_match.start(1)
        value_end = tool_call_info["payload_start_idx"] + value_match.end(1)
        start_prefix = await self._find_first_prefix_count_exceeding_char(
            response_ids, value_start, cache=prefix_len_cache
        )
        end_prefix = await self._find_first_prefix_count_reaching_char(response_ids, value_end, cache=prefix_len_cache)
        if start_prefix is not None and end_prefix is not None:
            span_start = start_prefix - 1
            span_end = end_prefix
            if span_end > span_start >= 0:
                return span_start, span_end
        try:
            tool_call = tool_call_info.get("tool_call")
            arguments = json.loads(tool_call.arguments) if isinstance(tool_call, FunctionCall) else {}
            value = arguments.get(key)
        except Exception:
            value = None
        if not isinstance(value, str):
            return None
        candidate_token_ids = await self.loop.run_in_executor(
            None, lambda text=json.dumps(value, ensure_ascii=False): self.tokenizer.encode(text, add_special_tokens=False)
        )
        token_start = self._find_token_subsequence(response_ids, candidate_token_ids)
        if token_start is None:
            return None
        return token_start, token_start + len(candidate_token_ids)

    @staticmethod
    def _crop_id(request_id: str, response_offset: int, call_index: int, image_index: int) -> str:
        return f"{request_id}:{response_offset}:{call_index}:{image_index}"

    async def _build_local_adv_metadata(
        self,
        *,
        request_id: str,
        response_ids: list[int],
        tool_call_info: Optional[dict[str, Any]],
        response_offset: int,
        event_id: str,
        parent_request_id: str,
    ) -> dict[str, Any]:
        local_adv = {
            "enabled": False,
            "event_id": event_id,
            # The supervised spans describe the first tool call in this sampled turn.
            "crop_id": self._crop_id(request_id, response_offset, 0, 0),
            "parent_request_id": parent_request_id,
            "spans": {},
        }
        if tool_call_info is None:
            return local_adv
        tool_call = tool_call_info.get("tool_call")
        if not isinstance(tool_call, FunctionCall) or tool_call.name != "image_zoom_in_tool":
            return local_adv

        prefix_len_cache: dict[int, int] = {}
        bbox_span = await self._extract_bbox_token_span(
            response_ids, tool_call_info=tool_call_info, prefix_len_cache=prefix_len_cache
        )
        if bbox_span is None:
            return local_adv

        spans: dict[str, dict[str, int]] = {
            "bbox_2d": {
                "start": response_offset + bbox_span[0],
                "end": response_offset + bbox_span[1],
            }
        }
        img_span = await self._extract_integer_arg_token_span(
            response_ids=response_ids,
            tool_call_info=tool_call_info,
            key="img_idx",
            prefix_len_cache=prefix_len_cache,
        )
        if img_span is not None:
            spans["img_idx"] = {"start": response_offset + img_span[0], "end": response_offset + img_span[1]}
        label_span = await self._extract_string_arg_token_span(
            response_ids=response_ids,
            tool_call_info=tool_call_info,
            key="label",
            prefix_len_cache=prefix_len_cache,
        )
        if label_span is not None:
            spans["label"] = {"start": response_offset + label_span[0], "end": response_offset + label_span[1]}

        local_adv["enabled"] = True
        local_adv["spans"] = spans
        return local_adv

    def _set_local_adv_metadata(self, agent_data: AgentData, local_adv: dict[str, Any]) -> None:
        agent_data.extra_fields.setdefault("opo_info", {})["local_adv"] = local_adv
        # A parent's crop has already been delivered when its sibling group is selected.
        for crop in agent_data.extra_fields.get("evidence_crops", []):
            if crop.get("crop_id") == local_adv["crop_id"]:
                crop["branch_event_id"] = local_adv["event_id"]
                break

    def _compute_bbox_iou(self, bbox_a: list[float], bbox_b: list[float]) -> float:
        if len(bbox_a) != 4 or len(bbox_b) != 4:
            return 0.0
        ax1, ay1, ax2, ay2 = [float(v) for v in bbox_a]
        bx1, by1, bx2, by2 = [float(v) for v in bbox_b]
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return float(inter_area / union)

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Handle the pending state: prepare the prompt and start generation."""
        prompt_ids = await self.apply_chat_template(
            agent_data.messages,
            tools=self.tool_schemas,
            images=agent_data.image_data,
            videos=agent_data.video_data,
        )
        agent_data.prompt_ids = prompt_ids
        return AgentState.GENERATING

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any]
    ) -> AgentState:
        """Handle the generating state: generate model response and check for tool calls."""
        with simple_timer("generate_sequences", agent_data.metrics):
            output = await self._tracked_generate(
                agent_data,
                prompt_ids=agent_data.prompt_ids,
                sampling_params=sampling_params,
                image_data=agent_data.image_data,
                video_data=agent_data.video_data,
            )

        return await self._apply_generation_output(agent_data, output)

    async def _build_bbox_observation_metadata(
        self,
        output: Any,
        *,
        response_offset: int,
    ) -> Optional[dict[str, Any]]:
        tool_call_info = await self._extract_first_tool_call_info(output.token_ids)
        if tool_call_info is None or tool_call_info["tool_call"].name != "image_zoom_in_tool":
            return None
        prefix_len_cache: dict[int, int] = {}
        bbox_span = await self._extract_bbox_token_span(
            output.token_ids,
            tool_call_info=tool_call_info,
            prefix_len_cache=prefix_len_cache,
        )
        prefix_token_count = await self._extract_prefix_token_count_before_first_tool_call(
            output.token_ids,
            tool_call_info=tool_call_info,
            prefix_len_cache=prefix_len_cache,
        )
        if bbox_span is None:
            return {
                "entropy_unit": "nats",
                "entropy_source": None,
                "top_logprobs_k": self.opo_top_logprobs_num,
                "pre_bbox_prefix_token_count": prefix_token_count,
                "bbox_token_span": None,
                "bbox_digit_token_offsets": [],
                "bbox_token_entropies": [],
                "bbox_entropy_mean": None,
                "bbox_entropy_std": None,
                "bbox_uncertainty_score": None,
            }

        bbox_start, bbox_end = bbox_span
        token_uncertainties = self._compute_token_uncertainties(output.log_probs, output.top_logprobs)
        digit_offsets = (
            await self._bbox_digit_token_offsets(output.token_ids, bbox_span, tool_call_info) if token_uncertainties else []
        )
        bbox_entropies = [token_uncertainties[bbox_start + i] for i in digit_offsets]
        if bbox_entropies:
            entropy_mean = float(sum(bbox_entropies) / len(bbox_entropies))
            variance = sum((value - entropy_mean) ** 2 for value in bbox_entropies) / len(bbox_entropies)
            entropy_std = float(math.sqrt(max(variance, 0.0)))
            uncertainty_score = float(entropy_mean + 0.3 * entropy_std)
        else:
            entropy_mean = None
            entropy_std = None
            uncertainty_score = None
        return {
            "entropy_unit": "nats",
            "entropy_source": "topk_plus_sampled_partial_entropy" if output.top_logprobs else None,
            "top_logprobs_k": self.opo_top_logprobs_num,
            "pre_bbox_prefix_token_count": prefix_token_count,
            "global_pre_bbox_token_count": (
                response_offset + prefix_token_count if prefix_token_count is not None else None
            ),
            "bbox_token_span": {
                "local_start": bbox_start,
                "local_end": bbox_end,
                "global_start": response_offset + bbox_start,
                "global_end": response_offset + bbox_end,
            },
            "bbox_digit_token_offsets": digit_offsets,
            "bbox_token_entropies": bbox_entropies,
            "bbox_entropy_mean": entropy_mean,
            "bbox_entropy_std": entropy_std,
            "bbox_uncertainty_score": uncertainty_score,
        }

    async def _apply_generation_output(
        self,
        agent_data: AgentData,
        output: Any,
    ) -> AgentState:
        response_offset = len(agent_data.response_mask)
        observation = await self._build_bbox_observation_metadata(
            output,
            response_offset=response_offset,
        )
        if observation is not None:
            agent_data.extra_fields["pending_bbox_observation"] = observation
        else:
            agent_data.extra_fields.pop("pending_bbox_observation", None)

        agent_data.assistant_turns += 1
        agent_data.response_ids = output.token_ids
        agent_data.prompt_ids += agent_data.response_ids
        agent_data.response_mask += [1] * len(agent_data.response_ids)
        if output.log_probs:
            agent_data.response_logprobs += output.log_probs

        if output.routed_experts is not None:
            agent_data.routed_experts = output.routed_experts

        # Check termination conditions
        if len(agent_data.response_mask) >= self.response_length:
            return AgentState.TERMINATED
        if self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns:
            return AgentState.TERMINATED
        if self.max_user_turns and agent_data.user_turns >= self.max_user_turns:
            return AgentState.TERMINATED

        # Extract tool calls
        _, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids)

        # Determine next state
        if agent_data.tool_calls:
            return AgentState.PROCESSING_TOOLS
        return AgentState.TERMINATED

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """Handle the processing tools state: execute tool calls and prepare tool responses."""
        add_messages: list[dict[str, Any]] = []
        new_images_this_turn: list[Any] = []
        pending_crops = []

        responses: list[tuple[ToolResponse, float, dict]] = []
        with simple_timer("tool_calls", agent_data.metrics):
            for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
                responses.append(await self._call_tool(tool_call, agent_data.tools_kwargs, agent_data))

        # Process tool responses and update multi_modal_data
        action_offset = len(agent_data.response_mask) - len(agent_data.response_ids)
        for call_index, (tool_call, (tool_response, tool_reward, tool_meta)) in enumerate(zip(
            agent_data.tool_calls[: self.max_parallel_calls], responses, strict=True
        )):
            # Create message from tool response
            if tool_response.image or tool_response.video:
                # Multi-modal content with structured format
                if not getattr(self.processor, "image_processor", None):
                    raise ValueError(
                        "Multimedia data can only be processed by `processor`, but the processor is None. "
                        "This error is often caused if you are using a LLM model but your tool returns multimodal "
                        "data. Plase use a vlm as the base model."
                    )
                content = []
                if tool_response.image:
                    content.append({"type": "image"})
                if tool_response.video:
                    content.append({"type": "video"})
                if tool_response.text:
                    content.append({"type": "text", "text": tool_response.text})
                message = {"role": "tool", "content": content}
            else:
                # Text-only content
                message = {"role": "tool", "content": tool_response.text or ""}

            add_messages.append(message)

            # Handle image data
            if tool_response.image:
                # Add new image data
                if isinstance(tool_response.image, list):
                    # Ensure all elements in the list are valid image objects
                    for img in tool_response.image:
                        if img is not None:  # Add a check to ensure the image is not None
                            new_images_this_turn.append(img)
                else:
                    # Ensure the image is not None
                    if tool_response.image is not None:
                        new_images_this_turn.append(tool_response.image)

            # Handle video data
            if tool_response.video:
                # Currently not supported, raise informative error
                logger.warning("Multimedia type 'video' is not currently supported. Only 'image' is supported.")
                raise NotImplementedError(
                    "Multimedia type 'video' is not currently supported. Only 'image' is supported."
                )

            if tool_reward is not None:
                agent_data.tool_rewards.append(tool_reward)

            if tool_call.name == "image_zoom_in_tool":
                try:
                    tool_args = json.loads(tool_call.arguments)
                except Exception:
                    tool_args = {}
                if not isinstance(tool_args, dict):
                    tool_args = {}
                bbox_value = tool_args.get("bbox_2d")
                img_idx = tool_args.get("img_idx")
                try:
                    img_idx = int(img_idx) if img_idx is not None else 0
                except (TypeError, ValueError, OverflowError):
                    img_idx = 0
                normalized_bbox = None
                if isinstance(bbox_value, list) and len(bbox_value) == 4:
                    try:
                        values = [float(v) for v in bbox_value]
                        if all(math.isfinite(v) for v in values):
                            normalized_bbox = values
                    except (TypeError, ValueError, OverflowError):
                        pass
                local_adv = agent_data.extra_fields.get("opo_info", {}).get("local_adv", {})
                observation = agent_data.extra_fields.get("pending_bbox_observation")
                observation = dict(observation) if isinstance(observation, dict) else None
                tool_images = tool_response.image if isinstance(tool_response.image, list) else [tool_response.image]
                for image_index, image in enumerate(tool_images):
                    if image is None:
                        continue
                    crop_id = self._crop_id(agent_data.request_id, action_offset, call_index, image_index)
                    pending_crops.append(
                        {
                            "img_idx": img_idx,
                            "bbox": normalized_bbox,
                            "image_png_bytes": self._serialize_image_to_png_bytes(image),
                            "context_delivered": True,
                            "crop_id": crop_id,
                            "branch_event_id": local_adv.get("event_id") if local_adv.get("crop_id") == crop_id else None,
                            "request_id": agent_data.request_id,
                            "observation": observation,
                        }
                    )

        agent_data.extra_fields.pop("pending_bbox_observation", None)

        response_ids = await self.apply_chat_template(
            add_messages,
            images=new_images_this_turn,
            videos=None,
            remove_system_prompt=True,
        )
        turn_end, newline = self.qwen_tool_turn_boundary
        # The full Qwen template adds a newline after the sampled assistant terminator.
        if agent_data.response_ids[-len(turn_end):] == turn_end and response_ids[:len(newline)] != newline:
            response_ids = newline + response_ids

        if len(agent_data.response_mask) + len(response_ids) >= self.response_length:
            return AgentState.TERMINATED
        # Commit observations only after confirming they fit in the model context.
        agent_data.messages.extend(add_messages)
        agent_data.extra_fields["used_tool"] = True
        agent_data.extra_fields.setdefault("evidence_crops", []).extend(pending_crops)
        if new_images_this_turn:
            if agent_data.image_data is None:
                agent_data.image_data = []
            elif not isinstance(agent_data.image_data, list):
                agent_data.image_data = [agent_data.image_data]
            for img in new_images_this_turn:
                agent_data.image_data.append(img)

        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1
        return AgentState.GENERATING

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        """Call tool and return tool response."""
        tool, instance_id = None, None
        try:
            # TODO: append malformed tool_call to the prompt: invalid function name or arguments
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool = self.tools[tool_name]
            kwargs = tools_kwargs.get(tool_name, {})
            create_kwargs = dict(kwargs.get("create_kwargs", {}))
            if tool_name == "image_zoom_in_tool" and agent_data.image_data is not None:
                create_kwargs["images"] = agent_data.crop_images
            instance_id, _ = await tool.create(create_kwargs=create_kwargs)
            tool_execution_response, tool_reward, res = await tool.execute(
                instance_id, tool_args, agent_data=agent_data
            )
        except Exception as e:
            logger.warning(f"Error when executing tool: {e}")
            return (
                ToolResponse(
                    text=f"Error when executing tool: {e}",
                ),
                0.0,
                {},
            )
        finally:
            if tool and instance_id:
                await tool.release(instance_id)

        tool_response_text = tool_execution_response.text
        if tool_response_text and len(tool_response_text) > self.max_tool_response_length:
            if self.tool_response_truncate_side == "left":
                tool_response_text = tool_response_text[: self.max_tool_response_length] + "...(truncated)"
            elif self.tool_response_truncate_side == "right":
                tool_response_text = "(truncated)..." + tool_response_text[-self.max_tool_response_length :]
            else:
                length = self.max_tool_response_length // 2
                tool_response_text = tool_response_text[:length] + "...(truncated)..." + tool_response_text[-length:]

        # Create ToolResponse from tool execution result
        tool_response_kwargs = {"text": tool_response_text}

        # Add multimedia data if present
        for attr_name in ["image", "video"]:
            if hasattr(tool_execution_response, attr_name):
                attr_value = getattr(tool_execution_response, attr_name)
                if attr_value is not None:
                    tool_response_kwargs[attr_name] = attr_value

        return ToolResponse(**tool_response_kwargs), tool_reward, res

    def _record_branch_event(self, agent_data: AgentData, branch_record: dict[str, Any]) -> dict[str, Any]:
        branch = dict(branch_record)
        branch.setdefault("event_id", uuid4().hex)
        opo_info = agent_data.extra_fields.setdefault("opo_info", {})
        opo_info.setdefault("branches", []).append(branch)
        lineage = opo_info.setdefault("lineage", {})
        lineage["last_branch_event_id"] = branch["event_id"]
        lineage["last_branch_stage"] = branch.get("stage")
        opo_info["lineage"] = lineage
        agent_data.extra_fields["opo_info"] = opo_info
        return branch

    def _mark_branch_child(self, agent_data: AgentData, *, stage: str, event_id: str) -> None:
        opo_info = agent_data.extra_fields.setdefault("opo_info", {})
        lineage = opo_info.setdefault("lineage", {})
        lineage["request_id"] = agent_data.request_id
        lineage["root_request_id"] = lineage.get("root_request_id") or agent_data.request_id
        lineage["branch_depth"] = int(lineage.get("branch_depth", 0)) + 1
        lineage["is_branch_trajectory"] = True
        lineage["last_branch_event_id"] = event_id
        lineage["last_branch_stage"] = stage
        opo_info["lineage"] = lineage
        agent_data.extra_fields["opo_info"] = opo_info

    def _compute_token_uncertainties(
        self,
        log_probs: Optional[list[float]],
        top_logprobs: Optional[list[dict[int, float]]],
    ) -> list[float]:
        if top_logprobs is None:
            raise ValueError("OPO requires per-token top-k logprobs from the rollout backend")
        if log_probs is not None and len(top_logprobs) != len(log_probs):
            raise ValueError("Top-k and sampled logprobs must describe the same generation positions")

        scores = []
        for index, candidates in enumerate(top_logprobs):
            if not isinstance(candidates, dict) or not candidates:
                raise ValueError(f"Missing top-k logprobs at generation position {index}")
            # The adapter includes the sampled token once, even when it is outside the top k.
            # A zero-probability candidate has zero contribution (the limit at logp = -inf).
            scores.append(-sum(math.exp(lp) * lp for lp in candidates.values() if lp != -math.inf))
        return scores

    def _mean_uncertainty(self, values: list[float]) -> Optional[float]:
        if not values:
            return None
        return float(sum(values) / len(values))

    @staticmethod
    def _log_text_preview(text: str, limit: int = 200) -> str:
        if len(text) <= limit:
            return text
        return text[:limit] + "...(truncated)"

    async def _decode_prefix_length(self, response_ids: list[int], prefix_token_count: int) -> int:
        prefix_ids = response_ids[:prefix_token_count]
        text = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(prefix_ids))
        return len(text)

    async def _find_first_prefix_count_exceeding_char(
        self, response_ids: list[int], char_pos: int, cache: Optional[dict[int, int]] = None
    ) -> Optional[int]:
        if char_pos < 0:
            return None
        if cache is None:
            cache = {}

        async def _get_prefix_len(token_count: int) -> int:
            if token_count not in cache:
                cache[token_count] = await self._decode_prefix_length(response_ids, token_count)
            return cache[token_count]

        total_tokens = len(response_ids)
        total_len = await _get_prefix_len(total_tokens)
        if total_len <= char_pos:
            return None

        left, right = 1, total_tokens
        while left < right:
            mid = (left + right) // 2
            mid_len = await _get_prefix_len(mid)
            if mid_len > char_pos:
                right = mid
            else:
                left = mid + 1
        return left

    async def _find_first_prefix_count_reaching_char(
        self, response_ids: list[int], char_pos: int, cache: Optional[dict[int, int]] = None
    ) -> Optional[int]:
        if char_pos < 0:
            return None
        if cache is None:
            cache = {}

        async def _get_prefix_len(token_count: int) -> int:
            if token_count not in cache:
                cache[token_count] = await self._decode_prefix_length(response_ids, token_count)
            return cache[token_count]

        total_tokens = len(response_ids)
        total_len = await _get_prefix_len(total_tokens)
        if total_len < char_pos:
            return None

        left, right = 0, total_tokens
        while left < right:
            mid = (left + right) // 2
            mid_len = await _get_prefix_len(mid)
            if mid_len >= char_pos:
                right = mid
            else:
                left = mid + 1
        return left

    async def _extract_first_tool_call_info(self, response_ids: list[int]) -> Optional[dict[str, Any]]:
        text = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(response_ids))
        start_idx = text.find(TOOL_CALL_START_TOKEN)
        if start_idx < 0:
            return None
        end_idx = text.find(TOOL_CALL_END_TOKEN, start_idx)
        if end_idx < 0:
            return None
        payload = text[start_idx + len(TOOL_CALL_START_TOKEN) : end_idx]
        try:
            function_call = json.loads(payload)
        except Exception:
            return None
        if not isinstance(function_call, dict):
            return None
        name = function_call.get("name")
        arguments = function_call.get("arguments")
        if not isinstance(name, str):
            return None
        return {
            "tool_call": FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
            "text": text,
            "tool_call_start_idx": start_idx,
            "tool_call_end_idx": end_idx,
            "payload_start_idx": start_idx + len(TOOL_CALL_START_TOKEN),
            "payload_end_idx": end_idx,
            "payload_text": payload,
        }

    async def _extract_prefix_token_count_before_first_tool_call(
        self,
        response_ids: list[int],
        tool_call_info: Optional[dict[str, Any]] = None,
        prefix_len_cache: Optional[dict[int, int]] = None,
    ) -> Optional[int]:
        if tool_call_info is None:
            tool_call_info = await self._extract_first_tool_call_info(response_ids)
        if tool_call_info is None:
            return None
        prefix_count = await self._find_first_prefix_count_exceeding_char(
            response_ids,
            tool_call_info["tool_call_start_idx"],
            cache=prefix_len_cache,
        )
        if prefix_count is not None:
            return prefix_count - 1
        logger.warning("Failed to locate bbox OPO tool-call prefix in token stream; fallback to original path.")
        logger.debug(
            "bbox OPO prefix alignment failure details: tool_call_char_start=%s response_preview=%s",
            tool_call_info["tool_call_start_idx"],
            self._log_text_preview(tool_call_info["text"], limit=240),
        )
        return None

    async def _bbox_digit_token_offsets(
        self, response_ids: list[int], bbox_span: tuple[int, int], tool_call_info: dict[str, Any]
    ) -> list[int]:
        """Return indices within the original bbox span whose tokens encode coordinate digits."""
        arguments = json.loads(tool_call_info["tool_call"].arguments)
        bbox = arguments.get("bbox_2d") if isinstance(arguments, dict) else None
        if not isinstance(bbox, list) or len(bbox) != 4:
            return []
        try:
            if not all(math.isfinite(float(value)) for value in bbox):
                return []
        except (TypeError, ValueError, OverflowError):
            return []
        start, end = bbox_span
        if end - start == 1:
            return [0] if any(type(value) is not bool for value in bbox) else []

        def digit_offsets() -> list[int]:
            pieces = [self.tokenizer.decode([token_id]) for token_id in response_ids[start:end]]
            # The boundary tokens can also encode characters outside the array, e.g. the 2 in bbox_2d.
            pieces[0] = pieces[0].rsplit("[", 1)[-1]
            pieces[-1] = pieces[-1].split("]", 1)[0]
            return [i for i, piece in enumerate(pieces) if re.search(r"[0-9]", piece)]

        return await self.loop.run_in_executor(None, digit_offsets)

    async def _extract_bbox_token_span(
        self,
        response_ids: list[int],
        tool_call_info: dict[str, Any],
        prefix_len_cache: Optional[dict[int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        bbox_match = re.search(r'"bbox_2d"\s*:\s*(\[[^\]]*\])', tool_call_info["payload_text"])
        if bbox_match is None:
            logger.warning("Failed to parse bbox_2d from tool payload for bbox OPO.")
            logger.debug(
                "bbox OPO payload parse failure details: payload_preview=%s",
                self._log_text_preview(tool_call_info["payload_text"], limit=240),
            )
            return None

        bbox_text = bbox_match.group(1)
        full_text = tool_call_info["text"]
        bbox_text_start = tool_call_info["payload_start_idx"] + bbox_match.start(1)
        bbox_text_end = tool_call_info["payload_start_idx"] + bbox_match.end(1)
        bbox_start_prefix = await self._find_first_prefix_count_exceeding_char(
            response_ids,
            bbox_text_start,
            cache=prefix_len_cache,
        )
        bbox_end_prefix = await self._find_first_prefix_count_reaching_char(
            response_ids,
            bbox_text_end,
            cache=prefix_len_cache,
        )
        if bbox_start_prefix is not None and bbox_end_prefix is not None:
            bbox_start = bbox_start_prefix - 1
            bbox_end = bbox_end_prefix
            if bbox_end > bbox_start >= 0:
                return bbox_start, bbox_end

        bbox_token_candidates = [bbox_text]
        try:
            tool_call = tool_call_info.get("tool_call")
            if isinstance(tool_call, FunctionCall):
                arguments = json.loads(tool_call.arguments)
                bbox_value = arguments.get("bbox_2d")
                if isinstance(bbox_value, list):
                    bbox_token_candidates.extend(
                        [
                            json.dumps(bbox_value, ensure_ascii=False),
                            json.dumps(bbox_value, ensure_ascii=False, separators=(",", ":")),
                        ]
                    )
        except Exception:
            pass

        search_start = 0
        prefix_token_count = await self._extract_prefix_token_count_before_first_tool_call(response_ids)
        if prefix_token_count is not None:
            search_start = prefix_token_count

        seen_candidates = set()
        debug_candidates: list[dict[str, Any]] = []
        for candidate_text in bbox_token_candidates:
            if not candidate_text or candidate_text in seen_candidates:
                continue
            seen_candidates.add(candidate_text)
            candidate_token_ids = await self.loop.run_in_executor(
                None, lambda text=candidate_text: self.tokenizer.encode(text, add_special_tokens=False)
            )
            debug_candidates.append(
                {
                    "text_preview": self._log_text_preview(candidate_text, limit=120),
                    "token_len": len(candidate_token_ids),
                    "search_start": search_start,
                }
            )
            bbox_start = self._find_token_subsequence(response_ids, candidate_token_ids, start_idx=search_start)
            if bbox_start is not None:
                bbox_end = bbox_start + len(candidate_token_ids)
                if bbox_end > bbox_start:
                    return bbox_start, bbox_end

        logger.warning("Failed to locate bbox OPO bbox_2d token span; fallback to original path.")
        logger.debug(
            "bbox OPO span alignment failure details: bbox_text=%s char_span=(%s,%s) candidates=%s payload_preview=%s response_preview=%s",
            self._log_text_preview(bbox_text, limit=120),
            bbox_text_start,
            bbox_text_end,
            debug_candidates,
            self._log_text_preview(tool_call_info["payload_text"], limit=240),
            self._log_text_preview(full_text, limit=320),
        )
        return None

    @staticmethod
    def _find_token_subsequence(haystack: list[int], needle: list[int], start_idx: int = 0) -> Optional[int]:
        if not needle:
            return None
        if start_idx < 0:
            start_idx = 0
        last_start = len(haystack) - len(needle)
        for idx in range(start_idx, last_start + 1):
            if haystack[idx : idx + len(needle)] == needle:
                return idx
        return None

    def _prepend_prefix_to_output(
        self,
        *,
        prefix_token_ids: list[int],
        prefix_log_probs: Optional[list[float]],
        prefix_top_logprobs: Optional[list[Any]],
        suffix_output: Any,
    ) -> TokenOutput:
        combined_log_probs = None
        if prefix_log_probs is not None and suffix_output.log_probs is not None:
            combined_log_probs = list(prefix_log_probs) + list(suffix_output.log_probs)

        combined_top_logprobs = None
        if prefix_top_logprobs is not None and suffix_output.top_logprobs is not None:
            combined_top_logprobs = list(prefix_top_logprobs) + list(suffix_output.top_logprobs)

        return TokenOutput(
            token_ids=list(prefix_token_ids) + list(suffix_output.token_ids),
            log_probs=combined_log_probs,
            top_logprobs=combined_top_logprobs,
            routed_experts=None,
            stop_reason=suffix_output.stop_reason,
        )
