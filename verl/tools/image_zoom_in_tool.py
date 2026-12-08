# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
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

import logging
import os
from typing import Any, Optional
from uuid import uuid4

from recipe.opo.crop_feedback import (
    INVALID_CROP_MESSAGE,
    crop_and_resize_qwen3vl,
    crop_argument_error,
    image_index_error,
    load_qwen_crop_source,
    normalized_bbox_to_pixels,
    qwen3vl_crop_box,
)

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ImageZoomInTool(BaseTool):
    """Crop a model-selected region from a visible image using the OPO-8B tool protocol."""

    qwen3vl_crop_output = True

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        if config.get("bbox_coordinate_mode", "normalized_1000") != "normalized_1000":
            raise ValueError("OPO-8B expects bbox_coordinate_mode=normalized_1000")
        if config.get("qwen3vl_crop_output", True) is not True:
            raise ValueError("OPO-8B expects qwen3vl_crop_output=true")
        self._instance_dict = {}

    # The rollout uses the same image-space crop box for its sibling IoU calculation.
    _convert_bbox_to_image_space = staticmethod(normalized_bbox_to_pixels)
    _maybe_resize_bbox = staticmethod(qwen3vl_crop_box)

    def _load_images_from_kwargs(self, kwargs: dict[str, Any]) -> list[Any]:
        images = kwargs.get("images")
        if images is None:
            image = kwargs.get("image")
            if image is None:
                raise ValueError("Missing required 'image' or 'images' parameter in kwargs")
            images = [image]
        elif not isinstance(images, list):
            raise ValueError("'images' must be a list")

        if not images:
            raise ValueError("Image pool is empty")
        return [load_qwen_crop_source(image) for image in images]

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        """Initialize the trajectory's crop sources from images or tool creation kwargs."""
        if instance_id is None:
            instance_id = str(uuid4())

        create_kwargs = kwargs.get("create_kwargs", {})
        if create_kwargs:
            kwargs.update(create_kwargs)

        images = self._load_images_from_kwargs(kwargs)
        self._instance_dict[instance_id] = images
        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        raw_bbox = parameters.get("bbox_2d") if isinstance(parameters, dict) else None
        error = crop_argument_error(parameters)
        if error:
            return ToolResponse(text=error), -0.05, {"success": False, "raw_bbox": raw_bbox, "resized_bbox": None}

        bbox_2d = parameters["bbox_2d"]
        img_idx = int(parameters["img_idx"])
        image_pool = self._instance_dict[instance_id]
        if not 0 <= img_idx < len(image_pool):
            return (
                ToolResponse(text=image_index_error(img_idx, len(image_pool))),
                -0.05,
                {"success": False, "raw_bbox": raw_bbox, "resized_bbox": None},
            )

        image = image_pool[img_idx]
        image_width, image_height = image.size

        try:
            image_space_bbox = self._convert_bbox_to_image_space(
                bbox_2d, image_width=image_width, image_height=image_height
            )
            resized_bbox = self._maybe_resize_bbox(image_space_bbox, image_width=image_width, image_height=image_height)

            if resized_bbox is None:
                logger.warning("Tool execution failed: %s", INVALID_CROP_MESSAGE)
                return (
                    ToolResponse(text=INVALID_CROP_MESSAGE),
                    -0.05,
                    {"success": False, "raw_bbox": raw_bbox, "resized_bbox": None},
                )

            cropped_image = crop_and_resize_qwen3vl(image, resized_bbox)
            logger.info(f"Cropped image size: {cropped_image.size}")
        except Exception as e:
            logger.error(f"Error processing image zoom-in: {e}")
            return (
                ToolResponse(text=f"Error processing image zoom-in: {e}"),
                -0.05,
                {"success": False, "raw_bbox": raw_bbox, "resized_bbox": None},
            )

        return (
            ToolResponse(image=[cropped_image]),
            0.0,
            {"success": True, "raw_bbox": raw_bbox, "resized_bbox": resized_bbox},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
