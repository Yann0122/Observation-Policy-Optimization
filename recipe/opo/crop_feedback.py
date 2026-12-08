"""Crop-tool feedback shared by training and benchmark inference."""

import base64
import math
import os
from io import BytesIO
from urllib.parse import unquote

CROP_PROMPT_PROTOCOL = "qwen-crop-retry-v10"

INVALID_CROP_MESSAGE = "Error: This box produces an empty or excessively narrow crop. Choose a different box."


def read_source_rgb(source):
    """Decode source pixels. Qwen composites RGBA on white before any resize or crop."""
    from PIL import Image

    if isinstance(source, Image.Image):
        if source.mode == "RGB":
            return source
        if source.mode == "RGBA":
            background = Image.new("RGB", source.size, "white")
            background.paste(source, mask=source.getchannel("A"))
            return background
        return source.convert("RGB")
    if isinstance(source, (bytes, bytearray, memoryview)):
        source = BytesIO(source)
    with Image.open(source) as image:
        image.load()
        return read_source_rgb(image)


def load_qwen_crop_source(source):
    """Decode an original or a returned crop as RGB without resampling its pixels."""
    if isinstance(source, dict):
        source = next((source[key] for key in ("bytes", "image", "image_url", "path")
                       if source.get(key) is not None), None)
        if isinstance(source, dict):
            source = source.get("url")
        if source is None:
            raise ValueError("Missing crop source image.")
    if isinstance(source, os.PathLike):
        source = os.fspath(source)
    if isinstance(source, str):
        if source.startswith(("http://", "https://")):
            import requests

            with requests.get(source, timeout=60) as response:
                response.raise_for_status()
                source = response.content
        elif source.startswith("data:image/"):
            header, _, payload = source.partition(",")
            if not header.endswith(";base64"):
                raise ValueError("Expected a base64 image data URI.")
            source = base64.b64decode(payload)
        elif source.startswith("file://"):
            source = unquote(source[len("file://"):])
        elif not os.path.isabs(source):
            source = os.path.join(os.environ.get("OPO_IMAGE_ROOT", ""), source)
    return read_source_rgb(source)


def normalized_bbox_to_pixels(bbox, image_width, image_height):
    left, top, right, bottom = bbox
    return [
        float(left) / 1000.0 * image_width,
        float(top) / 1000.0 * image_height,
        float(right) / 1000.0 * image_width,
        float(bottom) / 1000.0 * image_height,
    ]


def qwen3vl_crop_box(bbox, image_width, image_height):
    """Return the Qwen-Agent crop window in source pixels, or None for an invalid window."""
    if not all(math.isfinite(value) for value in bbox):
        return None
    left, top, right, bottom = bbox
    left, top = max(0, left), max(0, top)
    right, bottom = min(image_width, right), min(image_height, bottom)
    width, height = right - left, bottom - top
    # PIL rounds source coordinates before cropping. Reject an empty observation before expanding it.
    if round(left) >= round(right) or round(top) >= round(bottom):
        return None

    # Qwen-Agent keeps the original window if either expanded side is exactly 32 or smaller.
    if min(width, height) < 32:
        scale = 32 / min(width, height)
        half_width = math.ceil(width * scale * 0.5)
        half_height = math.ceil(height * scale * 0.5)
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        x1 = max(0, math.floor(center_x - half_width))
        y1 = max(0, math.floor(center_y - half_height))
        x2 = min(image_width, math.ceil(center_x + half_width))
        y2 = min(image_height, math.ceil(center_y + half_height))
        if x2 - x1 > 32 and y2 - y1 > 32:
            left, top, right, bottom = x1, y1, x2, y2

    # Qwen-Agent rounds the returned image to a grid; the model's visual processor sees that final ratio.
    target_w, target_h = _qwen3vl_crop_size(right - left, bottom - top)
    if min(target_w, target_h) <= 0 or max(target_w, target_h) > 200 * min(target_w, target_h):
        return None
    return [left, top, right, bottom]


def _qwen3vl_crop_size(width, height):
    """Align a crop to the Qwen3-VL grid within its pixel budget."""
    factor = 32
    min_pixels = 256 * factor**2
    max_pixels = 12_845_056
    target_h = max(factor, round(height / factor) * factor)
    target_w = max(factor, round(width / factor) * factor)
    if target_h * target_w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        target_h = math.floor(height / scale / factor) * factor
        target_w = math.floor(width / scale / factor) * factor
    elif target_h * target_w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        target_h = math.ceil(height * scale / factor) * factor
        target_w = math.ceil(width * scale / factor) * factor
    return target_w, target_h


def crop_and_resize_qwen3vl(image, source_box):
    """Crop the source pixels and resize using the box extent before PIL rounding."""
    from PIL import Image

    left, top, right, bottom = source_box
    crop = image.crop(source_box)
    if crop.mode == "RGBA":
        crop = read_source_rgb(crop)
    size = _qwen3vl_crop_size(right - left, bottom - top)
    return crop.resize(size, resample=Image.Resampling.BICUBIC)


def has_valid_crop_label(arguments):
    """Accept string labels, including the empty string."""
    return isinstance(arguments.get("label"), str)


def crop_argument_error(arguments):
    if not isinstance(arguments, dict):
        return "Error: Crop arguments must be a JSON object."
    if not has_valid_crop_label(arguments):
        return "Error: label is required and must be a string."
    bbox = arguments.get("bbox_2d")
    try:
        valid_bbox = isinstance(bbox, list) and len(bbox) == 4 and all(math.isfinite(float(v)) for v in bbox)
    except (TypeError, ValueError, OverflowError):
        valid_bbox = False
    if not valid_bbox:
        return "Error: bbox_2d must be a list of four finite numbers."
    img_idx = arguments.get("img_idx")
    if type(img_idx) is not int and not (isinstance(img_idx, float) and img_idx.is_integer()):
        return "Error: img_idx is required and must be an integer."
    return None


def image_index_error(img_idx, image_count):
    return f"Error: img_idx {img_idx} is out of range for the current visible image pool of size {image_count}."


def build_tool_response_message(cropped_image):
    return {"role": "tool", "content": [{"type": "image", "image": cropped_image}]}


def build_tool_response_print_message():
    placeholder = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}}
    return {"role": "tool", "content": [placeholder]}
