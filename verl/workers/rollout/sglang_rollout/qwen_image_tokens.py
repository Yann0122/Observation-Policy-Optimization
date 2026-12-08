"""Keep the rollout's sampled text tokens when SGLang processes Qwen3-VL images."""

from contextvars import ContextVar

import torch


def _expand_image_spans(processor, prompt_ids, grid):
    """Expand compact image placeholders and validate already-expanded placeholders."""
    pad = processor.mm_tokens.image_token_id
    offsets = processor.get_mm_items_offset(torch.tensor(prompt_ids, dtype=torch.long), pad)
    merge_size = processor.hf_config.vision_config.spatial_merge_size
    counts = (grid.prod(dim=-1) // merge_size**2).tolist()
    if len(offsets) != len(counts):
        raise ValueError(f"Qwen image span count {len(offsets)} does not match {len(counts)} image grids")

    ids = []
    cursor = 0
    for (start, end), count in zip(offsets, counts, strict=True):
        size = end - start + 1
        if (start == 0 or end + 1 >= len(prompt_ids)
                or prompt_ids[start - 1] != processor.vision_start_token_id
                or prompt_ids[end + 1] != processor.vision_end_token_id):
            raise ValueError("Qwen image tokens must be enclosed by vision start/end tokens")
        if size not in (1, count):
            raise ValueError(f"Qwen image span has {size} tokens but its processed grid requires {count}")
        ids.extend(prompt_ids[cursor:start])
        ids.extend([pad] * count)
        cursor = end + 1
    ids.extend(prompt_ids[cursor:])
    return ids


def configure_qwen_image_token_ids(tokenizer_manager):
    """Use supplied IDs for image requests, before SGLang computes offsets and M-RoPE."""
    processor = tokenizer_manager.mm_processor
    if getattr(processor, "model_type", None) not in ("qwen3_vl", "qwen3_vl_moe"):
        return
    if getattr(processor, "_opo_preserves_image_prompt_ids", False):
        return

    # One processor serves concurrent requests. The IDs follow the processing
    # coroutine (including SGLang's wait_for task), never the shared instance.
    source_ids = ContextVar("qwen_image_source_ids", default=None)
    dispatch = tokenizer_manager.mm_data_processor
    original_dispatch = dispatch.process
    original_process = processor.process_mm_data

    async def process_request(*, input_text_or_ids, image_data=None, **kwargs):
        request = kwargs["request_obj"]
        if (not isinstance(input_text_or_ids, list) or not image_data
                or request.video_data or kwargs.get("audio_data")
                or any(isinstance(image, dict) for image in image_data)):
            return await original_dispatch(input_text_or_ids=input_text_or_ids, image_data=image_data, **kwargs)

        token = source_ids.set(input_text_or_ids)
        try:
            # HF only needs the image markers to prepare the visual features.
            # Decoding sampled text here can change IDs or merge partial UTF-8.
            placeholders = processor.mm_tokens.image_token * len(image_data)
            return await original_dispatch(input_text_or_ids=placeholders, image_data=image_data, **kwargs)
        finally:
            source_ids.reset(token)

    def process_features(*args, **kwargs):
        features = original_process(*args, **kwargs)
        supplied = source_ids.get()
        if supplied is not None:
            ids = _expand_image_spans(processor, supplied, features["image_grid_thw"])
            features["input_ids"] = features["input_ids"].new_tensor([ids])
            if "attention_mask" in features:
                features["attention_mask"] = features["attention_mask"].new_ones((1, len(ids)))
        return features

    processor.process_mm_data = process_features
    dispatch.process = process_request
    processor._opo_preserves_image_prompt_ids = True
