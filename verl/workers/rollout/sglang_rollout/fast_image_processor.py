"""CPU preprocessing for the SGLang Qwen3-VL rollout."""
from copy import copy


def configure_fast_processor_on_cpu(tokenizer_manager):
    """Set the replica's preprocessing device once, after SGLang has loaded the tokenizer."""
    from transformers.image_processing_utils_fast import BaseImageProcessorFast

    processor = tokenizer_manager.mm_processor
    image_processor = processor._processor.image_processor
    if not isinstance(image_processor, BaseImageProcessorFast):
        raise RuntimeError(f"Expected a fast image processor, got {type(image_processor).__name__}")
    # This SGLang version reads the flag at load time for the class, and again
    # in process_mm_data for device dispatch. Isolate only the latter decision.
    processor.server_args = copy(processor.server_args)
    processor.server_args.disable_fast_image_processor = True
    print(f"OPO_ROLLOUT_IMAGE_PROCESSOR device=cpu loaded_class={type(image_processor).__name__} "
          f"size={image_processor.size}", flush=True)
