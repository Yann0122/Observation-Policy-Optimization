"""Generation settings shared by the V* and HR-Bench evaluation entry points."""

DEFAULT_MAX_NEW_TOKENS = 1024


def generation_protocol(max_new_tokens, max_turns, prompt_mode, backend):
    from recipe.opo.crop_feedback import CROP_PROMPT_PROTOCOL

    return {
        "max_new_tokens_per_turn": max_new_tokens,
        "max_turns": max_turns,
        "prompt_mode": prompt_mode,
        "inference_backend": backend,
        "crop_prompt_protocol": CROP_PROMPT_PROTOCOL,
    }
