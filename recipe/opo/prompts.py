"""Shared inference/training response format. No GPU dependencies."""
import os

think_tag_name = os.environ.get("OPO_THINK_TAG", "thinking").strip().strip("<>/")
if think_tag_name not in {"think", "thinking"}:
    raise ValueError(f"Unsupported OPO_THINK_TAG: {think_tag_name}")
think_start_tag = f"<{think_tag_name}>"
think_end_tag = f"</{think_tag_name}>"

OPO_FORMAT_INSTRUCTION = (
    f"First think in {think_start_tag}{think_end_tag}. If needed, call tools using "
    "<tool_call></tool_call>. Final answer must be enclosed in <answer></answer>.\n"
    "If you need a crop, emit one <tool_call>...</tool_call> and end your turn immediately. "
    "Wait for the tool result before continuing.\n"
    "If you are ready to answer, give your final answer in <answer>...</answer> and end your turn."
)

OPO_SYSTEM_PROMPT = (
    "You are a helpful assistant. You can call functions to assist with the user query. "
    "Important: You must call only one function at a time. After each function call, "
    "wait for the execution result before making the next function call if needed."
)

