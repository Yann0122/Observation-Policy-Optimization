from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from recipe.opo.prompts import OPO_SYSTEM_PROMPT


PROMPT_MODE_QWEN3VL = "qwen3vl"
PROMPT_MODE_CHOICES = [PROMPT_MODE_QWEN3VL]
DEFAULT_PROMPT_MODE = PROMPT_MODE_QWEN3VL

# Fixed instruction embedded as the last line of the two DeepEyes visual-toolbox shards.
_DEEPEYES_FORMAT_LINE = (
    "Think first, call **image_zoom_in_tool** if needed, then answer. Format strictly as:  "
    "<think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer>"
)
_THINKLITE_ANSWER_INSTRUCTION = (
    "You must put your answer inside <answer> </answer> tags, i.e., <answer> answer here </answer>."
)
_THINKLITE_BOXED_INSTRUCTION = r" And your final answer will be extracted automatically by the \boxed{} tag."

QUESTION_TEMPLATE = """Question: {question}
Options: {options}"""

# Shared V* and HR-Bench observation instructions from Qwen3-VL, Appendix B.9.
QWEN3VL_SYSTEM_PROMPT = OPO_SYSTEM_PROMPT + """

Your role is that of a research assistant specializing in visual information. Answer questions about images by looking at them closely and then using research tools. Please follow this structured thinking process and show your work.

Start an iterative loop for each question:
- **First, look closely:** Begin with a detailed description of the image, paying attention to the user's question. List what you can tell just by looking, and what you'll need to look up.
- **Next, find information:** Use a tool to research the things you need to find out.
- **Then, review the findings:** Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user's question."""

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN3VL_TOOL_CONFIG_PATH = REPO_ROOT / "recipe/opo/configs/image_zoom_in_tool_qwen3vl_config.yaml"


def normalize_prompt_mode(prompt_mode: str | None) -> str:
    mode = prompt_mode or DEFAULT_PROMPT_MODE
    if mode not in PROMPT_MODE_CHOICES:
        raise ValueError(f"Unsupported prompt mode: {mode}. Expected one of {PROMPT_MODE_CHOICES}.")
    return mode


def get_system_prompt_for_mode(prompt_mode: str) -> str:
    normalize_prompt_mode(prompt_mode)
    return QWEN3VL_SYSTEM_PROMPT


def get_tool_config_path_for_mode(prompt_mode: str) -> Path:
    normalize_prompt_mode(prompt_mode)
    return QWEN3VL_TOOL_CONFIG_PATH


def load_tool_schemas_for_mode(prompt_mode: str) -> list[dict[str, Any]]:
    tool_config_path = get_tool_config_path_for_mode(prompt_mode)
    with open(tool_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [tool["tool_schema"] for tool in cfg["tools"]]


def _with_format_instruction(text: str, format_instruction: str) -> str:
    return f"{text.rstrip()}\n\n{format_instruction}"


def build_question_prompt(
    question: str,
    options: list[str],
    format_instruction: str,
    prompt_mode: str,
    abc_map: dict[int, str],
) -> str:
    normalize_prompt_mode(prompt_mode)
    option_text = "\n".join(f"{abc_map[idx]}. {option}" for idx, option in enumerate(options, start=1))
    question_text = QUESTION_TEMPLATE.format(question=question, options=option_text)
    return _with_format_instruction(question_text, format_instruction)


def _remove_dataset_format_line(text: str) -> str:
    body, _, last_line = text.rstrip().rpartition("\n")
    return body if last_line == _DEEPEYES_FORMAT_LINE else text


def _clean_thinklite_header(text: str) -> str:
    # Structured messages can carry the image separately from the first text part.
    image_prefix = "<image>\n" if text.startswith("<image>\n") else ""
    answer_prefix = image_prefix + _THINKLITE_ANSWER_INSTRUCTION
    old_header = answer_prefix + _THINKLITE_BOXED_INSTRUCTION
    if text.startswith(old_header):
        return answer_prefix + text[len(old_header):]
    return text


def build_user_content(user_content: str | list, format_instruction: str, prompt_mode: str) -> str | list:
    normalize_prompt_mode(prompt_mode)
    if isinstance(user_content, list):
        parts = list(user_content)
        for index, part in enumerate(parts):
            if isinstance(part, dict) and part.get("type") == "text":
                text = part["text"]
                if (
                    index == 1
                    and isinstance(parts[0], dict)
                    and parts[0].get("type") in ("image", "image_url")
                ):
                    text = text.removeprefix("\n")
                parts[index] = {**part, "text": _clean_thinklite_header(text)}
                break
        if parts and isinstance(parts[-1], dict) and parts[-1].get("type") == "text":
            last = parts[-1]
            text = _remove_dataset_format_line(last["text"])
            parts[-1] = {**last, "text": _with_format_instruction(text, format_instruction)}
        else:
            parts.append({"type": "text", "text": format_instruction})
        return parts
    user_content = _remove_dataset_format_line(_clean_thinklite_header(user_content))
    if user_content.startswith("<image>\n"):
        user_content = "<image>" + user_content[len("<image>\n"):]
    return _with_format_instruction(user_content, format_instruction)
