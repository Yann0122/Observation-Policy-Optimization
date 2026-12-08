"""Distributed greedy decoding shared by both evaluation benchmarks."""
from datetime import timedelta
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import torch
import torch.distributed as dist

from evaluation.vstar import configure_processor_for_opo, load_vlm_model


def ddp_setup(device: str) -> Tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("DDP environment variables not set. Use torchrun to launch this script.")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    backend = "nccl" if device == "cuda" else "gloo"
    # Independent shards can differ by much more than NCCL's default 10 min
    # while processing high-resolution multi-crop histories before gathering.
    dist.init_process_group(backend=backend, timeout=timedelta(hours=2))
    if device == "cuda":
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def ddp_cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def resolve_torch_dtype(dtype_name: str) -> Any:
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    return "auto"


def sanitize_generation_text(text: str) -> str:
    text = text.strip()
    for suffix in ("<|im_end|>", "<|endoftext|>"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].rstrip()
    return text


def extract_answer_text(response: str) -> str:
    if "<answer>" in response and "</answer>" in response:
        return response.split("<answer>", 1)[1].split("</answer>", 1)[0].strip()
    return response.strip()


def collect_images_from_messages(messages: List[Dict[str, Any]]) -> List[Image.Image]:
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image" and isinstance(item.get("image"), Image.Image):
                images.append(item["image"])
    return images


def move_inputs_to_device(inputs: Dict[str, Any], device: str) -> Dict[str, Any]:
    return {key: (value.to(device) if hasattr(value, "to") else value) for key, value in inputs.items()}


def load_model_and_processor(args, local_rank: int) -> Tuple[Any, Any]:
    from transformers import AutoProcessor

    model_path = Path(args.model_path)
    model_name = args.model_name or model_path.name.rstrip("/")
    dtype = resolve_torch_dtype(args.dtype)
    device = f"cuda:{local_rank}" if args.device == "cuda" else args.device

    print(f"[rank {local_rank}] Loading processor from {model_path} ...")
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=args.trust_remote_code,
    )
    configure_processor_for_opo(processor)

    print(f"[rank {local_rank}] Loading model from {model_path} ...")
    model = load_vlm_model(model_path, dtype=dtype, trust_remote_code=args.trust_remote_code)
    model = model.to(device)
    model.eval()
    print(f"[rank {local_rank}] Model loaded: {model_name}")
    return model, processor


def generate_one_turn(
    model,
    processor,
    messages: List[Dict[str, Any]],
    device: str,
    max_new_tokens: int,
    tool_schemas: List[Dict[str, Any]],
) -> str:
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        tools=tool_schemas,
    )
    images = collect_images_from_messages(messages)
    processor_kwargs = {
        "text": [text],
        "return_tensors": "pt",
        "padding": True,
    }
    if images:
        processor_kwargs["images"] = images
    inputs = processor(**processor_kwargs)
    inputs = move_inputs_to_device(inputs, device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return sanitize_generation_text(processor.decode(generated_ids, skip_special_tokens=False))


def gather_results(local_results: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, local_results)
    if dist.get_rank() != 0:
        return None
    merged = []
    for part in gathered:
        merged.extend(part)
    return merged
