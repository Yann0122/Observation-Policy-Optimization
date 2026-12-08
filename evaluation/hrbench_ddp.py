#!/usr/bin/env python3
"""Distributed inference for HR-Bench."""

import argparse
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm
from recipe.opo.crop_feedback import read_source_rgb
from recipe.opo.prompt_modes import DEFAULT_PROMPT_MODE, PROMPT_MODE_CHOICES, load_tool_schemas_for_mode
from evaluation import DEFAULT_MAX_NEW_TOKENS, generation_protocol
from evaluation.distributed import (
    ddp_setup, ddp_cleanup, extract_answer_text, gather_results, generate_one_turn, load_model_and_processor,
)
from evaluation.prediction_recovery import PredictionRecovery, protocol_identity, publish_predictions
from evaluation.vstar import (
    append_crop_turn,
    build_initial_messages,
    build_initial_print_messages,
    prepare_first_image,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Transformers VLM on HRBench with DDP")
    parser.add_argument("--model_path", type=str, required=True, help="Path to local HF model")
    parser.add_argument("--hrbench_path", type=str, required=True, help="Path to HRBench root")
    parser.add_argument("--save_path", type=str, required=True, help="Directory to save jsonl result files")
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Name used in saved filenames; defaults to model directory name",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["hr_bench_4k", "hr_bench_8k"],
        help="HRBench splits to evaluate",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Torch dtype used when loading the model",
    )
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Max new tokens per generation turn")
    parser.add_argument("--max_turns", type=int, default=10, help="Maximum tool-use turns per sample")
    parser.add_argument("--max_samples", type=int, default=-1, help="Max samples per split, -1 means all")
    parser.add_argument(
        "--trust_remote_code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to enable trust_remote_code when loading processor/model",
    )
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default=DEFAULT_PROMPT_MODE,
        choices=PROMPT_MODE_CHOICES,
        help="Prompt template used to wrap the HRBench question",
    )
    return parser.parse_args()


def decode_base64_to_image(base64_string: str) -> Image.Image:
    image_data = base64.b64decode(base64_string)
    return read_source_rgb(image_data)


def shard_df(df: pd.DataFrame, rank: int, world_size: int) -> List[Tuple[int, Dict[str, Any]]]:
    rows = []
    for idx in range(rank, len(df), world_size):
        rows.append((idx, df.iloc[idx].to_dict()))
    return rows


def run_single_sample(
    model,
    processor,
    idx: int,
    row: Dict[str, Any],
    device: str,
    max_new_tokens: int,
    max_turns: int,
    prompt_mode: str,
    tool_schemas: List[Dict[str, Any]],
) -> Dict[str, Any]:
    image = decode_base64_to_image(row["image"])

    question = row["question"]
    answer = row["answer"]
    answer_str = row[answer]
    options = [row["A"], row["B"], row["C"], row["D"]]
    category = row["category"]

    # Index 0 is the displayed scene; Qwen crops it at the resolution supplied by the dataset.
    crop_images = [image]
    print_messages = build_initial_print_messages(question, options, prompt_mode=prompt_mode)

    final_response = ""
    status = "success"
    error = None
    tool_call_count = 0

    try:
        first_image = prepare_first_image(image, processor, prompt_mode)
        messages = build_initial_messages(first_image, question, options, prompt_mode=prompt_mode)
        for _ in range(max_turns):
            response = generate_one_turn(
                model=model,
                processor=processor,
                messages=messages,
                device=device,
                max_new_tokens=max_new_tokens,
                tool_schemas=tool_schemas,
            )
            final_response = response
            print_messages.append({"role": "assistant", "content": response})

            has_answer = "<answer>" in response and "</answer>" in response
            crop_succeeded = append_crop_turn(
                response, messages, crop_images, print_messages=print_messages
            )
            if crop_succeeded is not None:
                tool_call_count += 1
                if crop_succeeded and has_answer:
                    break
                continue
            if has_answer:
                break
            status = "error"
            error = "missing_answer_or_tool_call"
            break
        else:
            status = "error"
            error = "max_turns_reached"
    except Exception as exc:
        status = "error"
        error = f"inference_error:{exc}"

    pred_answer = extract_answer_text(final_response)
    if status != "success" and not pred_answer:
        pred_answer = f"ERROR: {error}"

    save_info = {
        "idx": idx,
        "question": question,
        "answer": answer,
        "answer_str": answer_str,
        "pred_ans": pred_answer,
        "model_response": final_response,
        "pred_output": print_messages,
        "category": category,
        "tool_call_count": tool_call_count,
        "status": status,
    }
    if error is not None:
        save_info["error"] = error
    return save_info


def evaluate_split(
    model,
    processor,
    split_name: str,
    split_path: Path,
    args,
    output_dir: Path,
    rank: int,
    world_size: int,
    local_rank: int,
    tool_schemas: List[Dict[str, Any]],
) -> None:
    # HR-Bench embeds large base64 images; smoke runs should not read the full TSV on every rank.
    df = pd.read_csv(split_path, sep="\t", nrows=args.max_samples if args.max_samples > 0 else None)

    local_rows = shard_df(df, rank, world_size)
    recovery = PredictionRecovery(output_dir, split_name,
                                  protocol_identity(args, split_name, [split_path]))
    device = f"cuda:{local_rank}" if args.device == "cuda" else args.device
    pbar = tqdm(local_rows, desc=f"{split_name} rank{rank}", ncols=100, disable=(rank != 0))

    local_results = []
    for idx, row in pbar:
        result = recovery.load(idx)
        if result is None:
            result = run_single_sample(
                model=model,
                processor=processor,
                idx=idx,
                row=row,
                device=device,
                max_new_tokens=args.max_new_tokens,
                max_turns=args.max_turns,
                prompt_mode=args.prompt_mode,
                tool_schemas=tool_schemas,
            )
            recovery.save(idx, result)
        local_results.append(result)

    merged_results = gather_results(local_results)
    dist.barrier()

    if rank != 0:
        return

    output_path = output_dir / f"result_{split_name}_{args.model_name}.jsonl"
    protocol = generation_protocol(args.max_new_tokens, args.max_turns, args.prompt_mode, "transformers")
    publish_predictions(output_path, merged_results, len(df), protocol=protocol)

    print(f"[{split_name}] saved {len(merged_results)} samples to {output_path}")
    avg_tool_call_count = sum(item.get("tool_call_count", 0) for item in merged_results) / max(len(merged_results), 1)
    print(f"[{split_name}] avg tool calls: {avg_tool_call_count:.4f}")


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    args.model_name = args.model_name or model_path.name.rstrip("/")

    rank, world_size, local_rank = ddp_setup(args.device)

    try:
        hrbench_root = Path(args.hrbench_path)
        if not hrbench_root.exists():
            raise FileNotFoundError(f"HRBench path not found: {hrbench_root}")

        output_dir = Path(args.save_path) / args.model_name
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        model, processor = load_model_and_processor(args, local_rank)
        tool_schemas = load_tool_schemas_for_mode(args.prompt_mode)

        for split_name in args.splits:
            split_path = hrbench_root / f"{split_name}.tsv"
            if not split_path.is_file():
                raise FileNotFoundError(split_path)
            evaluate_split(
                model=model,
                processor=processor,
                split_name=split_name,
                split_path=split_path,
                args=args,
                output_dir=output_dir,
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
                tool_schemas=tool_schemas,
            )
    finally:
        ddp_cleanup()


if __name__ == "__main__":
    main()
