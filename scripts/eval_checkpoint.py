"""Evaluate an OPO-8B checkpoint on the four V* and HR-Bench splits."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from evaluation import DEFAULT_MAX_NEW_TOKENS, generation_protocol
from evaluation.prediction_recovery import file_identity
from evaluation.score_recovery import ScoreRecovery
from evaluation.scoring import score_protocol, score_rows
from recipe.opo.atomic_io import atomic_write_json, atomic_write_text
from recipe.opo.judge_client import required_configuration
from recipe.opo.prompt_modes import DEFAULT_PROMPT_MODE
from recipe.opo.runtime_env import configure_runtime

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "OPO-8B"
SPLITS = {"vstar": ("direct_attributes", "relative_position"),
          "hrbench": ("hr_bench_4k", "hr_bench_8k")}
COUNTS = {"direct_attributes": 115, "relative_position": 76, "hr_bench_4k": 800, "hr_bench_8k": 800}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def input_identity(model, bench, protocol, scoring, step):
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError(f"No Hugging Face safetensors weights in {model}")
    files = weights + sorted(model.glob("*.json")) + sorted(model.glob("*.jinja"))
    for split in SPLITS["vstar"]:
        folder = bench / "vstar_bench" / split
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        annotations = {p.stem for p in folder.glob("*.json")}
        if len(images) != COUNTS[split] or {p.stem for p in images} != annotations or len(annotations) != len(images):
            raise ValueError(f"Expected {COUNTS[split]} image/annotation pairs in {folder}")
        for image in images:
            files.extend((image, image.with_suffix(".json")))
    for split in SPLITS["hrbench"]:
        tsv = bench / "hrbench" / f"{split}.tsv"
        if not tsv.is_file():
            raise FileNotFoundError(tsv)
        files.append(tsv)
    file_digest = hashlib.sha256(json.dumps([file_identity(p) for p in files]).encode()).hexdigest()
    code_digest = hashlib.sha256()
    for rel in ("evaluation/vstar.py", "evaluation/distributed.py", "evaluation/vstar_ddp.py", "evaluation/hrbench_ddp.py",
                "recipe/opo/prompts.py", "recipe/opo/prompt_modes.py", "recipe/opo/crop_feedback.py",
                "recipe/opo/configs/image_zoom_in_tool_qwen3vl_config.yaml", "configs/opo_8b.yaml"):
        code_digest.update((ROOT / rel).read_bytes())
    return {"checkpoint": str(model), "benchmarks": str(bench), "step": step, "files_sha256": file_digest,
            "generation_code_sha256": code_digest.hexdigest(), "generation": protocol, "scoring": scoring}


def prediction_rows(path, split, protocol):
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != COUNTS[split]:
            return None
        for row in rows:
            if not isinstance(row, dict) or not {"question", "answer", "pred_ans", "status"} <= row.keys():
                return None
            if row.get("generation_protocol") != protocol or str(row.get("error", "")).startswith("inference_error:"):
                return None
    except (ValueError, UnicodeError):
        return None
    return rows


def completed_summary(path, identity):
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj["step"] != identity["step"] or obj["scoring_protocol"] != identity["scoring"]:
            return None
        if any(obj[k] != v for k, v in identity["generation"].items()):
            return None
        if any(obj["splits"][k]["rows"] != count for k, count in COUNTS.items()):
            return None
        scores = obj["scores"]
        if all(math.isfinite(scores[k]) and 0 <= scores[k] <= 1 for k in ("vstar", "hr4k", "hr8k")):
            return obj
    except (KeyError, ValueError, UnicodeError, TypeError):
        pass
    return None


def evaluate(model, bench, output, gpus, step):
    protocol = generation_protocol(DEFAULT_MAX_NEW_TOKENS, 10, DEFAULT_PROMPT_MODE, "transformers")
    scoring = score_protocol()
    identity = input_identity(model, bench, protocol, scoring, step)
    signature = output / "evaluation-inputs.json"
    if signature.exists():
        if json.loads(signature.read_text(encoding="utf-8")) != identity:
            raise ValueError("The output directory belongs to another checkpoint, dataset or protocol. Choose a new directory.")
    else:
        if any(p.name != ".evaluation.lock" for p in output.iterdir()):
            raise ValueError("Use an empty directory for a new evaluation.")
        atomic_write_json(signature, identity)
    summary_path = output / "summary.json"
    previous = completed_summary(summary_path, identity)
    if previous:
        return previous
    predictions = output / MODEL_NAME
    split_results = {}
    for benchmark, splits in SPLITS.items():
        files = {s: predictions / f"result_{s}_{MODEL_NAME}.jsonl" for s in splits}
        for attempt in range(1, 4):
            pending = [s for s in splits if prediction_rows(files[s], s, protocol) is None]
            if not pending:
                break
            data_name = "vstar_bench" if benchmark == "vstar" else "hrbench"
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
                       "--module", f"evaluation.{benchmark}_ddp", "--model_path", str(model), "--model_name", MODEL_NAME,
                       f"--{data_name}_path", str(bench / data_name), "--save_path", str(output),
                       "--max_samples", "-1", "--max_new_tokens", str(DEFAULT_MAX_NEW_TOKENS), "--max_turns", "10",
                       "--splits", *pending]
            with (output / f"{benchmark}.log").open("a", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode and attempt == 3:
                raise RuntimeError(f"Inference failed. See {output / (benchmark + '.log')}") from subprocess.CalledProcessError(result.returncode, command)
        for split, path in files.items():
            rows = prediction_rows(path, split, protocol)
            if rows is None:
                raise RuntimeError(f"Incomplete {split} predictions; expected {COUNTS[split]} valid inference records.")
            scores = score_rows(rows, ScoreRecovery(predictions, split, scoring))
            for row, score in zip(rows, scores):
                row["acc"] = score
            atomic_write_text(path.with_name(path.stem + "_acc.jsonl"), "".join(json.dumps(row) + "\n" for row in rows))
            split_results[split] = {"rows": len(rows), "accuracy": sum(scores) / len(rows),
                                   "correct": sum(scores), "protocol_errors": sum(r["status"] != "success" for r in rows)}
    vstar = SPLITS["vstar"]
    scores = {"vstar": sum(split_results[s]["correct"] for s in vstar) / sum(COUNTS[s] for s in vstar),
              "hr4k": split_results["hr_bench_4k"]["accuracy"], "hr8k": split_results["hr_bench_8k"]["accuracy"]}
    summary = {"step": step, "scores": scores, "splits": split_results,
               "judge": scoring["judge_model"], "scoring_protocol": scoring, **protocol}
    atomic_write_json(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-path", type=Path, default=Path("models/OPO-8B"), help="Local checkpoint directory")
    parser.add_argument("--bench-dir", type=Path, default=Path("data/benchmarks"), help="V* and HR-Bench directory")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval-OPO-8B"),
                        help="One output directory per checkpoint and protocol")
    parser.add_argument("--gpus", type=int, default=8, help="Number of local inference GPUs")
    parser.add_argument("--step", type=int, help="Training step for the saved metrics.")
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    configure_runtime(judge=True)
    os.environ["OPO_REWARD_MODEL"] = "qwen3.8-flash"
    os.environ.setdefault("OPO_REWARD_MAX_RETRIES", "6")
    os.environ.setdefault("OPO_REWARD_TIMEOUT", "120")
    os.environ.setdefault("OPO_JUDGE_HTTP_POOL", "1")
    missing = [key for key in required_configuration() if not os.environ.get(key, "").strip()]
    if missing:
        parser.error("Missing judge configuration: " + ", ".join(missing))
    model, bench, output = (p.expanduser().resolve() for p in (args.model_path, args.bench_dir, args.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = evaluate(model, bench, output, args.gpus, args.step)
    print(json.dumps(result["scores"], indent=2))


if __name__ == "__main__":
    main()
