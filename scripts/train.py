"""Train OPO-8B and evaluate its exported checkpoints on V* and HR-Bench."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "opo_8b.yaml"
TRAIN_FILES = (
    "data_0.1.2_visual_toolbox_v2.parquet",
    "data_thinklite_reasoning_acc.parquet",
    "data_v0.8_visual_toolbox_v2.parquet",
)


def training_files(directory):
    # The Hugging Face snapshot has a data/ subdirectory; an extracted set of
    # the same three parquets can be supplied directly.
    for base in (directory, directory / "data"):
        files = sorted(base / name for name in TRAIN_FILES)
        if all(path.is_file() for path in files):
            return files
    raise ValueError(f"Expected the three DeepEyes training parquet files under {directory} or its data/ subdirectory")


def training_command(model, sources, checkpoints, end):
    return [
        sys.executable, "-u", "-m", "verl.trainer.main_ppo",
        "--config-path", str(CONFIG.parent), "--config-name", CONFIG.stem,
        "hydra.searchpath=" + json.dumps(["file://" + str(ROOT / "verl/trainer/config")], ensure_ascii=False),
        "actor_rollout_ref.model.path=" + json.dumps(str(model), ensure_ascii=False),
        "data.train_files=" + json.dumps([str(path) for path in sources], ensure_ascii=False),
        "trainer.default_local_dir=" + json.dumps(str(checkpoints), ensure_ascii=False),
        f"trainer.stop_after_step={end}",
    ]


def configure_environment():
    os.environ["OPO_REWARD_MODEL"] = "qwen3.7-flash"
    os.environ["OPO_EVIDENCE_MODEL"] = "qwen3.7-flash"
    for key, value in {
        "OPO_JUDGE_FORMAT_RETRIES": "2", "OPO_REWARD_MAX_RETRIES": "6",
        "OPO_REWARD_TIMEOUT": "120", "OPO_JUDGE_HTTP_POOL": "1",
        "OPO_JUDGE_MAX_CONCURRENCY": "4", "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        "MAX_JOBS": "2",
    }.items():
        os.environ.setdefault(key, value)


def execute_training(command, log_path):
    print(shlex.join(command), flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)


def latest_step(checkpoints):
    from recipe.opo.checkpoint_validation import validate_recovery_checkpoint

    tracker = checkpoints / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return 0
    step = int(tracker.read_text().strip())
    if not 0 < step <= 200:
        raise ValueError(f"Invalid checkpoint step {step} in {tracker}")
    validate_recovery_checkpoint(checkpoints, step)
    return step


def train(args, sources):
    from recipe.opo.atomic_io import atomic_write_json
    from recipe.opo.judge_client import required_configuration
    from recipe.opo.runtime_env import configure_runtime

    configure_runtime(judge=True)
    configure_environment()
    missing = [name for name in required_configuration() if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError("Set the following judge environment variables: " + ", ".join(missing))
    run = args.output_dir
    checkpoints = run / "checkpoints"
    protocol = {
        "model": str(args.model_path),
        "train_files": [str(path) for path in sources],
        "benchmarks": str(args.bench_dir),
        "reward_model": os.environ["OPO_REWARD_MODEL"],
        "evidence_model": os.environ["OPO_EVIDENCE_MODEL"],
        "training_config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
    }
    protocol_file = run / "training.json"
    if protocol_file.is_file():
        if json.loads(protocol_file.read_text()) != protocol:
            raise ValueError("The training inputs, reward models or configuration changed. Use a new --output-dir.")
    elif checkpoints.exists() or (run / "evaluation").exists():
        raise ValueError("The output directory contains a different run. Choose a new --output-dir.")
    else:
        atomic_write_json(protocol_file, protocol)
    latest = latest_step(checkpoints)
    for end in range(20, 201, 20):
        if latest < end:
            execute_training(training_command(args.model_path, sources, checkpoints, end),
                             run / f"train-through-{end}.log")
            latest = latest_step(checkpoints)
            if latest != end:
                raise RuntimeError(f"Expected a complete checkpoint at step {end}, got {latest}")
        hf_path = checkpoints / f"global_step_{end}" / "actor" / "huggingface"
        subprocess.run([
            sys.executable, "-u", "-m", "scripts.eval_checkpoint", "--model-path", str(hf_path),
            "--bench-dir", str(args.bench_dir), "--output-dir", str(run / "evaluation" / f"step_{end}"),
            "--gpus", "8", "--step", str(end),
        ], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen3-VL-8B-Instruct"),
                        help="Local Qwen3-VL-8B-Instruct directory (default: %(default)s)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/DeepEyes-Datasets-47k"),
                        help="DeepEyes-Datasets-47k directory (default: %(default)s)")
    parser.add_argument("--bench-dir", type=Path, default=Path("data/benchmarks"),
                        help="Directory containing vstar_bench/ and hrbench/ (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/OPO-8B"))
    parser.add_argument("--dry-run", action="store_true", help="Print the first training command and exit")
    args = parser.parse_args()
    for name in ("model_path", "data_dir", "bench_dir", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not (args.model_path / "config.json").is_file():
        parser.error("--model-path must contain a local Hugging Face config.json")
    vstar_splits = ("direct_attributes", "relative_position")
    vstar_ready = all((args.bench_dir / "vstar_bench" / split).is_dir() for split in vstar_splits)
    hr_ready = all((args.bench_dir / "hrbench" / f"hr_bench_{size}.tsv").is_file() for size in ("4k", "8k"))
    if not (vstar_ready and hr_ready):
        parser.error("--bench-dir must contain the V* splits and the HR-Bench 4K/8K TSV files")
    try:
        sources = training_files(args.data_dir)
        if args.dry_run:
            print(shlex.join(training_command(args.model_path, sources, args.output_dir / "checkpoints", 20)))
            return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args, sources)
    except BlockingIOError:
        parser.exit(1, "Another trainer is using this output directory.\n")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
