#!/usr/bin/env python3
"""Run inference for one benchmark; use eval_checkpoint for full evaluation and scoring."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_commands(args):
    if args.gpus < 1:
        raise ValueError("gpus must be positive")
    if args.max_samples == 0 or args.max_samples < -1:
        raise ValueError("max-samples must be positive or -1 for all samples")
    for value in [args.model_path, args.data_path]:
        if not Path(value).expanduser().exists():
            raise ValueError(f"Path does not exist: {value}")
    if not args.model_name or Path(args.model_name).name != args.model_name or args.model_name in (".", ".."):
        raise ValueError("model-name must be a single filename component, e.g. OPO-8B")
    bench = args.benchmark
    output = str(Path(args.output_dir).expanduser().resolve())
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.gpus}",
           "--module", f"evaluation.{bench}_ddp", "--model_path", str(Path(args.model_path).expanduser().resolve()),
           f"--{'vstar_bench' if bench == 'vstar' else 'hrbench'}_path", str(Path(args.data_path).expanduser().resolve()),
           "--save_path", output, "--model_name", args.model_name,
           "--max_samples", str(args.max_samples)]
    commands = [cmd]
    return commands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=["vstar", "hrbench"], required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--model-name", choices=["OPO-8B"], default="OPO-8B")
    p.add_argument("--output-dir", default=str(ROOT / "outputs/evaluation"))
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--max-samples", type=int, default=-1)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    try:
        commands = build_commands(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
        return 0
    from recipe.opo.runtime_env import configure_runtime

    configure_runtime()
    output = Path(args.output_dir).expanduser().resolve()
    if (output / ".evaluation.lock").exists():
        p.error("Use a separate output directory for inference-only predictions.")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.model_name}_{args.benchmark}_run.json").write_text(json.dumps(vars(args), indent=2))
    for cmd in commands:
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
