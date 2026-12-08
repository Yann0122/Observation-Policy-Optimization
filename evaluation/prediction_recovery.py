"""Durable per-sample predictions for one checkpoint and evaluation protocol."""
import hashlib
import json
import os
from pathlib import Path

from recipe.opo.crop_feedback import CROP_PROMPT_PROTOCOL
from recipe.opo.prompts import OPO_FORMAT_INSTRUCTION


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def file_identity(path):
    path = Path(path).resolve()
    if not path.exists():
        return [str(path), None, None]
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def protocol_identity(args, split_name, sources):
    model = Path(args.model_path).resolve()
    model_files = sorted(model.glob("*.safetensors")) + sorted(model.glob("*.json"))
    return {
        "version": 1, "backend": "transformers", "model": str(model),
        "response_format_instruction": OPO_FORMAT_INSTRUCTION,
        "crop_prompt_protocol": CROP_PROMPT_PROTOCOL,
        "model_files": [file_identity(path) for path in model_files],
        "inference_code": [[name, hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()]
                           for name in ["vstar.py", "distributed.py", "vstar_ddp.py", "hrbench_ddp.py"]],
        "split": split_name, "sources": [file_identity(path) for path in sources],
        "protocol": {
            "numeric_bbox_mode": "norm_1000",
            **{key: getattr(args, key, None) for key in (
                "max_samples", "max_new_tokens", "max_turns", "prompt_mode", "dtype", "trust_remote_code"
            )},
        },
    }


def validate_prediction(row, idx):
    required = {"idx", "question", "answer", "pred_ans", "status"}
    if not isinstance(row, dict) or not required <= row.keys() or row["idx"] != idx:
        raise RuntimeError("Invalid persisted benchmark sample")


class PredictionRecovery:
    def __init__(self, output_dir, split_name, identity):
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        self.root = Path(output_dir) / "prediction-recovery" / split_name / digest
        self.root.mkdir(parents=True, exist_ok=True)
        # Identical content on all ranks, each written atomically.
        atomic_json(self.root / "identity.json", identity)

    def path(self, idx):
        return self.root / f"sample-{idx}.json"

    def load(self, idx):
        path = self.path(idx)
        if not path.exists():
            return None
        try:
            row = json.loads(path.read_text())
            validate_prediction(row, idx)
        except (ValueError, UnicodeError, RuntimeError):
            # A damaged sample is recomputed; it must never become a score.
            return None
        # Failed inference is recorded for diagnosis, never cached as a label.
        if str(row.get("error", "")).startswith("inference_error:"):
            return None
        return row

    def save(self, idx, row):
        validate_prediction(row, idx)
        atomic_json(self.path(idx), row)
        if str(row.get("error", "")).startswith("inference_error:"):
            raise RuntimeError(f"Benchmark sample {idx} failed: {row['error']}")


def publish_predictions(path, rows, expected, *, protocol):
    if len(rows) != expected or {row.get("idx") for row in rows} != set(range(expected)):
        raise RuntimeError("Incomplete or duplicate benchmark sample coverage")
    for row in rows:
        validate_prediction(row, row["idx"])
        if str(row.get("error", "")).startswith("inference_error:"):
            raise RuntimeError("Cannot publish benchmark inference failures")
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in sorted(rows, key=lambda item: item["idx"]):
            published = {k: v for k, v in row.items() if k != "idx"}
            published["generation_protocol"] = protocol
            stream.write(json.dumps(published, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
