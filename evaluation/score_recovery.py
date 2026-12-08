"""Durable valid benchmark scores, bound to predictions and the judge protocol."""
import hashlib
import json
from pathlib import Path

from recipe.opo.atomic_io import atomic_write_json


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ScoreRecovery:
    def __init__(self, output_dir, split_name, protocol):
        self.protocol_digest = _digest(protocol)
        self.root = Path(output_dir) / "score-recovery" / split_name / self.protocol_digest
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.root / "identity.json", protocol)

    def _identity(self, index, row):
        return {"version": 1, "index": index,
                "prediction_sha256": _digest(row),
                "protocol_sha256": self.protocol_digest}

    def _path(self, identity):
        return self.root / f"sample-{identity['index']}-{identity['prediction_sha256']}.json"

    def load(self, index, row):
        identity = self._identity(index, row)
        path = self._path(identity)
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            return None
        if not isinstance(record, dict) or record.get("identity") != identity:
            return None
        score = record.get("score")
        return score if type(score) is int and score in (0, 1) else None

    def score(self, index, row, scorer):
        if str(row.get("error", "")).startswith("inference_error:"):
            raise RuntimeError("Cannot score a benchmark inference runtime failure")
        saved = self.load(index, row)
        if saved is not None:
            return saved
        score = scorer(row)
        if type(score) is not int or score not in (0, 1):
            raise ValueError("Benchmark score must be exactly 0 or 1")
        identity = self._identity(index, row)
        atomic_write_json(self._path(identity), {"identity": identity, "score": score})
        return score
