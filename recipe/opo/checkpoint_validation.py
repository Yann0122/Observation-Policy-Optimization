"""Validate complete FSDP checkpoints before publishing the resume tracker."""
from pathlib import Path


def validate_recovery_checkpoint(root, step):
    current = Path(root) / f"global_step_{step}"
    if current.is_symlink() or not (current / "data.pt").is_file() or (current / "data.pt").stat().st_size == 0:
        raise RuntimeError("Missing resumable dataloader state")
    actor = current / "actor"
    if actor.is_symlink():
        raise RuntimeError("Linked recovery directory is not supported")
    config = actor / "fsdp_config.json"
    import json
    world = json.loads(config.read_text())["world_size"]
    if not isinstance(world, int) or world < 1:
        raise RuntimeError("Invalid recovery world size")
    for kind in ["model", "optim", "extra_state"]:
        for rank in range(world):
            path = actor / f"{kind}_world_size_{world}_rank_{rank}.pt"
            if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
                raise RuntimeError("Incomplete recovery rank set")

