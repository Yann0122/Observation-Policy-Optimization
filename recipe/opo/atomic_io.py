"""Atomic publication of training and evaluation metadata."""
import json
import logging
import os
import stat
from pathlib import Path
import tempfile
import time


logger = logging.getLogger(__name__)
_IO_ATTEMPTS = 3
_IO_RETRY_DELAY = 0.2


def _retry_oserror(operation):
    for attempt in range(_IO_ATTEMPTS):
        try:
            return operation()
        except OSError:
            if attempt + 1 == _IO_ATTEMPTS:
                raise
            time.sleep(_IO_RETRY_DELAY * (attempt + 1))


def _named_path(path):
    path = Path(path)
    if not path.name or path.name in {".", ".."}:
        raise ValueError("Operation requires a named file or directory")
    return path


def safe_unlink(path):
    """Unlink one file or symlink; never follow a symlink or remove a directory."""
    path = _named_path(path)

    def remove():
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return
        if stat.S_ISDIR(mode):
            raise ValueError(f"Refusing file cleanup of a directory: {path}")
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    try:
        _retry_oserror(remove)
    except OSError as exc:
        logger.warning("Deferred file cleanup for %s: %s", path, exc)
        return False
    return True


def atomic_write_text(path, text):
    """Publish complete UTF-8 text, retaining the previous file if writing fails."""
    path = _named_path(path)
    if not isinstance(text, str):
        raise TypeError("Atomic text writes require a string")

    def write():
        if path.is_symlink() or path.is_dir():
            raise ValueError(f"Refusing metadata replacement of a link or directory: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
            temporary = Path(name)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                safe_unlink(temporary)

    _retry_oserror(write)


def atomic_write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
