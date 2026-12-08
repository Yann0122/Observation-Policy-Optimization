"""Environment shared by the training and evaluation launchers."""
import os
from pathlib import Path
import sys


def configure_runtime(*, judge=False):
    # GPU workers start as child processes and inherit this loader search path.
    cudnn = Path(sys.prefix) / "opo-cudnn/nvidia/cudnn/lib"
    if cudnn.is_dir():
        current = os.environ.get("LD_LIBRARY_PATH", "")
        paths = [p for p in current.split(os.pathsep) if p != str(cudnn)] if current else []
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(cudnn), *paths])

    if judge:
        os.environ.setdefault("OPO_JUDGE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
