#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python="${CONDA_PREFIX:?Activate the OPO Conda environment before installing dependencies}/bin/python"
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "OPO requires Python 3.10")'
"$python" -m pip install --upgrade pip wheel setuptools
"$python" -m pip install -r requirements-release.txt
"$python" -m pip install --no-build-isolation -c constraints-training.txt flash-attn
"$python" -m pip install --upgrade --no-deps --target "$CONDA_PREFIX/opo-cudnn" nvidia-cudnn-cu12==9.16.0.29
