#!/usr/bin/env bash
# Install into two local venvs. Run from any directory on Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu_py="${GPU_BOOTSTRAP_PYTHON:-python3.10}"
evo_py="${EVO_BOOTSTRAP_PYTHON:-python3.12}"
"$gpu_py" -m venv .venv-gpu
"$evo_py" -m venv .venv-evo
.venv-gpu/bin/python -m sks fetch
.venv-gpu/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
.venv-gpu/bin/python -m pip install -r requirements/gpu.txt
.venv-evo/bin/python -m pip install -r requirements/evolution.txt
.venv-evo/bin/python -m pip install --no-deps -e upstream/gepa -e upstream/skydiscover -e upstream/kernelfoundry
.venv-gpu/bin/python -m sks check
