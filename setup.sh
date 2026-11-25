#!/usr/bin/env bash
# Idempotent environment setup for person-id. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null || { echo "uv not found; install from https://docs.astral.sh/uv/" >&2; exit 1; }

[ -d .venv ] || uv venv --python 3.12 .venv
PY=.venv/bin/python

uv pip install --python "$PY" "insightface>=2.1" "onnxruntime-gpu[cuda,cudnn]" opencv-python numpy requests flask

# insightface pulls the CPU onnxruntime and some deps pull headless OpenCV; remove them,
# then reinstall the GPU/GUI wheels they may have clobbered.
uv pip uninstall --python "$PY" onnxruntime opencv-python-headless 2>/dev/null || true
uv pip install --python "$PY" --reinstall "onnxruntime-gpu[cuda,cudnn]" opencv-python

uv pip install --python "$PY" -e . --no-deps

if ! command -v v4l2-ctl >/dev/null; then
  echo "NOTE: v4l2-ctl missing. To list camera modes: sudo apt install v4l-utils" >&2
fi
echo "setup OK"
