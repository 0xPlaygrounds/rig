#!/usr/bin/env bash
# The speech server of the trials, without docker, on port 18080 of this machine alone.
# What it needs stays in target/speech for the next run.
set -euo pipefail
: "${GITHUB_ACTIONS:?}"
dir=${SPEECH_DIR:-$PWD/target/speech}; mkdir -p "$dir"
export HF_HOME="$dir/models" UV_CACHE_DIR="$dir/uv-cache" UV_PYTHON_INSTALL_DIR="$dir/python"
[ -x "$dir/bin/uv" ] || { python3 -m venv "$dir"; "$dir/bin/pip" install -q uv; }
[ -d "$dir/speaches" ] || git clone -q --depth 1 https://github.com/speaches-ai/speaches "$dir/speaches"
cd "$dir/speaches"
"$dir/bin/uv" sync --quiet --frozen --compile-bytecode
nohup "$dir/bin/uv" run --frozen uvicorn --factory --host 127.0.0.1 --port 18080 speaches.main:create_app >"$dir/log" 2>&1 &
for model in Systran/faster-distil-whisper-small.en speaches-ai/Kokoro-82M-v1.0-ONNX; do
  curl -sSf --retry 60 --retry-all-errors --retry-delay 2 -X POST "http://127.0.0.1:18080/v1/models/$model" >/dev/null || { tail -n 30 "$dir/log"; exit 1; }
done
