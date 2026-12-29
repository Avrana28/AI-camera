#!/usr/bin/env bash
# Launch the voice assistant with the camera credentials from .env.
#
# Usage:
#   ./run_assistant.sh              -> builds the RTSP URL from .env and runs
#   ./run_assistant.sh rtsp://...   -> uses the given URL instead
#
# Any other settings (LLM_DRY_RUN=1, TTS_TARGET=camera, WHISPER_LANGUAGE=en,
# ...) can be passed as env vars, e.g.:
#   LLM_DRY_RUN=1 ./run_assistant.sh
#
# Credentials are read from .env automatically; nothing sensitive is printed.
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -ge 1 ]; then
    exec .venv/bin/python -u main.py "$@"
fi

set -a && . ./.env && set +a
RTSP_URL="rtsp://kernCamera:$(.venv/bin/python -c 'import os,urllib.parse;print(urllib.parse.quote(os.environ["TAPO_PASS"],safe=""))')@${CAMERA_IP}:554/stream1"
export RTSP_URL
exec .venv/bin/python -u main.py