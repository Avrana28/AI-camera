#!/usr/bin/env bash
# Record a clip from the camera mic for offline A/B transcription tests.
#
# Usage:  ./record_clip.sh NAME [SECONDS]
#   e.g.  ./record_clip.sh timer1 15   ->  .scratch/timer1.wav (15 s)
#
# Credentials are read from .env automatically; nothing sensitive is typed
# or printed. Speak during the recording window.
set -euo pipefail
cd "$(dirname "$0")"

NAME="${1:?usage: ./record_clip.sh NAME [SECONDS]}"
SECS="${2:-15}"

set -a && . ./.env && set +a
RTSP_URL="rtsp://kernCamera:$(.venv/bin/python -c 'import os,urllib.parse;print(urllib.parse.quote(os.environ["TAPO_PASS"],safe=""))')@${CAMERA_IP}:554/stream1"

mkdir -p .scratch
OUT=".scratch/${NAME}.wav"
echo "Recording ${SECS}s to ${OUT} — SPEAK NOW"
.venv/bin/python test_pipeline.py "$RTSP_URL" --seconds "$SECS" --save-wav "$OUT"
echo
echo "saved: ${OUT}"