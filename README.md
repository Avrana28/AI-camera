# Disclaimer this project was made by AI *(go at the end for more context)
# Local AI Voice Assistant for IP Cameras

A fully local voice assistant that runs against an RTSP IP camera (developed on a
Tapo TC70; any camera exposing an RTSP stream with audio works):

```
RTSP audio ──► openWakeWord ("hey jarvis") ──► capture until you stop talking
            ──► faster-whisper STT ──► local LLM (OpenAI-compatible API)
            ──► Piper TTS ──► spoken reply (PC speakers, or camera talkback)
```

Nothing is sent to the cloud: wake word, speech-to-text, language model, and
text-to-speech all run on the local machine.

## Features

- **Wake word** — openWakeWord's bundled `hey_jarvis` model (ONNX, ships inside
  the wheel).
- **Voice-activity capture** — silero VAD records from speech onset until ~5 s
  of trailing silence; hard cap 20 s (`MAX_CLIP_S` in `python/main.py`).
- **Speech-to-text** — faster-whisper on CPU (int8); the `base` model is
  downloaded to `python/models/` on first run.
- **LLM** — any OpenAI-compatible server (`/v1/chat/completions`).
- **Text-to-speech** — Piper neural voices, Italian/English auto-detected from
  the reply. Plays on the PC by default; with `TTS_TARGET=camera` the audio is
  written to a temporary MP3 and streamed to the camera's speaker via pytapo's
  Talk session.
- **Hand detection** — MediaPipe hand landmarker prints `✋ Hands detected`
  (a side channel usable for gestures).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/rtsp_demuxer.c` | C shared library: RTSP demux → 16 kHz mono PCM + RGB frames |
| `Makefile` | builds `librtsp_demuxer.so` |
| `python/main.py` | the assistant pipeline (ctypes bridge to the C library) |
| `python/tts.py` | Piper TTS backends (PC playback / camera talkback) |
| `python/say.py`, `python/say` | standalone "say anything" CLI (TTS testing) |
| `python/probe_tapo.py` | diagnostic: Tapo auth + two-way-audio capability |
| `python/test_pipeline.py` | offline pipeline test |
| `python/pyproject.toml`, `uv.lock` | Python dependencies |

## Prerequisites

### To build the C library

- `gcc` + `make`
- FFmpeg development libraries (libavformat, libavcodec, libswresample,
  libswscale, libavutil):

  ```sh
  # Debian / Ubuntu
  sudo apt install build-essential libavformat-dev libavcodec-dev \
      libswresample-dev libswscale-dev libavutil-dev
  # Fedora
  sudo dnf install gcc make ffmpeg-devel
  ```

### To run the assistant

- Python 3.10 – 3.12 (3.12 recommended; openwakeword is pinned `<0.5` because
  ≥0.5 requires tflite-runtime, which has no 3.12 wheels).
- [uv](https://docs.astral.sh/uv/) (recommended) or pip.
- PortAudio runtime for audio playback: `sudo apt install libportaudio2`.
- A local LLM server exposing an OpenAI-compatible API, e.g.:

  ```sh
  llama-server -m /path/to/model.gguf --port 8080
  ```

  Anything that answers `GET /v1/models` and `POST /v1/chat/completions` works
  (llama.cpp, ollama, LM Studio, vLLM, …).
- An IP camera with RTSP enabled. For Tapo cameras: create a **camera local
  account** (Tapo app → camera Settings → Advanced Settings → Camera Account)
  and use it in the RTSP URL — the cloud-account password does *not* work for
  RTSP. URL-encode special characters in the password (`@` → `%40`).

## Build

```sh
make          # produces ./librtsp_demuxer.so (gitignored build artifact)
make clean    # remove the artifact
```

## Python setup

```sh
cd python
uv sync       # creates .venv from uv.lock
# — or without uv:
python3 -m venv .venv
.venv/bin/pip install .
```

No manual model downloads are needed — on first run these are fetched
automatically into `python/models/` (gitignored):

- whisper `base` weights (faster-whisper; change size with `WHISPER_MODEL`)
- `hand_landmarker.task` (MediaPipe)
- Piper voices `it_IT-paola-medium` + `en_US-lessac-medium`

The wake-word model ships inside the openwakeword wheel.

## Configuration

Everything is configured via environment variables (defaults shown). Keep
secrets in `python/.env` (gitignored) or your shell — never in tracked files.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RTSP_URL` | — | `rtsp://USER:PASS@CAM_IP:554/stream1` (or pass as argv[1]) |
| `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | *(auto)* | Model id. **Set this explicitly** — auto-detect picks `data[0]` of `/models`, which may not be the loaded model |
| `LLM_API_KEY` | *(empty)* | Bearer token, if your server requires one |
| `LLM_MAX_TOKENS` | `512` | Max reply tokens |
| `LLM_TIMEOUT_S` | `300` | Request timeout (first call may load the model) |
| `LLM_DRY_RUN` | off | Print the LLM request instead of sending it |
| `WHISPER_MODEL` | `base` | `tiny` / `base` / `small` / `medium` |
| `VAD_THRESHOLD` | `0.5` | silero speech probability threshold |
| `TTS_ENABLED` | `1` | `0` disables spoken output |
| `TTS_TARGET` | `pc` | `pc` \| `camera` \| `both` |
| `TTS_VOICE` | *(auto)* | `it`, `en`, or a full voice id like `it_IT-paola-medium` |
| `CAMERA_IP` / `CAMERA_USER` | — | Camera IP and username (default `admin`); `probe_tapo.py` |
| `CAMERA_PASS` | — | Camera password; `probe_tapo.py`, and fallback cloud password for talkback |
| `TAPO_PASS` / `TAPO_PASS_CLOUD` | — | Talk playback (`TTS_TARGET=camera`): camera local account password and TP-Link cloud password (same values as `python/example.py`) |

## Run

```sh
cd python
RTSP_URL="rtsp://USER:PASS@CAM_IP:554/stream1" \
LLM_MODEL=your-model-id \
.venv/bin/python main.py
# or: .venv/bin/python main.py "rtsp://USER:PASS@CAM_IP:554/stream1"
```

Say **"hey jarvis"**, then speak (up to 20 s; it stops after 5 s of silence).
The transcript and the LLM reply are printed, and the reply is spoken aloud.

Quick TTS smoke test (no camera required):

```sh
python/say "Ciao, come stai?"
```

## Notes & troubleshooting

- The `onnxruntime` telemetry warning at startup is harmless.
- If the LLM server lists several models, always set `LLM_MODEL` explicitly —
  auto-detect takes the first entry, which may be unloaded/wrong.

- Camera talkback (`TTS_TARGET=camera`) writes a temporary MP3 and streams it
  through pytapo's Talk session (verified on the Tapo TC70). It needs the
  `ffmpeg` CLI on PATH and cleans up its temp files after each reply.
- `python/.env` is loaded by `say.py` and `tts.py`, but **not** by `main.py` —
  export `RTSP_URL` / `LLM_MODEL` in your shell (or source the file), or start
  `main.py` from a wrapper that does. Camera credentials for talkback are read
  from `.env` automatically.

*(context)
I was playing around with a local instance of Qwen4 and I wanted to test its capabilities; I started this project
and I never continued, from the tests I did it all seam to kind of work.
If you want to fork make it better or just use it I hope you enjoy I should have used the right license for that