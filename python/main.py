#!/usr/bin/env python3
"""RTSP smart-camera pipeline.

Connects to an RTSP stream through the C demuxer (librtsp_demuxer.so,
built by `make` in the repo root), feeds 16 kHz mono PCM to openWakeWord
for wake-word detection and RGB frames to MediaPipe's HandLandmarker
(Tasks API) for hand detection.

Voice assistant: when a wake word fires, the last ~1 s of audio plus
everything up to a pause is captured, transcribed with faster-whisper
(CPU), sent to a local OpenAI-compatible LLM endpoint, and the reply is
spoken aloud with Piper TTS (Italian voice by default). The LLM can also
invoke skills (harness in python/skills.py — timers in python/timers.py,
clock in python/clock.py); the skill registry is rendered into the system
prompt automatically.
Set LLM_DRY_RUN=1 to only print the request, TTS_ENABLED=0 to disable
speech output, and TIMERS_ENABLED=0 to switch the skills off.

Usage:
    python main.py rtsp://user:pass@camera:554/stream1
    RTSP_URL=rtsp://... python main.py

Customise behaviour by editing the on_wakeword() / on_hands() hooks below,
or the constants in the "Voice assistant" config block (env vars:
WAKEWORD_MODEL, WAKEWORD_THRESHOLD, WHISPER_MODEL, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_DRY_RUN,
WAKEWORD_PATIENCE,
TTS_ENABLED, TTS_TARGET, TTS_VOICE, TIMERS_ENABLED, TIMERS_MAX,
TIMER_SOUND, CAMERA_IP, CAMERA_USER, CAMERA_PASS, ...).

Vision: python/vision.py samples the camera every ~2 s and asks a VLM on the
LAN for a detailed scene summary (3-4 sentences: people, objects, anything
noteworthy); it is injected into the LLM context only after the wake word
(VISION_ENABLED=0 disables it, VISION_URL / VISION_MODEL point at the VLM
server).
"""

import ctypes
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Callable

import numpy as np

import skills  # skills harness (python/skills.py); skill modules self-register

try:
    from vision import monitor_from_env, set_active_monitor  # python/vision.py
except ImportError as exc:
    print(f"[warn] vision monitor unavailable: {exc}")
    monitor_from_env = None
    set_active_monitor = None

_HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# C bridge
# --------------------------------------------------------------------------

def _load_library() -> ctypes.CDLL:
    """Load librtsp_demuxer.so from the repo root or next to this file."""
    candidates = [
        os.path.join(_HERE, os.pardir, "librtsp_demuxer.so"),
        os.path.join(_HERE, "librtsp_demuxer.so"),
        "librtsp_demuxer.so",  # via LD_LIBRARY_PATH / system paths
    ]
    for path in candidates:
        if os.path.isfile(path):
            return ctypes.CDLL(path)
    raise FileNotFoundError(
        "librtsp_demuxer.so not found. Run `make` in the repo root "
        f"(looked in: {', '.join(candidates)})"
    )


class FastRTSP:
    """ctypes wrapper around the polling C demuxer API."""

    def __init__(self, url: str):
        lib = _load_library()
        self._lib = lib

        lib.rtsp_create.argtypes = [ctypes.c_char_p]
        lib.rtsp_create.restype = ctypes.c_void_p

        lib.rtsp_start.argtypes = [ctypes.c_void_p]
        lib.rtsp_start.restype = ctypes.c_int

        lib.rtsp_is_alive.argtypes = [ctypes.c_void_p]
        lib.rtsp_is_alive.restype = ctypes.c_int

        lib.rtsp_wait_ready.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.rtsp_wait_ready.restype = ctypes.c_int

        # int rtsp_get_audio(void*, int16_t *buf, int max_samples) -> samples
        lib.rtsp_get_audio.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
        ]
        lib.rtsp_get_audio.restype = ctypes.c_int

        # int rtsp_get_video_info(void*, *w, *h, *ch) -> 1 if geometry known
        lib.rtsp_get_video_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.rtsp_get_video_info.restype = ctypes.c_int

        # int rtsp_get_video_frame(void*, uint8_t *buf, w, h, ch) -> bytes or 0
        lib.rtsp_get_video_frame.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.rtsp_get_video_frame.restype = ctypes.c_int

        lib.rtsp_stop.argtypes = [ctypes.c_void_p]
        lib.rtsp_stop.restype = None

        lib.rtsp_get_error.argtypes = [ctypes.c_void_p]
        lib.rtsp_get_error.restype = ctypes.c_char_p

        self._url = url
        self._handle = None
        self._audio_buf = np.zeros(4096, dtype=np.int16)
        self._frame_buf = None  # allocated lazily once geometry is known
        self._w = self._h = self._ch = 0

    # -- lifecycle ---------------------------------------------------------

    def start(self, ready_timeout_s: float = 15.0) -> None:
        """Create + start the stream; raise RuntimeError on failure."""
        self._handle = self._lib.rtsp_create(self._url.encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"rtsp_create failed for {self._url!r}")
        if self._lib.rtsp_start(self._handle) != 0:
            raise RuntimeError(self._error() or "rtsp_start failed")
        if self._lib.rtsp_wait_ready(self._handle, int(ready_timeout_s * 1000)) != 1:
            detail = self._error() or "stream did not become ready"
            self._lib.rtsp_stop(self._handle)
            self._handle = None
            raise RuntimeError(f"{detail} ({self._url})")

    def is_alive(self) -> bool:
        return bool(self._handle) and self._lib.rtsp_is_alive(self._handle) == 1

    def close(self) -> None:
        if self._handle:
            self._lib.rtsp_stop(self._handle)
            self._handle = None
        self._frame_buf = None

    def _error(self) -> str:
        if not self._handle:
            return ""
        err = self._lib.rtsp_get_error(self._handle)
        return err.decode("utf-8", "replace") if err else ""

    # -- data --------------------------------------------------------------

    def get_audio(self, max_samples: int = 4096) -> np.ndarray:
        """Return up to `max_samples` int16 samples (view; valid until next call)."""
        if max_samples > self._audio_buf.size:
            self._audio_buf = np.zeros(max_samples, dtype=np.int16)
        n = self._lib.rtsp_get_audio(
            self._handle,
            self._audio_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            max_samples,
        )
        return self._audio_buf[:n]

    def get_frame(self):
        """Return the next decoded RGB frame as (h, w, 3) uint8, or None."""
        if not self._handle:
            return None
        w, h, ch = (ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0))
        if self._lib.rtsp_get_video_info(
            self._handle,
            ctypes.byref(w), ctypes.byref(h), ctypes.byref(ch),
        ) != 1:
            return None  # still probing, or stream has no video
        if (w.value, h.value) != (self._w, self._h) or self._frame_buf is None:
            self._w, self._h = w.value, h.value
            self._frame_buf = np.zeros((self._h, self._w, 3), dtype=np.uint8)
        n = self._lib.rtsp_get_video_frame(
            self._handle,
            self._frame_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._w, self._h, 3,
        )
        if n <= 0:
            return None  # no frame queued right now
        return self._frame_buf


# --------------------------------------------------------------------------
# Wake word (openWakeWord)
# --------------------------------------------------------------------------

WAKEWORD_THRESHOLD = float(os.environ.get("WAKEWORD_THRESHOLD", "0.5"))
# Consecutive 80 ms slots at/above the threshold required before a wake fires.
# The custom Italian "jarvis" model scores a wake as a short 3-6 slot burst,
# so a single hot slot is a weak signal. Measured on 10.7 h of real audio
# (threshold 0.5): patience 1 => ~2.4 false wakes/hr, 2 => ~0.8, 3 => ~0.35,
# 4 => ~0.09; recall on 130 held-out clips: ~99% (p1-p2), ~86-90% (p3),
# ~62-87% (p4). Patience 1 restores the old single-slot behaviour.
WAKEWORD_PATIENCE = int(os.environ.get("WAKEWORD_PATIENCE", "3"))
WAKEWORD_COOLDOWN_S = 4.0  # ignore repeat detections for this long
# Wake-word model selection. May be either:
#   - a substring of a model file name (e.g. "alexa", "hey_jarvis", "jarvis"), or
#   - a direct path to a custom .onnx model (e.g. a freshly trained Italian
#     "jarvis"). Models dropped into python/models/ (next to hand_landmarker.task)
#     are picked up automatically and take precedence over bundled ones.
# Default is the custom Italian "jarvis" (python/models/jarvis.onnx; custom
# models take precedence over bundled ones). If that file is missing, the
# "jarvis" substring falls back to the bundled English hey_jarvis; a name that
# matches nothing falls back to alexa (with a warning).
WAKEWORD_MODEL = os.environ.get("WAKEWORD_MODEL", "jarvis")


def _wakeword_candidates():
    """All .onnx wake-word candidates: python/models/ (custom) + openwakeword bundled."""
    candidates = []
    custom_dir = os.path.join(_HERE, "models")
    if os.path.isdir(custom_dir):
        candidates += [
            os.path.join(custom_dir, f)
            for f in sorted(os.listdir(custom_dir))
            if f.endswith(".onnx")
        ]
    try:
        import openwakeword

        res = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    except Exception:
        return candidates
    if os.path.isdir(res):
        skip = {"melspectrogram", "embedding_model", "silero_vad"}
        candidates += [
            os.path.join(res, f)
            for f in sorted(os.listdir(res))
            if f.endswith(".onnx") and f.rsplit(".", 1)[0] not in skip
        ]
    return candidates


def _resolve_wakeword_models():
    """Resolve which wake-word model(s) to load, honouring WAKEWORD_MODEL."""
    models = _wakeword_candidates()
    if not models:
        return []
    wanted = (WAKEWORD_MODEL or "").strip()
    # 1) Direct path to a .onnx file (a custom model).
    if wanted.endswith(".onnx") and os.path.isfile(wanted):
        return [wanted]
    # 2) Substring match on candidate file names (e.g. "alexa", "jarvis").
    if wanted:
        matches = [m for m in models if wanted.lower() in os.path.basename(m).lower()]
        if matches:
            return [matches[0]]
        print(
            f"[warn] wake word '{wanted}' not found among available models; "
            "falling back to the default",
            file=sys.stderr,
        )
    # 3) Default: prefer "alexa" (Italian-friendly), else the first candidate.
    for m in models:
        if "alexa" in os.path.basename(m).lower():
            return [m]
    return models[:1]


def load_wakeword():
    """Instantiate the openWakeWord Model (tolerant of 0.4.x / 0.6.x APIs)."""
    from openwakeword.model import Model

    paths = _resolve_wakeword_models()
    if not paths:
        raise RuntimeError("no wake-word models found (bundled or in python/models/)")
    try:
        return Model(wakeword_model_paths=paths)  # 0.4.x / newer API
    except TypeError:
        names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        return Model(wakeword_models=names)  # older API


def _wakeword_slot(name: str, score: float, now: float, wake_run: dict[str, int],
                   last_wake: float, speaking: threading.Event) -> bool:
    """Process one 80 ms prediction slot; return True when a wake should fire.

    Updates the per-model consecutive-slot counter in `wake_run` (a fire needs
    WAKEWORD_PATIENCE consecutive slots at/above WAKEWORD_THRESHOLD, the cooldown
    must have elapsed, and the assistant must not be speaking). Mirrors the
    measured logic in training/patience_sim.py. On a fire the caller must set
    `last_wake = now` and reset `wake_run[name] = 0` so the next wake needs a
    fresh streak.
    """
    run = wake_run.get(name, 0) + 1 if score >= WAKEWORD_THRESHOLD else 0
    wake_run[name] = run
    return (run >= WAKEWORD_PATIENCE
            and now - last_wake > WAKEWORD_COOLDOWN_S
            and not speaking.is_set())  # don't re-trigger on our own TTS voice


# --------------------------------------------------------------------------
# Hands (MediaPipe Tasks API)
# --------------------------------------------------------------------------

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = os.path.join(_HERE, "models", "hand_landmarker.task")
HANDS_COOLDOWN_S = 2.0


def _ensure_hand_model() -> str:
    """Download hand_landmarker.task once, return its path."""
    if os.path.isfile(HAND_MODEL_PATH):
        return HAND_MODEL_PATH
    os.makedirs(os.path.dirname(HAND_MODEL_PATH), exist_ok=True)
    print(f"Downloading hand model -> {HAND_MODEL_PATH} ...")
    import requests

    r = requests.get(HAND_MODEL_URL, timeout=60)
    r.raise_for_status()
    with open(HAND_MODEL_PATH, "wb") as f:
        f.write(r.content)
    return HAND_MODEL_PATH


def load_hands():
    """Create a MediaPipe HandLandmarker (VIDEO running mode). None on failure."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        model_path = _ensure_hand_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            num_hands=2,
            min_hand_detection_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO,
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
        landmarker._mp = mp  # keep reference for mp.Image construction
        return landmarker
    except Exception as exc:  # noqa: BLE001 - vision is optional
        print(f"[warn] hand detection disabled: {exc}")
        return None


# Ringtone stop gesture: a steady thumbs-up (while a ring is playing — the
# main loop gates on _ring_active()).  Held this long before it counts.
HAND_STOP_HOLD_S = float(os.environ.get("HAND_STOP_HOLD_S", "0.4"))

# Thumbs-up geometry from the 21 hand landmarks (MediaPipe indexing:
# 0=wrist, 4=thumb tip, 9=middle MCP, finger i has MCP/PIP/DIP/TIP at
# 5i..5i+3 for i=1..4).  Image coordinates: y grows downward.
_THUMB_TIP, _THUMB_MCP, _MIDDLE_MCP, _WRIST = 4, 2, 9, 0
_CURLED_FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))  # (tip, pip) pairs


def _is_thumbs_up(hand) -> bool:
    """Heuristic thumbs-up: a fist (all four fingers curled) with the thumb
    extended away from the palm and pointing up in image space.

    Curled = tip closer to the wrist than the finger's PIP joint — true
    regardless of how the hand is rotated.  Extended = thumb tip clearly
    farther from the middle MCP than a folded thumb would be.  Up = tip
    above both the thumb MCP and the wrist."""
    def dist(a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    wrist = hand[_WRIST]
    palm = dist(wrist, hand[_MIDDLE_MCP])
    if palm < 1e-6:
        return False
    if not all(dist(hand[t], wrist) < dist(hand[p], wrist)
               for t, p in _CURLED_FINGERS):
        return False  # fingers extended — not a fist
    if dist(hand[_THUMB_TIP], hand[_MIDDLE_MCP]) < 0.7 * palm:
        return False  # thumb folded across the palm
    tip, mcp = hand[_THUMB_TIP], hand[_THUMB_MCP]
    return tip.y < mcp.y and tip.y < wrist.y


# --------------------------------------------------------------------------
# Voice assistant — wake word -> clip -> STT (faster-whisper) -> local LLM
# --------------------------------------------------------------------------

SAMPLE_RATE = 16000

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "medium")  # tiny/base/small/medium
# "auto" / "detect" / "none" -> whisper language auto-detection;
# anything else forces that language (e.g. "it", "en"). Default "it": the
# assistant is tuned for Italian and auto-detect is unreliable on short phrases.
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "it").strip().lower()
if WHISPER_LANGUAGE in ("auto", "detect", "none"):
    WHISPER_LANGUAGE = ""
WHISPER_BEAM = int(os.environ.get("WHISPER_BEAM", "5"))
# silero VAD filter inside faster-whisper: strips silence, prevents
# hallucinated subtitles on silent/noise-only clips ("0" to disable)
WHISPER_VAD_FILTER = os.environ.get("WHISPER_VAD_FILTER", "1").strip().lower() in ("1", "true", "yes", "on")
WHISPER_INITIAL_PROMPT = "Ciao! Come posso aiutarti oggi?"  # bias decoding toward Italian
WHISPER_DOWNLOAD_ROOT = os.path.join(_HERE, "models")

PREROLL_S = float(os.environ.get("PREROLL_S", "2.0"))  # audio kept *before* the wake word fires
VAD_THRESHOLD = float(os.environ.get("VAD_THRESHOLD", "0.5"))  # silero speech probability
SILENCE_END_S = float(os.environ.get("SILENCE_END_S", "5.0"))  # stop capturing after this much trailing silence
MAX_CLIP_S = float(os.environ.get("MAX_CLIP_S", "30.0"))  # hard cap on capture length
MIN_CLIP_S = float(os.environ.get("MIN_CLIP_S", "0.8"))  # discard captures shorter than this
NO_SPEECH_ABORT_S = float(os.environ.get("NO_SPEECH_ABORT_S", "8.0"))  # abort capture if nothing is said after wake word
FIXED_CAPTURE_S = float(os.environ.get("FIXED_CAPTURE_S", "6.0"))  # fallback capture length when VAD is unavailable

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "")        # empty -> auto-detect via GET /models
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")    # sent as bearer token if set
# Cap on reply length, not a target — the model stops at its natural end, so
# short replies are unaffected; the ceiling only matters for long answers.
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "1024"))
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "300"))  # model load can be slow
LLM_DRY_RUN = os.environ.get("LLM_DRY_RUN", "").lower() in ("1", "true", "yes")
# Short-term conversational memory: keep the last N exchanges (2 messages each)
# so follow-ups ("e domattina?") have context. 0 = stateless (old behavior).
LLM_HISTORY_TURNS = int(os.environ.get("LLM_HISTORY_TURNS", "3"))
# Drop the memory after this much idle time so stale exchanges don't leak
# into a later, unrelated conversation.
LLM_HISTORY_TTL_S = float(os.environ.get("LLM_HISTORY_TTL_S", "600"))

# Reasoning models (Qwen3/Qwen4 hybrids, etc.) emit a hidden "thinking"
# channel before the visible reply. Policy — env var here, overridable at
# runtime via assistant_config.json (see _runtime_config):
#   off  (default) — never think: fastest replies for short voice commands
#   on             — always think: best for open/complex questions
#   auto           — decide per utterance: complex requests get thinking,
#                    quick commands answer immediately (_thinking_policy)
# Servers whose template ignores chat_template_kwargs are unaffected.
LLM_ENABLE_THINKING = os.environ.get("LLM_ENABLE_THINKING", "off").strip().lower()
if LLM_ENABLE_THINKING in ("1", "true", "yes"):
    LLM_ENABLE_THINKING = "on"

TTS_ENABLED = os.environ.get("TTS_ENABLED", "1").lower() in ("1", "true", "yes")
TTS_TARGET = os.environ.get("TTS_TARGET", "pc").strip().lower()  # pc|camera|both

# Skills harness: the LLM invokes registered skills by emitting a
# SKILL: {...} line in its reply (protocol + parser in python/skills.py).
# python/timers.py registers timer_set/list/cancel; python/clock.py
# registers current_time and provides the day-granularity date line used by
# build_system_prompt(); python/websearch.py registers web_search (local
# searXNG) and marks its result for follow-up summarisation.
# TIMERS_ENABLED=0 turns the whole skill system off (model sees no skills and
# keeps the old "I can't do that" honesty; the date line is omitted too).
TIMERS_ENABLED = os.environ.get("TIMERS_ENABLED", "1").strip().lower() in (
    "1", "true", "yes", "on",
)
if TIMERS_ENABLED:
    import clock        # noqa: F401 — import side effect registers current_time
    import timers       # noqa: F401 — import side effect registers timer_set/list/cancel
    import websearch    # noqa: F401 — import side effect registers web_search
else:
    clock = None
    timers = None
    websearch = None

ASSISTANT_SYSTEM_PROMPT = (
    "You are a concise voice assistant embedded in a smart camera. "
    "The following user utterance was transcribed from live speech. "
    "Answer briefly and conversationally; your reply may be read aloud. "
    "You can chat, answer questions, and give information, and you can act "
    "for the user through the skills listed below — anything not in that "
    "list is impossible (no smart-home control, no device actions). "
    "Never claim to have done something you cannot actually do; if the user "
    "asks for an action you cannot perform, say so briefly and politely. "
    "When a user message starts with a bracketed camera line "
    "('[Contesto telecamera — ...]'), it is a recent automatic description "
    "of the room from your camera; use it only when it helps answer."
)


def build_system_prompt() -> str:
    """Base prompt + today's date + the auto-generated skills section."""
    parts = [ASSISTANT_SYSTEM_PROMPT]
    if clock is not None:
        # Day granularity only: a per-minute timestamp would change the
        # prompt every minute and bust the llama.cpp KV-cache prefix on
        # every request.  The exact clock time is fetched on demand through
        # the current_time skill instead.
        parts.append(clock.prompt_date_line())
    section = skills.render_prompt()
    if section:
        parts.append(section)
    return "\n\n".join(parts)


def _bundled_silero_path() -> str:
    """Locate the silero_vad.onnx that openwakeword ships inside its wheel."""
    import openwakeword

    path = os.path.join(
        os.path.dirname(openwakeword.__file__), "resources", "models", "silero_vad.onnx"
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"bundled silero VAD model not found: {path}")
    return path


class SileroVAD:
    """Speech/no-speech detector built on the openwakeword-bundled silero_vad.onnx.

    Mirrors openwakeword's own reference wrapper (openwakeword/vad.py): audio
    is fed in 480-sample frames (30 ms @ 16 kHz — the chunk size this export
    is tuned for), normalised to float32 via /32767, with the recurrent state
    carried across frames.  The model takes ``input`` [1, n], an int64 ``sr``
    scalar and state ``h``/``c`` [2, 1, 64]; it returns a speech probability
    plus updated state.
    """

    FRAME = 480  # samples per model call (30 ms @ 16 kHz), per openwakeword

    def __init__(self) -> None:
        import onnxruntime as ort

        self._sess = ort.InferenceSession(
            _bundled_silero_path(), providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def chunk_probabilities(self, pcm_i16: np.ndarray) -> list:
        """Run VAD over one buffer; return one speech probability per 30 ms frame."""
        x = (pcm_i16 / 32767.0).astype(np.float32)
        probs = []
        for i in range(0, x.size, self.FRAME):
            sub = x[i : i + self.FRAME]
            if sub.size < self.FRAME:
                sub = np.pad(sub, (0, self.FRAME - sub.size))
            out = self._sess.run(
                None,
                {"input": sub[None, :], "sr": self._sr, "h": self._h, "c": self._c},
            )
            probs.append(float(np.asarray(out[0]).ravel()[0]))
            self._h, self._c = out[1], out[2]
        return probs


class WhisperSTT:
    """faster-whisper (CTranslate2) wrapper; the model loads on a background thread.

    ``load()`` is meant to run on a daemon thread at startup (it may download
    weights on first use).  ``transcribe()`` waits for readiness, then runs
    CPU int8 inference on int16 mono PCM.
    """

    def __init__(
        self,
        model_size: str,
        download_root: str,
        language: str = "",
        beam: int = 1,
        initial_prompt: str | None = None,
    ) -> None:
        self._size = model_size
        self._root = download_root
        self._language = language  # "" -> auto-detect
        self._beam = beam
        self._initial_prompt = initial_prompt
        self._model = None
        self._error: str | None = None
        self._ready = threading.Event()

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel

            print(f"Loading whisper '{self._size}' (first run downloads weights) ...")
            self._model = WhisperModel(
                self._size,
                device="cpu",
                compute_type="int8",
                download_root=self._root,
            )
            print("Whisper model ready.")
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            print(f"[warn] speech-to-text unavailable: {exc}")
        finally:
            self._ready.set()

    def transcribe(self, pcm_i16: np.ndarray) -> tuple:
        if not self._ready.wait(timeout=180.0):
            raise RuntimeError("whisper model load timed out")
        if self._model is None:
            raise RuntimeError(self._error or "whisper model not loaded")
        audio = pcm_i16.astype(np.float32) / 32768.0
        segments, info = self._model.transcribe(
            audio,
            language=self._language or None,
            beam_size=self._beam,
            condition_on_previous_text=False,
            initial_prompt=self._initial_prompt,
            vad_filter=WHISPER_VAD_FILTER,
        )
        text = " ".join(seg.text for seg in segments)
        return text, getattr(info, "language", None)


# --- OpenAI-compatible local LLM client ------------------------------------

_detected_llm_model = ""


def _detect_llm_model(base: str) -> str:
    """Ask the server which model to use (GET {base}/models).

    Prefers a model the server reports as already ``loaded`` (status.value,
    an extension used by some model managers) over blindly taking the first
    entry: on VRAM/RAM-constrained machines, requesting an unloaded model
    can trigger a load that collides with the model already resident.
    """
    global _detected_llm_model
    import requests

    r = requests.get(f"{base}/models", timeout=15)
    r.raise_for_status()
    data = r.json().get("data") or []
    if not data:
        raise RuntimeError(f"no models reported by {base}/models")

    def _id(entry: dict) -> str:
        return entry.get("id") or entry.get("name") or ""

    def _is_loaded(entry: dict) -> bool:
        status = entry.get("status")
        return isinstance(status, dict) and status.get("value") == "loaded"

    loaded = [e for e in data if _is_loaded(e)]
    entry = loaded[0] if loaded else data[0]
    model = _id(entry)
    if not model:
        raise RuntimeError("model list contains no usable id")
    note = "" if loaded else "  (none loaded; server will load it on first request)"
    print(f"[llm] using model: {model}{note}")
    _detected_llm_model = model
    return model


# --- Hot-swappable runtime config --------------------------------------------
# assistant_config.json (next to main.py) overrides the env-var defaults and
# is re-read whenever the file changes, so settings can be flipped between
# utterances without restarting the assistant. Known keys:
#   {"llm_enable_thinking": "off"|"on"|"auto", "llm_max_tokens": 1024}
# Git-ignored; edit it while the assistant runs to A/B configurations.
CONFIG_PATH = os.path.join(_HERE, "assistant_config.json")
_config_cache: dict = {}
_config_mtime: float | None = None


def _runtime_config() -> dict:
    """Config-file overrides, reloaded automatically when the file changes."""
    global _config_cache, _config_mtime
    try:
        mtime = os.path.getmtime(CONFIG_PATH)
    except OSError:
        if _config_cache:
            print("[config] assistant_config.json removed — using env defaults")
            _config_cache, _config_mtime = {}, None
        return _config_cache
    if mtime == _config_mtime:
        return _config_cache
    import json

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("top level must be a JSON object")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] ignoring {os.path.basename(CONFIG_PATH)}: {exc}")
        _config_mtime = mtime  # don't re-warn on every request
        return _config_cache
    _config_cache, _config_mtime = data, mtime
    print(f"[config] assistant_config.json changed: {data}")
    return _config_cache


def _cfg_int(cfg: dict, key: str, default: int) -> int:
    try:
        return int(cfg.get(key, default))
    except (TypeError, ValueError):
        print(f"[warn] {key} is not an integer; using {default}")
        return default


def _cfg_float(cfg: dict, key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        print(f"[warn] {key} is not a number; using {default}")
        return default


def _cfg_bool(cfg: dict, key: str, default: bool) -> bool:
    val = cfg.get(key, default)
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


# Under llm_enable_thinking=auto, utterances matching this look like requests
# for explanation/analysis and get the thinking channel; short commands
# ("che ore sono", "imposta un timer di 5 minuti") answer immediately.
_COMPLEX_REQUEST_RE = re.compile(
    r"\b(spiegami|spiega|spiegare|raccontami|racconta|raccontare|approfondisci|"
    r"approfondire|approfondimento|analizza|analizzare|confronta|confrontare|"
    r"dettaglia|dettagliare|perch(?:é|e)|come funziona|cosa sono|cosa significa|"
    r"cosa vuol dire|dimmi di|parlami di|ricerca|ricercare|cerca su|explain|"
    r"why|how does|tell me about|research|compare|analyze)\b",
    re.IGNORECASE,
)
AUTO_THINK_MIN_WORDS = 12  # utterances at least this long also get thinking


def _thinking_policy(text: str) -> tuple:
    """Return (enable_thinking, reason) for one utterance."""
    cfg = _runtime_config()
    mode = str(cfg.get("llm_enable_thinking", LLM_ENABLE_THINKING)).strip().lower()
    if mode in ("on", "1", "true", "yes"):
        return True, "always"
    if mode == "auto":
        if _COMPLEX_REQUEST_RE.search(text):
            return True, "auto: complex request"
        n_words = len(text.split())
        if n_words >= AUTO_THINK_MIN_WORDS:
            return True, f"auto: long utterance ({n_words} words)"
        return False, "auto: quick command"
    if mode not in ("off", "0", "false", "no", ""):
        print(f"[warn] unknown llm_enable_thinking {mode!r}; using off")
    return False, "always off"


def build_llm_request(text: str, history: list | None = None) -> tuple:
    """Return (url, headers, payload) for an OpenAI-compatible chat request."""
    cfg = _runtime_config()
    base = LLM_BASE_URL.rstrip("/")
    model = LLM_MODEL or _detected_llm_model or _detect_llm_model(base)
    messages = [{"role": "system", "content": build_system_prompt()}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": text})
    max_tokens = _cfg_int(cfg, "llm_max_tokens", LLM_MAX_TOKENS)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
    }
    # Qwen-style jinja templates honour this switch; other servers ignore
    # unknown chat_template_kwargs.
    thinking, why = _thinking_policy(text)
    payload["chat_template_kwargs"] = {"enable_thinking": thinking}
    print(f"[llm] thinking: {'on' if thinking else 'off'} ({why}), max_tokens={max_tokens}")
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    return f"{base}/chat/completions", headers, payload


def ask_llm(text: str, history: list | None = None) -> str:
    """Send the transcript (plus recent history) to the local model; return reply."""
    url, headers, payload = build_llm_request(text, history)
    if LLM_DRY_RUN:
        import json

        print("🧪 LLM_DRY_RUN — formatted request (NOT sent):")
        print(f"POST {url}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return "(dry run — request not sent)"
    import requests

    r = requests.post(url, json=payload, headers=headers, timeout=(10, LLM_TIMEOUT_S))
    r.raise_for_status()
    data = r.json()
    choice = data["choices"][0]
    msg = choice["message"]
    reply = (msg.get("content") or "").strip()
    if not reply:
        thinking = msg.get("reasoning_content") or ""
        print(f"[warn] LLM reply empty (finish_reason={choice.get('finish_reason')}, "
              f"thinking_chars={len(thinking)}) — consider raising LLM_MAX_TOKENS")
    return reply


# Spoken when a follow-up skill produced material but the summarisation
# call fails — honest over silence, and the user can just ask again.
SEARCH_SUMMARY_FALLBACK = (
    "Ho trovato dei risultati ma non riesco a sintetizzarli. Riprova?"
)


def _summarize_result(question: str, material: str,
                      history: list | None = None,
                      kind: str = "web", focus: str = "") -> str:
    """One-shot follow-up call: turn skill *material* (web search results,
    camera descriptions) into a short spoken answer.  Returns "" on any
    failure for web material so the caller can fall back to an honest
    message; camera material is already spoken-ready Italian prose and is
    returned as-is instead.  Never parses skills from the summary (no
    recursion — the summary is final spoken text)."""
    if kind == "vision":
        prompt = (
            "The user asked: " + question + "\n\n"
            "You asked the camera to focus on: " + focus + "\n"
            "The camera reports:\n" + material + "\n\n"
            "Answer the user in Italian, conversationally, based on this "
            "description: 1-3 sentences, directly answering the question "
            "when the description covers it; skip details unrelated to the "
            "question. If the description does not answer the question, "
            "say so honestly."
        )
    else:
        prompt = (
            "The user asked: " + question + "\n\n"
            "You searched the web and got these results:\n" + material + "\n\n"
            "Summarise the results for the user in Italian, conversationally: "
            "2-4 sentences, more only if the user asked for details. Name the "
            "source when it adds credibility. Do NOT read out URLs. If the "
            "results do not answer the question, say so honestly."
        )
    try:
        summary = ask_llm(prompt, history)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] follow-up summarisation failed: {exc}")
        summary = ""
    summary = " ".join((summary or "").split())
    if not summary:
        return material if kind == "vision" else ""
    call = skills.parse_skill_call(summary)
    if call:  # summary smuggled in another invocation — keep only its rest
        # A mid-line "SKILL:" falls back to the bare-object parser form, so
        # the marker itself can survive in the rest — drop a trailing one.
        rest = " ".join((call[2] or "").split())
        summary = re.sub(r"\b(?:SKILL|TOOL)\s*:\s*$", "", rest).strip()
    return summary


def _dispatch_skill_call(reply: str, user_text: str,
                         history_messages: list | None) -> str:
    """Run the single SKILL invocation in ``reply`` (if any) and return the
    text to speak.  For ``followup`` skills (e.g. web search) the spoken
    text is a one-shot LLM summary of the result material, not the raw
    material itself — the summary is what the worker stores in history."""
    call = skills.parse_skill_call(reply) if reply else None
    if not call:
        if reply:
            print(f"🤖 {reply}")
        return reply
    name, args, _rest = call
    print(f"🤖 {reply}")  # raw model output — the SKILL line stays visible
    result = skills.execute(name, args)
    print(f"🛠️ skill {name} -> {'ok' if result.ok else 'FAILED'}: {result.text}")
    if not (result.ok and result.followup and result.text.strip()):
        return result.text
    summary = _summarize_result(user_text, result.text, history_messages,
                                kind=result.data.get("kind", "web"),
                                focus=result.data.get("focus", ""))
    if summary:
        print(f"📝 summary: {summary}")
        return summary
    print("[warn] summarisation unavailable — speaking fallback")
    return SEARCH_SUMMARY_FALLBACK


def _strip_markdown(text: str) -> str:
    """Remove markdown markup so TTS doesn't read out symbols like asterisks.

    Applied to the spoken text only; the printed reply keeps its formatting.
    """
    text = re.sub(r"```[^\n]*\n?", "", text)              # code-fence markers
    text = re.sub(r"`([^`\n]*)`", r"\1", text)            # inline code
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", text, flags=re.DOTALL)  # bold+italic
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)      # bold
    text = re.sub(r"__(.+?)__", r"\1", text, flags=re.DOTALL)          # bold (underscore)
    text = re.sub(r"\*(.+?)\*", r"\1", text, flags=re.DOTALL)          # italic
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text, flags=re.DOTALL)  # italic (_)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)         # headings
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)              # blockquotes
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)       # bullet markers
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.MULTILINE)     # numbered markers
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)   # [text](url) -> text
    text = re.sub(r"^\s*([-*_]\s*){3,}$", "", text, flags=re.MULTILINE)  # horizontal rules
    text = text.replace("*", "").replace("`", "")          # stray markers
    text = re.sub(r"[ \t]+\n", "\n", text)                 # trailing spaces
    text = re.sub(r"\n{2,}", "\n", text)                   # collapse blank runs
    return text.strip()


class ConvHistory:
    """Short-term conversation memory, trimmed per the live llm_history_turns.

    Messages are trimmed on every access instead of using a deque's fixed
    maxlen, so changing llm_history_turns in assistant_config.json takes
    effect on the next utterance without a restart.
    """

    def __init__(self) -> None:
        self._items: deque = deque()

    def maybe_expire(self, ttl_s: float, last_activity: float) -> bool:
        """Clear stale exchanges after a long idle gap; True if cleared."""
        if self._items and time.monotonic() - last_activity > ttl_s:
            self._items.clear()
            return True
        return False

    def add(self, user_text: str, assistant_text: str) -> None:
        self._items.append({"role": "user", "content": user_text})
        self._items.append({"role": "assistant", "content": assistant_text})

    def trim(self, turns: int) -> None:
        max_msgs = max(0, turns) * 2
        while len(self._items) > max_msgs:
            self._items.popleft()

    def messages(self, turns: int) -> list | None:
        """Recent exchanges to send (oldest first); None when stateless."""
        self.trim(turns)
        return list(self._items) if turns > 0 and self._items else None

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


def _announce(tts, speaking: threading.Event, text: str) -> None:
    """Speak an unsolicited message through the normal TTS path (timer expiry
    when no ringtone file is configured)."""
    print(f"⏰ {text}")
    if tts is None:
        return
    speaking.set()  # suppress wake-word re-trigger from our own voice
    try:
        tts.speak(text, detected="it", target=TTS_TARGET)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] TTS failed: {exc}")
    finally:
        speaking.clear()


# Timer-expiry ringtone: python/ringtones/ (or the TIMER_SOUND override),
# routed like the voice — TTS_TARGET decides pc / camera / both.  Everything
# runs in background threads so long files never block the worker's polling.
# PC player order mirrors tts.play_pc: PipeWire/Pulse desktop players first
# (they honour the default sink, e.g. BT headphones), ffplay last; they decode
# MP3 natively.  The camera route streams the file straight through pytapo's
# Talk (PiperTTS.play_camera_file) — no PCM round-trip either.
# A ringing session is stoppable: a steady thumbs-up to the camera (see
# _is_thumbs_up) cancels it on every active target, and TIMER_RING_MAX_S caps
# the duration so a forgotten ring never plays forever (0 = no cap).
_RING_EXT = (".mp3", ".wav", ".ogg", ".flac")
# Hard cap on ringtone duration; the ring stops itself after this many
# seconds even if nobody stops it.  0 disables the cap.
TIMER_RING_MAX_S = float(os.environ.get("TIMER_RING_MAX_S", "600"))
# Spoken acknowledgement after a gesture stop (through the normal TTS path;
# just printed when TTS is disabled).
RING_STOP_CONFIRM = "Va bene, ho fermato il suono."


class _RingSession:
    """One ringtone playback on one speaker target.  Can be stopped early —
    by the stop gesture or the duration cap — from any thread: ``stop()``
    fires the abort callable once playback has attached it (or immediately
    if playback hasn't started yet)."""

    def __init__(self) -> None:
        self.stopped = threading.Event()
        self.cap_timer: threading.Timer | None = None
        self._lock = threading.Lock()
        self._cancel: Callable[[], None] | None = None

    def attach_cancel(self, cancel: Callable[[], None]) -> None:
        """Register the abort callable; stops at once if already stopped
        (the ring was cancelled while playback was still starting)."""
        with self._lock:
            self._cancel = cancel
            already = self.stopped.is_set()
        if already:
            self._fire(cancel)

    def detach_cancel(self) -> None:
        with self._lock:
            self._cancel = None

    def stop(self) -> None:
        self.stopped.set()
        with self._lock:
            cancel = self._cancel
        if cancel is not None:
            self._fire(cancel)

    @staticmethod
    def _fire(cancel: Callable[[], None]) -> None:
        try:
            cancel()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] ringtone stop failed: {exc}")


_ring_lock = threading.Lock()
_ring_sessions: list[_RingSession] = []


def _new_ring_session() -> _RingSession:
    """Create + register a session and start its duration cap timer."""
    session = _RingSession()
    if TIMER_RING_MAX_S > 0:
        session.cap_timer = threading.Timer(TIMER_RING_MAX_S, session.stop)
        session.cap_timer.daemon = True
        session.cap_timer.start()
    with _ring_lock:
        _ring_sessions.append(session)
    return session


def _end_ring_session(session: _RingSession) -> None:
    """Unregister a finished session and cancel its cap timer."""
    if session.cap_timer is not None:
        session.cap_timer.cancel()
    with _ring_lock:
        try:
            _ring_sessions.remove(session)
        except ValueError:
            pass


def _ring_active() -> bool:
    with _ring_lock:
        return bool(_ring_sessions)


def _ring_stop_all() -> int:
    """Stop every active ringtone (gesture stop); returns how many were
    ringing."""
    with _ring_lock:
        sessions = list(_ring_sessions)
    for session in sessions:
        session.stop()
    return len(sessions)


def _resolve_ringtone() -> str | None:
    """Ringtone file for timer expiry: TIMER_SOUND (explicit path) wins,
    else the first audio file (sorted) in python/ringtones/.  None when
    neither exists — expiry then falls back to the spoken announcement."""
    explicit = os.environ.get("TIMER_SOUND", "").strip()
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    ring_dir = os.path.join(_HERE, "ringtones")
    try:
        candidates = sorted(
            os.path.join(ring_dir, f)
            for f in os.listdir(ring_dir)
            if f.lower().endswith(_RING_EXT)
        )
    except OSError:
        return None
    return candidates[0] if candidates else None


def _play_ringtone(path: str) -> bool:
    """Start playing *path* on the PC (non-blocking).  Returns False when no
    player is available, so the caller can fall back to speech.  The player
    runs as a subprocess we keep a handle to, so a gesture stop (or the
    duration cap) can terminate it; a stop is never mistaken for a player
    failure that would fall through to the next player."""
    cmds: list[list[str]] = []
    for name in ("pw-play", "paplay", "ffplay"):
        exe = shutil.which(name)
        if not exe:
            continue
        if name == "ffplay":
            cmds.append([exe, "-nodisp", "-autoexit", "-loglevel", "error", path])
        else:
            cmds.append([exe, path])
    if not cmds:
        return False
    session = _new_ring_session()

    def _run() -> None:
        try:
            for cmd in cmds:
                if session.stopped.is_set():
                    break
                try:
                    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] ringtone player failed: {exc}")
                    continue
                session.attach_cancel(proc.terminate)
                try:
                    rc = proc.wait()
                finally:
                    session.detach_cancel()
                if session.stopped.is_set():
                    break  # stopped by gesture/cap — not a player failure
                if rc == 0:
                    break
                print(f"[warn] {cmd[0]} exited {rc}; trying next player")
        finally:
            _end_ring_session(session)

    threading.Thread(target=_run, daemon=True, name="ringtone").start()
    return True


def _play_ringtone_camera(tts, path: str) -> bool:
    """Stream the ringtone file to the camera speaker in a background thread
    (the Talk stream blocks until the file finishes — a long ringtone must
    never stall the worker's polling loop).  Returns True when the thread was
    started; playback failures are warned from inside the thread.  A stop
    cancels the stream task, which pytapo's Talk turns into an FFmpeg
    terminate + speaker release."""
    if tts is None:
        return False
    session = _new_ring_session()

    def _run() -> None:
        try:
            ok = False
            try:
                ok = tts.play_camera_file(path, register_cancel=session.attach_cancel)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] camera ringtone failed: {exc}")
            if not ok and not session.stopped.is_set():
                print("[warn] camera ringtone did not play")
        finally:
            _end_ring_session(session)

    threading.Thread(target=_run, daemon=True, name="ringtone-camera").start()
    return True


def _ring_on_targets(tts, path: str) -> bool:
    """Play the expiry ringtone on the speakers enabled by TTS_TARGET — the
    same routing the voice uses.  'both' rings PC and camera simultaneously
    (an alert, not a message: no reason to ring twice in sequence).  Returns
    True when at least one target was started."""
    played = False
    if TTS_TARGET in ("pc", "both") and _play_ringtone(path):
        played = True
    if TTS_TARGET in ("camera", "both") and _play_ringtone_camera(tts, path):
        played = True
    return played


def _assistant_worker(clip_q, stt: WhisperSTT, tts, speaking: threading.Event,
                      vision=None) -> None:
    """Background thread: announce due timers, transcribe clips, query the LLM,
    dispatch any skill call in the reply, print + speak the result."""
    history = ConvHistory()
    last_activity = time.monotonic()
    while True:
        # Timer expiry: polled every ~250 ms even while idle, so the ringtone
        # never waits on a wake word.  The ring follows TTS_TARGET (pc /
        # camera / both); the spoken announcement is the fallback when no
        # ringtone file is configured.
        if timers is not None:
            for fired in timers.poll_due():
                label = fired.get("label", "")
                if fired.get("kind") == "allarme":
                    what = f"Sveglia '{label}'" if label else "Sveglia"
                    extra = " — ogni giorno" if fired.get("repeat") else ""
                else:
                    what = (f"Timer '{label}'" if label else "Timer") + " scaduto"
                    extra = f" ({timers.fmt_duration(fired['seconds'])})"
                ring = _resolve_ringtone()
                if ring and _ring_on_targets(tts, ring):
                    print(f"⏰ {what}{extra} — "
                          f"🔔 {os.path.basename(ring)} [{TTS_TARGET}]")
                else:
                    _announce(tts, speaking, fired["announce_text"])
        try:
            clip = clip_q.get(timeout=0.25)
        except queue.Empty:
            continue
        t0 = time.monotonic()
        cfg = _runtime_config()
        turns = _cfg_int(cfg, "llm_history_turns", LLM_HISTORY_TURNS)
        ttl = _cfg_float(cfg, "llm_history_ttl_s", LLM_HISTORY_TTL_S)
        # Reset conversational memory after a long idle gap so stale exchanges
        # don't leak into a new conversation.
        if history.maybe_expire(ttl, last_activity):
            print("[info] conversation memory cleared (idle)")
        if turns <= 0:
            history.clear()
        t_stt = time.monotonic()
        try:
            raw, language = stt.transcribe(clip)
            text = " ".join(raw.split())
        except Exception as exc:  # noqa: BLE001
            print(f"[error] transcription failed: {exc}")
            continue
        stt_s = time.monotonic() - t_stt
        dur = clip.size / SAMPLE_RATE
        print(f"📝 Transcript ({dur:.1f}s audio, stt {stt_s:.1f}s, "
              f"lang={language or '?'}): {text!r}")
        if not text:
            print("[warn] empty transcript — nothing to send")
            continue
        # Privacy gate: camera summaries reach the LLM only here — after the
        # wake word fired and the clip was transcribed — and only while fresh.
        llm_text = text
        if vision is not None:
            ctx = vision.context_line()
            if ctx:
                llm_text = ctx + "\n\n" + text
                print(f"[info] vision context: {ctx}")
        try:
            reply = ask_llm(llm_text, history.messages(turns))
        except Exception as exc:  # noqa: BLE001
            print(f"[error] LLM request failed: {exc}")
            continue
        # Skill dispatch: if the reply contains a SKILL invocation, run it and
        # speak the skill's result instead of the raw reply text (follow-up
        # skills like web search get a one-shot LLM summary of the material).
        said = _dispatch_skill_call(reply, text, history.messages(turns))
        print(f"   (turnaround {time.monotonic() - t0:.1f}s)")
        if not LLM_DRY_RUN and turns > 0 and said:
            history.add(text, said)
        last_activity = time.monotonic()
        # Markdown is fine in the terminal but Piper would read out the
        # symbols, so the spoken text gets a plain-text pass (toggleable).
        spoken = _strip_markdown(said) if _cfg_bool(cfg, "tts_strip_markdown", True) else said
        if tts is None or not said or not spoken.strip():
            continue
        speaking.set()  # suppress wake-word re-trigger from our own voice
        try:
            tts.speak(spoken, detected=language, target=TTS_TARGET)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] TTS failed: {exc}")
        finally:
            speaking.clear()


# --------------------------------------------------------------------------
# Activation hooks — extend these to trigger your functions
# --------------------------------------------------------------------------

def on_wakeword(name: str, score: float) -> None:
    """Called when a wake word is detected."""
    print(f"🚀 Wake word detected: {name} (score {score:.2f})")


def on_hands(count: int) -> None:
    """Called when hands are detected (rate-limited)."""
    print(f"✋ Hands detected: {count}")


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

_URL_RE = re.compile(r"://[^/@\s]+:[^/@\s]+@")


def _redact_url(url: str) -> str:
    """Hide user:pass credentials in a URL so they never reach logs."""
    return _URL_RE.sub("://***:***@", url)


def run(url: str) -> int:
    stream = FastRTSP(url)
    try:
        stream.start()
    except RuntimeError as exc:
        print(f"[error] {_redact_url(str(exc))}", file=sys.stderr)
        return 1

    print(f"Connected: {_redact_url(url)}")

    try:
        wakeword = load_wakeword()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] wake-word detection disabled: {exc}")
        wakeword = None

    hands = load_hands()
    if wakeword is None and hands is None:
        print("[error] no detectors could be initialised")
        stream.close()
        return 1

    model_names = list(wakeword.models.keys()) if wakeword else []
    print(
        "Listening: "
        f"wakeword={model_names or 'OFF'}, "
        f"thr={WAKEWORD_THRESHOLD}, patience={WAKEWORD_PATIENCE}, "
        f"hands={'ON' if hands else 'OFF'}"
    )

    audio_acc = np.empty(0, dtype=np.int16)
    last_wake = 0.0
    wake_run: dict[str, int] = {}  # per-model consecutive above-threshold slots
    last_hands = 0.0
    thumbs_since: float | None = None  # gesture-stop hold tracking
    ts_ms = 0

    # ----- voice assistant: capture state + worker thread -----
    stt = (
        WhisperSTT(
            WHISPER_MODEL,
            WHISPER_DOWNLOAD_ROOT,
            language=WHISPER_LANGUAGE,
            beam=WHISPER_BEAM,
            initial_prompt=WHISPER_INITIAL_PROMPT if WHISPER_LANGUAGE == "it" else None,
        )
        if wakeword
        else None
    )
    clip_q = queue.Queue(maxsize=3)
    vad = None
    speaking = threading.Event()
    tts = None
    vision = None
    if stt is not None:
        threading.Thread(target=stt.load, daemon=True).start()  # warm in background
        if TTS_ENABLED:
            try:
                from tts import PiperTTS

                tts = PiperTTS()
                threading.Thread(target=tts.warm, daemon=True,
                                 name="tts-warm").start()
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] TTS disabled ({exc})")
                tts = None
        if monitor_from_env is not None:
            vision = monitor_from_env()
        if vision is not None:
            vision.start()
            if set_active_monitor is not None:
                # lets the vision_focus skill sample through this monitor
                set_active_monitor(vision)
            print(f"[info] vision monitor: {vision.url} model={vision.model} "
                  f"every {vision.interval_s:.1f}s "
                  f"(motion gate {'on' if vision.motion_gate else 'off'}, "
                  f"focus TTL {vision.focus_ttl_s:.0f}s)")
        threading.Thread(
            target=_assistant_worker, args=(clip_q, stt, tts, speaking, vision),
            daemon=True, name="assistant"
        ).start()
        try:
            vad = SileroVAD()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] VAD unavailable ({exc}) — capturing fixed {FIXED_CAPTURE_S:.0f}s clips")

    recent: deque = deque(maxlen=max(1, round(PREROLL_S * SAMPLE_RATE / 4096)))
    listening = False
    clip_chunks: list = []
    capture_start_t = 0.0
    last_speech_t = 0.0
    speech_started = False
    capture_max_p = 0.0

    def end_capture(reason: str, detail: str = "") -> None:
        """Finish the current capture and hand the clip to the worker thread."""
        nonlocal listening, clip_chunks, speech_started, last_wake
        chunks = clip_chunks  # keep the captured audio; clip_chunks is reset below
        dur = sum(len(c) for c in chunks) / SAMPLE_RATE
        listening = False
        clip_chunks = []
        last_wake = time.monotonic()  # don't instantly re-trigger
        if reason == "no speech":
            msg = "🎙️ No speech detected after wake word."
            if detail:
                msg += f" ({detail})"
            print(msg)
            return
        if not speech_started or dur < MIN_CLIP_S:
            print(f"🎙️ Clip too short ({dur:.1f}s) — discarding.")
            return
        print(f"🎙️ Captured {dur:.1f}s — transcribing ...")
        try:
            clip_q.put_nowait(np.concatenate(chunks))
        except queue.Full:
            print("[warn] assistant busy — dropped clip")

    try:
        while True:
            # ----- audio -----
            chunk = stream.get_audio(4096)
            if chunk.size:
                recent.append(chunk.copy())  # rolling pre-roll for captures
                if listening:
                    clip_chunks.append(chunk.copy())
                    now = time.monotonic()
                    dur = sum(len(c) for c in clip_chunks) / SAMPLE_RATE
                    if vad is None:
                        if dur >= FIXED_CAPTURE_S:
                            end_capture("max duration")
                    else:
                        probs = vad.chunk_probabilities(chunk)
                        if probs:
                            capture_max_p = max(capture_max_p, max(probs))
                        if any(p >= VAD_THRESHOLD for p in probs):
                            speech_started = True
                            last_speech_t = now
                        if speech_started and now - last_speech_t >= SILENCE_END_S:
                            end_capture("end of speech")
                        elif dur >= MAX_CLIP_S:
                            end_capture("max duration")
                        elif (
                            not speech_started
                            and now - capture_start_t >= NO_SPEECH_ABORT_S
                        ):
                            end_capture(
                                "no speech", f"max VAD prob {capture_max_p:.2f}"
                            )
                else:
                    audio_acc = (
                        np.concatenate([audio_acc, chunk])
                        if audio_acc.size else chunk.copy()
                    )
                    if wakeword is not None:
                        while audio_acc.size >= 1280:  # 80 ms @ 16 kHz
                            pcm = audio_acc[:1280]
                            audio_acc = audio_acc[1280:]
                            preds = wakeword.predict(pcm)
                            now = time.monotonic()
                            for name, score in preds.items():
                                if _wakeword_slot(name, score, now, wake_run,
                                                  last_wake, speaking):
                                    last_wake = now
                                    wake_run[name] = 0  # require a fresh streak for the next wake
                                    on_wakeword(name, float(score))
                                    if not listening:
                                        listening = True
                                        speech_started = False
                                        capture_max_p = 0.0
                                        capture_start_t = now
                                        clip_chunks = list(recent)  # include pre-roll
                                        if vad is not None:
                                            vad.reset()
                                        print(f"🎙️ Listening ... speak now (up to {MAX_CLIP_S:.0f}s)")

            # ----- video -----
            frame = stream.get_frame()
            if frame is not None and vision is not None:
                vision.on_frame(frame)
            if frame is not None and hands is not None:
                ts_ms = max(ts_ms + 1, int(time.monotonic() * 1000))
                mp_img = hands._mp.Image(
                    image_format=hands._mp.ImageFormat.SRGB, data=frame
                )
                result = hands.detect_for_video(mp_img, ts_ms)
                if result.hand_landmarks:
                    now = time.monotonic()
                    if now - last_hands > HANDS_COOLDOWN_S:
                        last_hands = now
                        on_hands(len(result.hand_landmarks))
                    # Ringtone stop gesture: a steady thumbs-up, counted only
                    # while a ring is playing — no accidental stops in normal
                    # use, and the hold time filters passing hand movements.
                    if _ring_active():
                        if any(_is_thumbs_up(h) for h in result.hand_landmarks):
                            if thumbs_since is None:
                                thumbs_since = now
                            elif now - thumbs_since >= HAND_STOP_HOLD_S:
                                thumbs_since = None
                                n = _ring_stop_all()
                                print(f"👍 Thumbs-up — ringtone stopped "
                                      f"({n} source{'s' if n != 1 else ''})")
                                if tts is not None:
                                    threading.Thread(
                                        target=_announce,
                                        args=(tts, speaking, RING_STOP_CONFIRM),
                                        daemon=True,
                                        name="ring-stop-confirm",
                                    ).start()
                        else:
                            thumbs_since = None
                else:
                    thumbs_since = None

            # ----- liveness / pacing -----
            if not stream.is_alive():
                print(f"[warn] stream died: {stream._error() or 'disconnected'}")
                break
            if not chunk.size and frame is None:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if vision is not None:
            if set_active_monitor is not None:
                set_active_monitor(None)
            vision.stop()
        stream.close()
        if hands is not None:
            hands.close()
    return 0


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RTSP_URL", "")
    if not url:
        print(f"usage: {sys.argv[0]} <rtsp-url>   (or set RTSP_URL)", file=sys.stderr)
        return 2
    return run(url)


if __name__ == "__main__":
    sys.exit(main())
