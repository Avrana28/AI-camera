#!/usr/bin/env python3
"""RTSP smart-camera pipeline.

Connects to an RTSP stream through the C demuxer (librtsp_demuxer.so,
built by `make` in the repo root), feeds 16 kHz mono PCM to openWakeWord
for wake-word detection and RGB frames to MediaPipe's HandLandmarker
(Tasks API) for hand detection.

Voice assistant: when a wake word fires, the last ~1 s of audio plus
everything up to a pause is captured, transcribed with faster-whisper
(CPU), sent to a local OpenAI-compatible LLM endpoint, and the reply is
spoken aloud with Piper TTS (Italian voice by default). Set LLM_DRY_RUN=1
to only print the request and TTS_ENABLED=0 to disable speech output.

Usage:
    python main.py rtsp://user:pass@camera:554/stream1
    RTSP_URL=rtsp://... python main.py

Customise behaviour by editing the on_wakeword() / on_hands() hooks below,
or the constants in the "Voice assistant" config block (env vars:
WHISPER_MODEL, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_DRY_RUN,
TTS_ENABLED, TTS_TARGET, TTS_VOICE, CAMERA_IP, CAMERA_USER, CAMERA_PASS,
...).
"""

import ctypes
import os
import queue
import re
import sys
import threading
import time
from collections import deque

import numpy as np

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

WAKEWORD_THRESHOLD = 0.5
WAKEWORD_COOLDOWN_S = 4.0  # ignore repeat detections for this long


def _bundled_wakeword_models():
    """Paths to the .onnx wake-word models shipped inside openwakeword."""
    import openwakeword

    res = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    if not os.path.isdir(res):
        return []
    skip = {"melspectrogram", "embedding_model", "silero_vad"}
    models = sorted(
        os.path.join(res, f)
        for f in os.listdir(res)
        if f.endswith(".onnx") and f.rsplit(".", 1)[0] not in skip
    )
    # Prefer the model the original script used, fall back to the first.
    for m in models:
        if "hey_jarvis" in os.path.basename(m):
            return [m]
    return models[:1]


def load_wakeword():
    """Instantiate the openWakeWord Model (tolerant of 0.4.x / 0.6.x APIs)."""
    from openwakeword.model import Model

    paths = _bundled_wakeword_models()
    if not paths:
        raise RuntimeError("no bundled openWakeWord models found in the package")
    try:
        return Model(wakeword_model_paths=paths)  # 0.4.x / newer API
    except TypeError:
        names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        return Model(wakeword_models=names)  # older API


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

ASSISTANT_SYSTEM_PROMPT = (
    "You are a concise voice assistant embedded in a smart camera. "
    "The following user utterance was transcribed from live speech. "
    "Answer briefly and conversationally; your reply may be read aloud. "
    "You can chat, answer questions, and give information, but you cannot "
    "control smart-home devices, set real timers, or perform other actions. "
    "Never claim to have done something you cannot actually do; if the user "
    "asks for an action you cannot perform, say so briefly and politely."
)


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
    messages = [{"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}]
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


def _assistant_worker(clip_q, stt: WhisperSTT, tts, speaking: threading.Event) -> None:
    """Background thread: transcribe clips, query the LLM, print + speak replies."""
    history = ConvHistory()
    last_activity = time.monotonic()
    while True:
        clip = clip_q.get()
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
        try:
            reply = ask_llm(text, history.messages(turns))
            if reply:
                print(f"🤖 {reply}")
            print(f"   (turnaround {time.monotonic() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            print(f"[error] LLM request failed: {exc}")
            continue
        if not LLM_DRY_RUN and turns > 0 and reply:
            history.add(text, reply)
        last_activity = time.monotonic()
        # Markdown is fine in the terminal but Piper would read out the
        # symbols, so the spoken text gets a plain-text pass (toggleable).
        spoken = _strip_markdown(reply) if _cfg_bool(cfg, "tts_strip_markdown", True) else reply
        if tts is None or not reply or not spoken.strip():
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
        f"hands={'ON' if hands else 'OFF'}"
    )

    audio_acc = np.empty(0, dtype=np.int16)
    last_wake = 0.0
    last_hands = 0.0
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
        threading.Thread(
            target=_assistant_worker, args=(clip_q, stt, tts, speaking),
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
                                if (score > WAKEWORD_THRESHOLD
                                        and now - last_wake > WAKEWORD_COOLDOWN_S
                                        and not speaking.is_set()):  # don't re-trigger on our own TTS voice
                                    last_wake = now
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

            # ----- liveness / pacing -----
            if not stream.is_alive():
                print(f"[warn] stream died: {stream._error() or 'disconnected'}")
                break
            if not chunk.size and frame is None:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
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
