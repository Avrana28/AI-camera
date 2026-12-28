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

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")  # tiny/base/small/medium
WHISPER_DOWNLOAD_ROOT = os.path.join(_HERE, "models")

PREROLL_S = 2.0           # audio kept *before* the wake word fires
VAD_THRESHOLD = float(os.environ.get("VAD_THRESHOLD", "0.5"))  # silero speech probability
SILENCE_END_S = 5.0       # stop capturing after this much trailing silence
MAX_CLIP_S = 20.0         # hard cap on capture length
MIN_CLIP_S = 0.8          # discard captures shorter than this
NO_SPEECH_ABORT_S = 8.0   # abort capture if nothing is said after wake word
FIXED_CAPTURE_S = 6.0     # fallback capture length when VAD is unavailable

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "")        # empty -> auto-detect via GET /models
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")    # sent as bearer token if set
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "512"))
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "300"))  # model load can be slow
LLM_DRY_RUN = os.environ.get("LLM_DRY_RUN", "").lower() in ("1", "true", "yes")

TTS_ENABLED = os.environ.get("TTS_ENABLED", "1").lower() in ("1", "true", "yes")
TTS_TARGET = os.environ.get("TTS_TARGET", "pc").strip().lower()  # pc|camera|both

ASSISTANT_SYSTEM_PROMPT = (
    "You are a concise voice assistant embedded in a smart camera. "
    "The following user utterance was transcribed from live speech. "
    "Answer briefly and conversationally; your reply may be read aloud."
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

    def __init__(self, model_size: str, download_root: str) -> None:
        self._size = model_size
        self._root = download_root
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
            audio, beam_size=1, condition_on_previous_text=False
        )
        text = " ".join(seg.text for seg in segments)
        return text, getattr(info, "language", None)


# --- OpenAI-compatible local LLM client ------------------------------------

_detected_llm_model = ""


def _detect_llm_model(base: str) -> str:
    """Ask the server which model it serves (GET {base}/models)."""
    global _detected_llm_model
    import requests

    r = requests.get(f"{base}/models", timeout=15)
    r.raise_for_status()
    data = r.json().get("data") or []
    if not data:
        raise RuntimeError(f"no models reported by {base}/models")
    model = data[0].get("id") or data[0].get("name") or ""
    if not model:
        raise RuntimeError("model list contains no usable id")
    _detected_llm_model = model
    return model


def build_llm_request(text: str) -> tuple:
    """Return (url, headers, payload) for an OpenAI-compatible chat request."""
    base = LLM_BASE_URL.rstrip("/")
    model = LLM_MODEL or _detected_llm_model or _detect_llm_model(base)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": ASSISTANT_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "max_tokens": LLM_MAX_TOKENS,
    }
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    return f"{base}/chat/completions", headers, payload


def ask_llm(text: str) -> str:
    """Send the transcript to the local model; return its reply."""
    url, headers, payload = build_llm_request(text)
    if LLM_DRY_RUN:
        import json

        print("🧪 LLM_DRY_RUN — formatted request (NOT sent):")
        print(f"POST {url}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return "(dry run — request not sent)"
    import requests

    r = requests.post(url, json=payload, headers=headers, timeout=(10, LLM_TIMEOUT_S))
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _assistant_worker(clip_q, stt: WhisperSTT, tts, speaking: threading.Event) -> None:
    """Background thread: transcribe clips, query the LLM, print + speak replies."""
    while True:
        clip = clip_q.get()
        t0 = time.monotonic()
        try:
            raw, language = stt.transcribe(clip)
            text = " ".join(raw.split())
        except Exception as exc:  # noqa: BLE001
            print(f"[error] transcription failed: {exc}")
            continue
        dur = clip.size / SAMPLE_RATE
        print(f"📝 Transcript ({dur:.1f}s, lang={language or '?'}): {text!r}")
        if not text:
            print("[warn] empty transcript — nothing to send")
            continue
        try:
            reply = ask_llm(text)
            print(f"🤖 {reply}")
            print(f"   (turnaround {time.monotonic() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            print(f"[error] LLM request failed: {exc}")
            continue
        if tts is None or not reply:
            continue
        speaking.set()  # suppress wake-word re-trigger from our own voice
        try:
            tts.speak(reply, detected=language, target=TTS_TARGET)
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

def run(url: str) -> int:
    stream = FastRTSP(url)
    try:
        stream.start()
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(f"Connected: {url}")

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
    stt = WhisperSTT(WHISPER_MODEL, WHISPER_DOWNLOAD_ROOT) if wakeword else None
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
