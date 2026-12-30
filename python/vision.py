#!/usr/bin/env python3
"""Vision monitor — camera frames to scene summaries, used after the wake word.

The main loop already decodes RGB frames from the RTSP stream (hand
detection); ``VisionMonitor`` taps the same frames *without* a second RTSP
connection.  A background thread samples them every ``VISION_INTERVAL_S``
(default 2 s), asks a vision-language model on the LAN for a detailed
Italian description of the scene (3-4 sentences: people, objects, anything
noteworthy), and keeps the latest summary with its timestamp.

Privacy gate: summaries are sampled in the background, but they are only
ever injected into the assistant's LLM context *after* the wake word fires
(see ``_assistant_worker`` in main.py) — and only while the summary is
fresh (``VISION_MAX_AGE_S``, default 30 s).  The room is never sent to the
text LLM on its own.

Cost control:
- Motion gate (``VISION_MOTION_GATE``): a cheap 32x24 grayscale thumbnail
  diff decides whether the scene actually changed; a static room skips the
  VLM call entirely (the previous summary simply ages out).
- Ticks are skipped while a previous VLM call is still running.
- On VLM failure: one warning, then a ``VISION_BACKOFF_S`` pause — the
  monitor never crashes or blocks the main loop.

Focus steering: the assistant LLM can call the ``vision_focus`` skill to
say *what* to look for ("il cane", "la porta d'ingresso").  The monitor
forces one re-sample even when the scene is static, appends the hint to
the VLM prompt, and keeps it active for ``VISION_FOCUS_TTL_S`` so later
background summaries stay on-topic.  The skill waits for that focused
summary and returns it to the model as follow-up material.

Frames travel over the LAN to the VLM server (your own gpu-server) for
summarisation; nothing else leaves the machine.

Config (env vars, all optional):
- ``VISION_ENABLED``       — "0" disables the monitor (default "1").
- ``VISION_URL``           — OpenAI-compatible base URL of the VLM server
                             (default ``http://192.168.1.50:8080/v1``).
- ``VISION_MODEL``         — model id as listed by the VLM server
                             (default ``qwen2.5-vl-7b``).
- ``VISION_INTERVAL_S``    — sampling cadence (default 2.0).
- ``VISION_MAX_AGE_S``     — a summary older than this is not injected
                             (default 30.0).
- ``VISION_MOTION_GATE``   — "0" disables the change detector (default "1").
- ``VISION_MOTION_THRESHOLD`` — mean abs grayscale diff (0-255) on the
                             32x24 thumbnail that counts as "changed"
                             (default 6.0; higher = fewer VLM calls).
- ``VISION_MAX_WIDTH``     — frames are downscaled to this width before
                             encoding (default 640).
- ``VISION_MAX_TOKENS``    — cap on the VLM reply (default 200; the
                              detailed prompt needs room for 3-4 sentences).
- ``VISION_TIMEOUT_S``     — read timeout for the VLM call (default 25).
- ``VISION_BACKOFF_S``     — pause after a VLM failure (default 30).
- ``VISION_FOCUS_TTL_S``    — how long a ``vision_focus`` hint keeps
                              steering summaries (default 90.0).

Spoken-facing texts are in Italian — this assistant is tuned for Italian.
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time

import numpy as np

# --------------------------------------------------------------------------
# Defaults (env vars are read per-instance so tests can override)
# --------------------------------------------------------------------------

DEFAULT_URL = "http://192.168.1.50:8080/v1"
DEFAULT_MODEL = "qwen2.5-vl-7b"

# A short but detailed Italian description (3-4 sentences): people (count,
# what they do, what they wear), main objects/furniture and where they are,
# and anything noteworthy (someone entering/leaving, moved or new objects,
# pets, open doors/windows). The reply is context material for the text LLM,
# not spoken text.
SCENE_PROMPT = (
    "Descrivi questa immagine in italiano con 3-4 frasi: quante persone "
    "ci sono, cosa stanno facendo e cosa indossano; gli oggetti e i mobili "
    "principali e dove si trovano nella stanza; e qualsiasi dettaglio degno "
    "di nota — qualcuno che entra o esce, oggetti mossi o nuovi, animali, "
    "porte o finestre aperte. Rispondi solo con la descrizione, senza "
    "preamboli né domande."
)

_THUMB_SIZE = (32, 24)  # motion-gate thumbnail (w, h)
_FRAME_WAIT_S = 1.5     # max wait for the main loop to hand over a frame
_FOCUS_WAIT_SLACK_S = 5.0  # slack on top of timeout+interval in the skill wait

# Focus steering — the assistant can tell the monitor what to look for, so
# summaries describe what matters in the conversation, not everything.
DEFAULT_FOCUS_TTL_S = 90.0
_FOCUS_MAX_CHARS = 200
_FOCUS_TEMPLATE = (
    "\n\nFocus della conversazione: «{hint}». Concentrati soprattutto su "
    "questo elemento e descrivilo in dettaglio (dov'è, com'è, cosa sta "
    "facendo); menziona il resto della scena solo se rilevante per il focus."
)


def sanitize_focus(hint: str) -> str:
    """Normalize a focus hint: collapse whitespace, drop quote characters
    (the hint is embedded inside «…» in the prompt), cap the length."""
    cleaned = " ".join((hint or "").split())
    for ch in ("«", "»", "\u201c", "\u201d", '"', "'"):
        cleaned = cleaned.replace(ch, "")
    return cleaned[:_FOCUS_MAX_CHARS].strip()


def focus_prompt(base_prompt: str, hint: str) -> str:
    """``base_prompt`` with the conversation-focus hint appended."""
    return base_prompt + _FOCUS_TEMPLATE.format(hint=hint)


def enabled_from_env() -> bool:
    return os.environ.get("VISION_ENABLED", "1").strip().lower() in (
        "1", "true", "yes", "on",
    )


# --------------------------------------------------------------------------
# Pure helpers (testable without a network or a camera)
# --------------------------------------------------------------------------

def _thumbnail(frame: np.ndarray):
    """32x24 grayscale thumbnail of an RGB frame, or None if unusable."""
    import cv2

    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, _THUMB_SIZE, interpolation=cv2.INTER_AREA)


def scene_changed(prev_thumb, thumb) -> float:
    """Mean absolute grayscale difference between two thumbnails (0-255)."""
    if prev_thumb is None or thumb is None:
        return 255.0  # no baseline yet -> always "changed"
    diff = np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16))
    return float(diff.mean())


def encode_jpeg_data_url(frame: np.ndarray, max_width: int = 640,
                         quality: int = 85) -> str:
    """Downscale an RGB frame to ``max_width`` and JPEG-encode it as a
    ``data:image/jpeg;base64,...`` URL for an OpenAI vision request."""
    from PIL import Image

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8))  # RGB
    w, h = img.size
    if w > max_width:
        new_h = max(1, round(h * max_width / w))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        img = img.resize((max_width, new_h), resample)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_payload(data_url: str, model: str, prompt: str = SCENE_PROMPT,
                  max_tokens: int = 200, temperature: float = 0.1) -> dict:
    """OpenAI-compatible chat-completions payload carrying one image."""
    return {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }


def format_context_line(summary: str, age_s: float) -> str:
    """The bracketed line injected into the LLM request after a wake word."""
    return f"[Contesto telecamera — {age_s:.0f}s fa] {summary}"


# --------------------------------------------------------------------------
# The monitor
# --------------------------------------------------------------------------

class VisionMonitor:
    """Background scene sampler.  Feed it frames with :meth:`on_frame`
    (called from the main loop); read the latest description with
    :meth:`context_line` (called from the assistant worker, after wake)."""

    def __init__(self, url: str | None = None, model: str | None = None,
                 interval_s: float | None = None, max_age_s: float | None = None,
                 motion_gate: bool | None = None,
                 motion_threshold: float | None = None,
                 max_width: int | None = None, max_tokens: int | None = None,
                 timeout_s: float | None = None, backoff_s: float | None = None,
                 prompt: str | None = None, focus_ttl_s: float | None = None):
        env = os.environ.get
        self.url = (url or env("VISION_URL", DEFAULT_URL)).rstrip("/")
        self.model = model or env("VISION_MODEL", DEFAULT_MODEL)
        self.interval_s = float(interval_s if interval_s is not None
                                  else env("VISION_INTERVAL_S", "2.0"))
        self.max_age_s = float(max_age_s if max_age_s is not None
                               else env("VISION_MAX_AGE_S", "30.0"))
        self.motion_gate = bool(motion_gate if motion_gate is not None
                                else env("VISION_MOTION_GATE", "1").strip().lower()
                                in ("1", "true", "yes", "on"))
        self.motion_threshold = float(motion_threshold if motion_threshold is not None
                                      else env("VISION_MOTION_THRESHOLD", "6.0"))
        self.max_width = int(max_width if max_width is not None
                             else env("VISION_MAX_WIDTH", "640"))
        self.max_tokens = int(max_tokens if max_tokens is not None
                              else env("VISION_MAX_TOKENS", "200"))
        self.timeout_s = float(timeout_s if timeout_s is not None
                               else env("VISION_TIMEOUT_S", "25"))
        self.backoff_s = float(backoff_s if backoff_s is not None
                               else env("VISION_BACKOFF_S", "30"))
        self.prompt = prompt or SCENE_PROMPT
        self.focus_ttl_s = float(focus_ttl_s if focus_ttl_s is not None
                                 else env("VISION_FOCUS_TTL_S",
                                          str(DEFAULT_FOCUS_TTL_S)))

        self._lock = threading.Lock()
        self._summary = ""
        self._summary_ts = 0.0          # time.monotonic() of the last summary
        self._stop = threading.Event()
        self._want = threading.Event()  # main loop: copy the next frame
        self._got = threading.Event()   # main loop: frame copied to _slot
        self._slot: np.ndarray | None = None
        self._prev_thumb = None         # motion-gate reference (last called frame)
        self._thread: threading.Thread | None = None
        self._backoff_until = 0.0
        self._warned = False
        self._focus: tuple[str, float] | None = None  # (hint, expiry ts)
        self._summary_focus: str | None = None  # hint that produced _summary
        self._force_sample = False  # bypass the motion gate on the next tick
        # observability for tests / diagnostics
        self.vlm_calls = 0
        self.errors = 0

    # ----- lifecycle -----

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="vision-monitor")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._want.set()  # wake a tick that is waiting for a frame
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    # ----- main-loop side -----

    def on_frame(self, frame: np.ndarray | None) -> None:
        """Called from the main loop for every decoded frame.

        Cheap unless a sampling tick is due: the frame buffer is reused by
        the RTSP bridge, so the copy into ``_slot`` (only ~1 per interval)
        is what keeps the summary race-free."""
        if frame is None or not self._want.is_set():
            return
        self._slot = np.asarray(frame).copy()
        self._got.set()

    # ----- worker side -----

    def context_line(self) -> str:
        """The LLM context line, or "" when no fresh summary exists."""
        with self._lock:
            if not self._summary:
                return ""
            age = time.monotonic() - self._summary_ts
            if age > self.max_age_s:
                return ""
            return format_context_line(self._summary, age)

    def latest(self) -> tuple[str, float]:
        """(summary, monotonic ts) — 0.0 ts when nothing was summarised."""
        with self._lock:
            return self._summary, self._summary_ts

    # ----- focus steering (used by the vision_focus skill) -----

    def set_focus(self, hint: str, ttl_s: float | None = None) -> None:
        """Steer upcoming VLM sampling toward ``hint`` for ``ttl_s`` seconds
        (default ``focus_ttl_s``).  Forces one re-sample right away — even
        when the scene is static — so the user does not wait for a change
        that never comes.  Empty hints are ignored."""
        hint = sanitize_focus(hint)
        if not hint:
            return
        ttl = self.focus_ttl_s if ttl_s is None else float(ttl_s)
        with self._lock:
            self._focus = (hint, time.monotonic() + max(0.0, ttl))
            self._force_sample = True

    def clear_focus(self) -> None:
        """Drop the focus hint; the next sample re-baselines generically."""
        with self._lock:
            if self._focus is not None:
                self._focus = None
                self._force_sample = True

    def focus_line(self) -> str | None:
        """The active focus hint, or None (expires lazily)."""
        with self._lock:
            return self._active_focus()

    def summary_focus(self) -> str | None:
        """The hint that produced the latest summary (None = generic)."""
        with self._lock:
            return self._summary_focus

    def _active_focus(self) -> str | None:
        """Caller holds ``_lock``: expire lazily, return the hint."""
        if self._focus is None:
            return None
        hint, expiry = self._focus
        if time.monotonic() >= expiry:
            self._focus = None
            self._force_sample = True  # re-sample generically after expiry
            return None
        return hint

    # ----- internals -----

    def _loop(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < self._backoff_until:
                if self._stop.wait(min(self._backoff_until - now, 1.0)):
                    break
                continue
            wait = next_t - now
            if wait > 0 and self._stop.wait(wait):
                break
            next_t = time.monotonic() + self.interval_s
            self._tick()

    def _tick(self) -> None:
        # Ask the main loop for one frame (it copies only when _want is set).
        self._slot = None
        self._got.clear()
        self._want.set()
        got = self._got.wait(_FRAME_WAIT_S)
        self._want.clear()
        frame = self._slot
        self._slot = None
        if not got or frame is None:
            return  # no frame arrived (stream idle/dead) — try next tick
        try:
            self._process(frame)
        except Exception as exc:  # noqa: BLE001 — never kill the loop
            self.errors += 1
            if not self._warned:
                print(f"[warn] vision VLM call failed: {exc} — "
                      f"backing off {self.backoff_s:.0f}s")
                self._warned = True
            self._backoff_until = time.monotonic() + self.backoff_s

    def _process(self, frame: np.ndarray) -> None:
        thumb = _thumbnail(frame)
        if thumb is None:
            return
        with self._lock:
            force = self._force_sample
            self._force_sample = False
            hint = self._active_focus()
        prompt = focus_prompt(self.prompt, hint) if hint else self.prompt
        if self.motion_gate and not force:
            diff = scene_changed(self._prev_thumb, thumb)
            if diff < self.motion_threshold:
                return  # scene unchanged — keep the previous summary, skip VLM
        data_url = encode_jpeg_data_url(frame, max_width=self.max_width)
        summary = self._ask_vlm(data_url, prompt=prompt)
        # Only move the motion reference when the VLM actually ran, so slow
        # gradual changes accumulate instead of resetting every tick.
        self._prev_thumb = thumb
        summary = " ".join((summary or "").split())
        if summary:
            with self._lock:
                self._summary = summary
                self._summary_ts = time.monotonic()
                self._summary_focus = hint
            self._warned = False  # a success clears the warn-once latch

    def _ask_vlm(self, data_url: str, prompt: str | None = None) -> str:
        import requests

        payload = build_payload(data_url, self.model,
                                prompt=prompt or self.prompt,
                                max_tokens=self.max_tokens)
        self.vlm_calls += 1
        r = requests.post(f"{self.url}/chat/completions", json=payload,
                          timeout=(5, self.timeout_s))
        r.raise_for_status()
        data = r.json()
        return (data["choices"][0]["message"].get("content") or "").strip()


def monitor_from_env() -> VisionMonitor | None:
    """Factory used by main.py: None when vision is disabled."""
    if not enabled_from_env():
        return None
    return VisionMonitor()


# --------------------------------------------------------------------------
# Skills-harness adapter — lets the assistant steer what the camera looks at
# --------------------------------------------------------------------------

_ACTIVE: VisionMonitor | None = None
_active_lock = threading.Lock()


def set_active_monitor(mon: VisionMonitor | None) -> None:
    """main.py registers the running monitor (None on shutdown); the
    ``vision_focus`` skill samples through it."""
    global _ACTIVE
    with _active_lock:
        _ACTIVE = mon


def active_monitor() -> VisionMonitor | None:
    with _active_lock:
        return _ACTIVE


def _vision_focus_skill(args: dict):
    """Handler for ``vision_focus``: set the focus hint, wait for the next
    focused summary, hand it back as follow-up material for the LLM."""
    import skills

    mon = active_monitor()
    if mon is None:
        return skills.SkillResult(
            "La telecamera non è attiva, non posso guardarla adesso.", ok=False)
    target = sanitize_focus(str(args.get("target") or ""))
    if not target:
        return skills.SkillResult(
            "Dimmi su che cosa devo concentrare la telecamera.", ok=False)
    ttl = args.get("seconds")
    ttl_s = mon.focus_ttl_s if ttl is None else float(ttl)
    ttl_s = min(max(ttl_s, 5.0), 600.0)

    _, ts_before = mon.latest()  # (summary, ts) — we only care about ts
    mon.set_focus(target, ttl_s=ttl_s)
    # The monitor's own loop produces the focused sample (motion gate
    # bypassed); wait for a summary newer than before that carries this
    # exact hint — a generic call still in flight is ignored.
    deadline = time.monotonic() + mon.timeout_s + mon.interval_s \
        + _FOCUS_WAIT_SLACK_S
    while time.monotonic() < deadline:
        summary, ts = mon.latest()
        if ts > ts_before and summary and (mon.summary_focus() or "") == target:
            return skills.SkillResult(
                summary, ok=True, followup=True,
                data={"kind": "vision", "focus": target})
        time.sleep(0.2)
    # Honest failure; the focus stays active (until its TTL) so background
    # samples keep steering toward it and the next question may succeed.
    return skills.SkillResult(
        "Non sono riuscito a ottenere una descrizione dalla telecamera.",
        ok=False)


def _register_focus_skill() -> None:
    try:
        import skills
    except ImportError:
        return
    if skills.get("vision_focus") is not None:
        return  # already registered (e.g. module re-imported)
    skills.register(skills.Skill(
        name="vision_focus",
        description=(
            "Look closely at something in the room through the camera and "
            "report back. Use it when the bracketed camera context is too "
            "vague, stale, or off-topic for the user's question, or when "
            "the user asks to check something specific (a person, an "
            "object, a door, a pet). Give a short Italian noun phrase as "
            "target ('il cane sul divano', 'la porta d'ingresso'); the "
            "reply is a detailed description centred on it, and the focus "
            "also keeps later background summaries on-topic for a while."
        ),
        args={
            "target": {
                "type": "str", "required": True,
                "description": (
                    "What the camera should focus on: a short Italian noun "
                    "phrase, converted from the user's request."),
            },
            "seconds": {
                "type": "float", "required": False,
                "description": (
                    "How long the focus stays active in seconds "
                    "(default 90, clamped 5-600)."),
            },
        },
        handler=_vision_focus_skill,
    ))


_register_focus_skill()