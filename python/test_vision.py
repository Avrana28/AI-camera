#!/usr/bin/env python3
"""Offline tests for python/vision.py.

No camera, no network — pure logic with synthetic frames and a fake VLM.
Run:

    .venv/bin/python test_vision.py

Covers: JPEG data-URL encoding (downscale + aspect), the motion-gate
thumbnail/diff, the OpenAI vision payload shape, the context-line format,
env/constructor config, the on_frame copy semantics (the RTSP frame buffer
is reused, so the monitor must copy), motion-gated skipping, error backoff
with warn-once, the full sampling loop against a fake VLM, and the factory.
"""

import base64
import contextlib
import io
import os
import sys
import threading
import time

import numpy as np

import vision

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "ok  " if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _rgb_frame(w: int = 160, h: int = 120, color=(128, 128, 128)) -> np.ndarray:
    a = np.zeros((h, w, 3), dtype=np.uint8)
    a[:] = color
    return a


def _drive(m: vision.VisionMonitor, frame: np.ndarray, seconds: float) -> None:
    """Simulate the main loop: feed frames while the monitor ticks."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        m.on_frame(frame)
        time.sleep(0.005)


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------

def test_helpers() -> None:
    thumb = vision._thumbnail(_rgb_frame(320, 240))
    check("thumbnail shape", thumb is not None and thumb.shape == (24, 32),
          repr(getattr(thumb, "shape", None)))
    check("thumbnail of bad frame is None", vision._thumbnail(None) is None)

    check("no baseline counts as changed",
          vision.scene_changed(None, thumb) == 255.0)
    check("identical thumbnails -> diff 0",
          vision.scene_changed(thumb, thumb) == 0.0)
    far = vision.scene_changed(
        vision._thumbnail(_rgb_frame(color=(0, 0, 0))),
        vision._thumbnail(_rgb_frame(color=(255, 255, 255))),
    )
    check("black vs white is a big diff", far > 100.0, str(far))

    # JPEG data URL: downscale to max width, keep aspect, valid JPEG bytes.
    big = _rgb_frame(1280, 720)
    url = vision.encode_jpeg_data_url(big, max_width=640)
    check("data URL prefix", url.startswith("data:image/jpeg;base64,"))
    raw = base64.b64decode(url.split(",", 1)[1])
    check("JPEG magic bytes", raw[:2] == b"\xff\xd8")
    from PIL import Image
    img = Image.open(io.BytesIO(raw))
    check("downscaled to 640x360", img.size == (640, 360), str(img.size))

    small = _rgb_frame(320, 240)
    url2 = vision.encode_jpeg_data_url(small, max_width=640)
    img2 = Image.open(io.BytesIO(base64.b64decode(url2.split(",", 1)[1])))
    check("small frame not upscaled", img2.size == (320, 240), str(img2.size))


def test_payload() -> None:
    p = vision.build_payload("data:image/jpeg;base64,AAA", "test-model",
                             max_tokens=42)
    msgs = p.get("messages", [])
    ok = (p.get("model") == "test-model" and p.get("stream") is False
          and p.get("max_tokens") == 42 and len(msgs) == 1
          and msgs[0].get("role") == "user"
          and isinstance(msgs[0].get("content"), list)
          and len(msgs[0]["content"]) == 2
          and msgs[0]["content"][0].get("type") == "text"
          and msgs[0]["content"][1].get("type") == "image_url"
          and msgs[0]["content"][1]["image_url"]["url"].endswith("AAA"))
    check("OpenAI vision payload shape", ok)
    check("default prompt is Italian", "frase" in vision.SCENE_PROMPT)


def test_context_line() -> None:
    line = vision.format_context_line("La stanza è vuota.", 12.0)
    check("context line has marker + age + summary",
          "Contesto telecamera" in line and "12s fa" in line
          and "La stanza è vuota." in line, line)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

def test_config() -> None:
    keys = ["VISION_URL", "VISION_MODEL", "VISION_INTERVAL_S",
            "VISION_MAX_AGE_S", "VISION_MOTION_GATE", "VISION_MOTION_THRESHOLD",
            "VISION_MAX_WIDTH", "VISION_MAX_TOKENS", "VISION_TIMEOUT_S",
            "VISION_BACKOFF_S", "VISION_ENABLED"]
    old = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["VISION_URL"] = "http://example:1234/v1/"
        os.environ["VISION_MODEL"] = "test-model"
        os.environ["VISION_INTERVAL_S"] = "0.5"
        m = vision.VisionMonitor()
        check("env URL (trailing slash stripped)",
              m.url == "http://example:1234/v1", m.url)
        check("env model", m.model == "test-model")
        check("env interval", m.interval_s == 0.5)
        m2 = vision.VisionMonitor(url="http://x/v1")
        check("constructor overrides env, env fills the rest",
              m2.url == "http://x/v1" and m2.model == "test-model")
        check("defaults sane",
              vision.VisionMonitor(url="u").max_age_s == 30.0
              and vision.VisionMonitor(url="u").motion_gate is True)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_factory() -> None:
    old = os.environ.get("VISION_ENABLED")
    try:
        os.environ["VISION_ENABLED"] = "0"
        check("factory returns None when disabled",
              vision.monitor_from_env() is None)
        os.environ["VISION_ENABLED"] = "1"
        check("factory builds a monitor when enabled",
              isinstance(vision.monitor_from_env(), vision.VisionMonitor))
    finally:
        if old is None:
            os.environ.pop("VISION_ENABLED", None)
        else:
            os.environ["VISION_ENABLED"] = old


# --------------------------------------------------------------------------
# Monitor behaviour
# --------------------------------------------------------------------------

def test_on_frame_copy() -> None:
    m = vision.VisionMonitor()
    f = _rgb_frame()
    m.on_frame(f)  # no tick pending -> must not copy
    check("on_frame idle is a no-op", m._slot is None)
    m._want.set()
    m.on_frame(f)
    check("on_frame copies when wanted", m._slot is not None and m._slot is not f)
    f[0, 0, 0] = 255  # mutate the (reused) source buffer afterwards
    check("slot is an independent copy", int(m._slot[0, 0, 0]) == 128,
          str(int(m._slot[0, 0, 0])))
    m._want.clear()


def test_motion_gate() -> None:
    m = vision.VisionMonitor(motion_threshold=6.0)
    urls: list[str] = []
    m._ask_vlm = lambda url: (urls.append(url), "stanza vuota")[1]
    frame_a = _rgb_frame(color=(100, 100, 100))
    frame_b = _rgb_frame(color=(250, 250, 250))

    m._process(frame_a)
    check("first frame always calls the VLM", len(urls) == 1)
    check("summary stored", m.latest()[0] == "stanza vuota")
    check("VLM receives a JPEG data URL",
          urls and urls[0].startswith("data:image/jpeg;base64,"))

    m._process(frame_a)
    check("identical frame skips the VLM (motion gate)", len(urls) == 1)

    m._process(frame_b)
    check("changed frame calls the VLM again", len(urls) == 2)

    # Gate off -> every frame calls.
    m2 = vision.VisionMonitor(motion_gate=False)
    n = [0]
    m2._ask_vlm = lambda url: (n.__setitem__(0, n[0] + 1), "x")[1]
    m2._process(frame_a)
    m2._process(frame_a)
    check("motion gate off -> always calls", n[0] == 2)


def test_error_backoff() -> None:
    old_wait = vision._FRAME_WAIT_S
    vision._FRAME_WAIT_S = 0.3
    try:
        m = vision.VisionMonitor(backoff_s=5.0)

        def boom(url):
            raise RuntimeError("server down")

        m._ask_vlm = boom
        frame = _rgb_frame()

        def run_tick() -> None:
            t = threading.Thread(target=m._tick)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                t.start()
                end = time.monotonic() + 3.0
                while t.is_alive() and time.monotonic() < end:
                    m.on_frame(frame)
                    time.sleep(0.005)
                t.join(2.0)
            return buf.getvalue()

        out1 = run_tick()
        check("error counted", m.errors == 1, str(m.errors))
        check("backoff armed", m._backoff_until > time.monotonic())
        check("first failure warns", "[warn]" in out1, out1[:80])

        out2 = run_tick()
        check("second error counted", m.errors == 2, str(m.errors))
        check("warn-once: second failure is quiet",
              "[warn]" not in out2, out2[:80])
        m.stop()
    finally:
        vision._FRAME_WAIT_S = old_wait


def test_loop_integration() -> None:
    m = vision.VisionMonitor(interval_s=0.05, backoff_s=1.0)
    calls = 0

    def fake_vlm(url):
        nonlocal calls
        calls += 1
        return "La stanza è vuota."

    m._ask_vlm = fake_vlm
    m.start()
    try:
        frame = _rgb_frame(color=(90, 90, 90))
        _drive(m, frame, 0.8)
        time.sleep(0.2)  # let the last in-flight tick finish
        line = m.context_line()
        check("loop produces a fresh context line",
              "La stanza è vuota." in line, line)
        check("VLM called at least once", calls >= 1, str(calls))

        n1 = calls
        _drive(m, frame, 0.5)  # same frame -> motion gate must hold
        check("static scene -> no extra VLM calls", calls == n1,
              f"{calls} vs {n1}")

        frame2 = _rgb_frame(color=(240, 240, 240))
        _drive(m, frame2, 0.8)
        time.sleep(0.2)
        check("scene change -> new VLM call", calls > n1, f"{calls} vs {n1}")
        line2 = m.context_line()
        check("summary updated", "La stanza è vuota." in line2, line2)
    finally:
        m.stop(timeout=3.0)
    check("stop() joins the thread", m._thread is None)

    # Freshness: an old summary must not be injected.
    m2 = vision.VisionMonitor(max_age_s=0.05)
    m2._summary = "vecchia"
    m2._summary_ts = time.monotonic() - 0.2
    check("stale summary is not injected", m2.context_line() == "")


def main() -> int:
    for fn in (test_helpers, test_payload, test_context_line, test_config,
               test_factory, test_on_frame_copy, test_motion_gate,
               test_error_backoff, test_loop_integration):
        fn()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("all vision checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())