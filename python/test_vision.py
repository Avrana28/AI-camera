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
    check("default prompt asks for a multi-sentence Italian description",
          "frasi" in vision.SCENE_PROMPT and "persone" in vision.SCENE_PROMPT)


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
              and vision.VisionMonitor(url="u").motion_gate is True
              and vision.VisionMonitor(url="u").max_tokens == 200
              and vision.VisionMonitor(url="u").prompt == vision.SCENE_PROMPT)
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
    m._ask_vlm = lambda url, prompt=None: (urls.append(url), "stanza vuota")[1]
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
    m2._ask_vlm = lambda url, prompt=None: (n.__setitem__(0, n[0] + 1), "x")[1]
    m2._process(frame_a)
    m2._process(frame_a)
    check("motion gate off -> always calls", n[0] == 2)


def test_error_backoff() -> None:
    old_wait = vision._FRAME_WAIT_S
    vision._FRAME_WAIT_S = 0.3
    try:
        m = vision.VisionMonitor(backoff_s=5.0)

        def boom(url, prompt=None):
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

    def fake_vlm(url, prompt=None):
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


# --------------------------------------------------------------------------
# Focus steering (vision_focus skill + monitor focus state)
# --------------------------------------------------------------------------

def test_focus_helpers() -> None:
    p = vision.focus_prompt("BASE", "il cane")
    check("focus prompt extends base", p.startswith("BASE"))
    check("focus prompt carries the hint", "il cane" in p and "Focus" in p)
    check("sanitize: quotes + whitespace",
          vision.sanitize_focus('  il "cane" «del»  divano\n ') ==
          "il cane del divano")
    check("sanitize: cap length",
          len(vision.sanitize_focus("x" * 500)) == vision._FOCUS_MAX_CHARS)
    check("sanitize: blank stays empty", vision.sanitize_focus("  \n ") == "")


def test_focus_state() -> None:
    m = vision.VisionMonitor()
    check("no focus initially", m.focus_line() is None)
    check("no summary focus initially", m.summary_focus() is None)
    m.set_focus("la porta")
    check("focus active", m.focus_line() == "la porta")
    check("focus forces a re-sample", m._force_sample is True)
    m.set_focus("   ")  # empty hint ignored
    check("empty hint ignored", m.focus_line() == "la porta")
    m.clear_focus()
    check("clear removes focus + forces re-sample",
          m.focus_line() is None and m._force_sample is True)
    m._force_sample = False
    m.clear_focus()
    check("clear without focus is quiet", m._force_sample is False)
    # TTL expiry is lazy: the hint disappears on the next access.
    m2 = vision.VisionMonitor()
    m2.set_focus("il cane", ttl_s=0.1)
    check("short focus active", m2.focus_line() == "il cane")
    time.sleep(0.15)
    check("focus expires lazily", m2.focus_line() is None)
    check("expiry forces a generic re-sample", m2._force_sample is True)


def test_focus_process() -> None:
    """The focused hint reaches the VLM prompt and is recorded with the
    summary; a forced sample bypasses the motion gate on a static scene."""
    m = vision.VisionMonitor(motion_threshold=6.0)
    prompts: list[str] = []

    def fake(url, prompt=None):
        prompts.append(prompt or "")
        return "descrizione focalizzata"

    m._ask_vlm = fake
    frame = _rgb_frame(color=(100, 100, 100))
    m._process(frame)
    check("generic prompt first", len(prompts) == 1 and "Focus" not in prompts[0])
    check("no summary focus for a generic sample", m.summary_focus() is None)

    m._process(frame)  # identical frame -> gate holds, no call
    check("motion gate still holds", len(prompts) == 1)

    m.set_focus("il cane")
    m._process(frame)  # identical frame, but focus forces a call
    check("focus forces a VLM call on a static scene", len(prompts) == 2)
    check("focused prompt carries the hint", "il cane" in prompts[1])
    check("summary focus recorded", m.summary_focus() == "il cane")

    m._process(frame)  # still focused, static scene -> gate holds again
    check("gate resumes after the forced call", len(prompts) == 2)


def test_focus_skill() -> None:
    import skills

    check("vision_focus skill registered on import",
          skills.get("vision_focus") is not None)

    class FakeMon:
        """Stands in for VisionMonitor: set_focus schedules a summary."""
        timeout_s = 2.0
        interval_s = 0.05
        focus_ttl_s = 90.0

        def __init__(self, focused=True):
            self._summary = ""
            self._ts = 0.0
            self._focus = None
            self.focused = focused
            self.calls = []

        def latest(self):
            return self._summary, self._ts

        def summary_focus(self):
            return self._focus

        def set_focus(self, hint, ttl_s=None):
            self.calls.append((hint, ttl_s))
            self._focus = hint if self.focused else None
            if self.focused:
                self._summary = f"Descrizione focalizzata su {hint}."
                self._ts = time.monotonic()

    # no active monitor -> honest failure
    vision.set_active_monitor(None)
    r = skills.execute("vision_focus", {"target": "il cane"})
    check("skill fails without a monitor",
          not r.ok and "telecamera" in r.text, r.text)

    # happy path: the focused summary comes back as follow-up material
    mon = FakeMon()
    vision.set_active_monitor(mon)
    r = skills.execute("vision_focus", {"target": "il cane"})
    check("happy: ok + followup", r.ok and r.followup)
    check("happy: summary is the material", "il cane" in r.text, r.text)
    check("happy: data carries kind/focus",
          r.data.get("kind") == "vision" and r.data.get("focus") == "il cane")
    check("happy: focus set with default ttl",
          mon.calls and mon.calls[0] == ("il cane", 90.0), repr(mon.calls))

    # ttl clamping
    mon2 = FakeMon()
    vision.set_active_monitor(mon2)
    skills.execute("vision_focus", {"target": "x", "seconds": 9999})
    check("ttl clamped to 600", mon2.calls[0][1] == 600.0, repr(mon2.calls))
    skills.execute("vision_focus", {"target": "y", "seconds": 1})
    check("ttl floored at 5", mon2.calls[1][1] == 5.0, repr(mon2.calls))

    # empty target -> honest failure, nothing set
    mon3 = FakeMon()
    vision.set_active_monitor(mon3)
    r = skills.execute("vision_focus", {"target": "   "})
    check("empty target fails", not r.ok and not mon3.calls)

    # timeout: the monitor never produces a focused summary
    old_slack = vision._FOCUS_WAIT_SLACK_S
    vision._FOCUS_WAIT_SLACK_S = 0.3
    try:
        mon4 = FakeMon(focused=False)
        mon4.timeout_s = 0.2  # keep the fake deadline short
        vision.set_active_monitor(mon4)
        r = skills.execute("vision_focus", {"target": "il gatto"})
        check("timeout: honest failure",
              not r.ok and "telecamera" in r.text, r.text)
        check("timeout: focus was still set", len(mon4.calls) == 1)
    finally:
        vision._FOCUS_WAIT_SLACK_S = old_slack

    vision.set_active_monitor(None)


def main() -> int:
    for fn in (test_helpers, test_payload, test_context_line, test_config,
               test_factory, test_on_frame_copy, test_motion_gate,
               test_error_backoff, test_loop_integration, test_focus_helpers,
               test_focus_state, test_focus_process, test_focus_skill):
        fn()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("all vision checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())