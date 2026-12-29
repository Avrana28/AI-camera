#!/usr/bin/env python3
"""Offline tests for wake-word model selection in python/main.py.

No camera, no network, no audio — pure path-resolution logic. Run:

    .venv/bin/python test_wakeword.py

Covers: WAKEWORD_MODEL substring matching against bundled models, direct
.onnx path support, custom python/models/ precedence over bundled models,
the fallback when the requested model is missing, empty-candidate handling,
and candidate enumeration (bundled models minus the melspectrogram /
embedding / silero helper models), and the WAKEWORD_PATIENCE firing logic
(consecutive-slot streaks, cooldown, speaking gate, per-model counters).
"""

import contextlib
import io
import os
import tempfile
import threading

import main

FAILURES: list[str] = []

_ORIG_CANDIDATES = main._wakeword_candidates

# Captured before any test mutates main.WAKEWORD_MODEL (the _set_model helper
# overwrites it without restoring), so the documented-default check stays valid.
_IMPORT_DEFAULT_MODEL = main.WAKEWORD_MODEL


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "ok  " if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _set_candidates(paths) -> None:
    """Monkeypatch main._wakeword_candidates to a fixed list."""
    main._wakeword_candidates = lambda: list(paths)


def _restore() -> None:
    main._wakeword_candidates = _ORIG_CANDIDATES


def _set_model(value) -> None:
    main.WAKEWORD_MODEL = value


# --------------------------------------------------------------------------
# Substring matching against (synthetic) bundled models
# --------------------------------------------------------------------------

def test_substring_match() -> None:
    bundled = [
        "/pkg/models/alexa_v0.1.onnx",
        "/pkg/models/hey_jarvis_v0.1.onnx",
        "/pkg/models/hey_marvin_v0.1.onnx",
        "/pkg/models/timer_v0.1.onnx",
    ]
    _set_candidates(bundled)

    _set_model("alexa")
    check("substring 'alexa' -> alexa model",
          main._resolve_wakeword_models() == ["/pkg/models/alexa_v0.1.onnx"],
          repr(main._resolve_wakeword_models()))

    _set_model("hey_jarvis")
    check("substring 'hey_jarvis' -> hey_jarvis model",
          main._resolve_wakeword_models() == ["/pkg/models/hey_jarvis_v0.1.onnx"],
          repr(main._resolve_wakeword_models()))

    _set_model("MARVIN")  # case-insensitive
    check("substring is case-insensitive",
          main._resolve_wakeword_models() == ["/pkg/models/hey_marvin_v0.1.onnx"],
          repr(main._resolve_wakeword_models()))

    _restore()


# --------------------------------------------------------------------------
# Direct .onnx path
# --------------------------------------------------------------------------

def test_direct_path() -> None:
    fd, path = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)
    try:
        _set_candidates(["/pkg/models/alexa_v0.1.onnx"])
        _set_model(path)
        check("direct .onnx path wins over candidates",
              main._resolve_wakeword_models() == [path],
              repr(main._resolve_wakeword_models()))
    finally:
        os.remove(path)
        _restore()


# --------------------------------------------------------------------------
# Custom python/models/ precedence over bundled
# --------------------------------------------------------------------------

def test_custom_precedence() -> None:
    # _wakeword_candidates() lists python/models/ (custom) before bundled, so a
    # custom model whose name also matches must win the substring search.
    candidates = [
        "/repo/python/models/jarvis_it.onnx",      # custom, listed first
        "/pkg/models/hey_jarvis_v0.1.onnx",        # bundled
        "/pkg/models/alexa_v0.1.onnx",             # bundled
    ]
    _set_candidates(candidates)
    _set_model("jarvis")
    check("custom model precedes bundled on substring match",
          main._resolve_wakeword_models() == ["/repo/python/models/jarvis_it.onnx"],
          repr(main._resolve_wakeword_models()))
    _restore()


# --------------------------------------------------------------------------
# Fallback when the requested model is missing
# --------------------------------------------------------------------------

def test_fallback_when_missing() -> None:
    bundled = [
        "/pkg/models/alexa_v0.1.onnx",
        "/pkg/models/hey_jarvis_v0.1.onnx",
    ]
    _set_candidates(bundled)
    _set_model("does_not_exist_xyz")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        got = main._resolve_wakeword_models()
    check("missing model falls back to default (alexa)",
          got == ["/pkg/models/alexa_v0.1.onnx"], repr(got))
    check("missing model emits a warning",
          "does_not_exist_xyz" in err.getvalue(), err.getvalue())
    _restore()


# --------------------------------------------------------------------------
# Empty candidates
# --------------------------------------------------------------------------

def test_empty_candidates() -> None:
    _set_candidates([])
    _set_model("alexa")
    check("no candidates -> empty list", main._resolve_wakeword_models() == [],
          repr(main._resolve_wakeword_models()))
    _restore()


# --------------------------------------------------------------------------
# Real bundled enumeration + real resolution (read-only integration)
# --------------------------------------------------------------------------

def test_real_bundled() -> None:
    _restore()
    candidates = main._wakeword_candidates()
    names = {os.path.basename(c) for c in candidates}
    check("bundled enumeration finds alexa", "alexa_v0.1.onnx" in names, repr(names))
    check("bundled enumeration finds hey_jarvis", "hey_jarvis_v0.1.onnx" in names,
          repr(names))
    check("helper models are excluded",
          not ({"melspectrogram.onnx", "embedding_model.onnx", "silero_vad.onnx"} & names),
          repr(names))

    # With the real candidates, an explicit 'alexa' must resolve to the real file.
    _set_model("alexa")
    got = main._resolve_wakeword_models()
    check("real 'alexa' resolves to an existing file",
          len(got) == 1 and got[0].endswith("alexa_v0.1.onnx") and os.path.isfile(got[0]),
          repr(got))

    # Default model (when the env var is unset) should be the custom 'jarvis'.
    if "WAKEWORD_MODEL" not in os.environ:
        # main.WAKEWORD_MODEL was captured at import; verify the documented default.
        check("documented default is 'jarvis' when env unset",
              _IMPORT_DEFAULT_MODEL == "jarvis", _IMPORT_DEFAULT_MODEL)


# --------------------------------------------------------------------------
# Patience firing logic (_wakeword_slot)
# --------------------------------------------------------------------------

def test_patience() -> None:
    # --- documented defaults ---
    if "WAKEWORD_PATIENCE" not in os.environ:
        check("documented patience default is 3 when env unset",
              main.WAKEWORD_PATIENCE == 3, str(main.WAKEWORD_PATIENCE))
    check("patience is at least 1", main.WAKEWORD_PATIENCE >= 1,
          str(main.WAKEWORD_PATIENCE))

    ev = threading.Event()  # cleared: assistant not speaking
    thr = main.WAKEWORD_THRESHOLD
    p = main.WAKEWORD_PATIENCE
    t0 = 1000.0

    # --- run counting ---
    run: dict[str, int] = {}
    main._wakeword_slot("jarvis", thr - 0.1, t0, run, 0.0, ev)
    check("below-threshold slot keeps run at 0", run.get("jarvis") == 0, str(run))

    main._wakeword_slot("jarvis", thr, t0 + 0.08, run, 0.0, ev)
    check("score exactly at threshold counts (>= semantics)",
          run.get("jarvis") == 1, str(run))

    main._wakeword_slot("jarvis", 0.1, t0 + 0.16, run, 0.0, ev)
    check("sub-threshold slot resets the streak", run.get("jarvis") == 0, str(run))

    # --- patience gate ---
    fired = [main._wakeword_slot("jarvis", 0.9, t0 + 0.24 + i * 0.08, run, 0.0, ev)
             for i in range(p)]
    check(f"fires on the {p}-th consecutive hot slot (not before)",
          bool(fired[-1]) and not any(fired[:-1]), repr(fired))
    check("run counter reaches patience", run.get("jarvis") == p, str(run))

    run["jarvis"] = 0  # caller's post-fire reset
    one = main._wakeword_slot("jarvis", 0.9, t0 + 1.0, run, 0.0, ev)
    check("single slot after reset does not fire", not one, repr(one))

    # --- cooldown ---
    last_wake = t0 + 2.0
    within = last_wake + main.WAKEWORD_COOLDOWN_S - 0.5  # inside the cooldown
    run2: dict[str, int] = {}
    blocked = [main._wakeword_slot("jarvis", 0.9, within + i * 0.08, run2,
                                   last_wake, ev) for i in range(p)]
    check("cooldown blocks firing", not any(blocked), repr(blocked))

    after = last_wake + main.WAKEWORD_COOLDOWN_S + 0.1  # cooldown expired
    run3: dict[str, int] = {}
    got = False
    for i in range(p):
        got = main._wakeword_slot("jarvis", 0.9, after + i * 0.08, run3,
                                  last_wake, ev)
    check("fires again after cooldown expires", got, repr(got))

    # --- speaking gate (don't re-trigger on our own TTS voice) ---
    ev.set()
    run4: dict[str, int] = {}
    blocked_speak = [main._wakeword_slot("jarvis", 0.9, after + 10 + i * 0.08,
                                         run4, 0.0, ev) for i in range(p)]
    check("speaking blocks firing", not any(blocked_speak), repr(blocked_speak))
    ev.clear()

    # --- per-model independence ---
    run5: dict[str, int] = {}
    main._wakeword_slot("model_a", 0.9, after + 20.0, run5, 0.0, ev)
    main._wakeword_slot("model_b", 0.1, after + 20.08, run5, 0.0, ev)
    check("per-model streaks are independent",
          run5.get("model_a") == 1 and run5.get("model_b") == 0, repr(run5))

    # --- patience=1 reproduces the old single-slot behaviour ---
    orig_p = main.WAKEWORD_PATIENCE
    main.WAKEWORD_PATIENCE = 1
    try:
        run6: dict[str, int] = {}
        single = main._wakeword_slot("jarvis", 0.9, after + 30.0, run6, 0.0, ev)
        check("patience=1 fires on a single hot slot", single, repr(single))
    finally:
        main.WAKEWORD_PATIENCE = orig_p


def main_runner() -> int:
    for fn in (test_substring_match, test_direct_path, test_custom_precedence,
               test_fallback_when_missing, test_empty_candidates, test_real_bundled,
               test_patience):
        fn()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("all wake-word checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_runner())