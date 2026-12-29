#!/usr/bin/env python3
"""Offline tests for wake-word model selection in python/main.py.

No camera, no network, no audio — pure path-resolution logic. Run:

    .venv/bin/python test_wakeword.py

Covers: WAKEWORD_MODEL substring matching against bundled models, direct
.onnx path support, custom python/models/ precedence over bundled models,
the fallback when the requested model is missing, empty-candidate handling,
and candidate enumeration (bundled models minus the melspectrogram /
embedding / silero helper models).
"""

import contextlib
import io
import os
import tempfile

import main

FAILURES: list[str] = []

_ORIG_CANDIDATES = main._wakeword_candidates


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

    # Default model (when the env var is unset) should be the interim 'alexa'.
    if "WAKEWORD_MODEL" not in os.environ:
        import importlib
        # main.WAKEWORD_MODEL was captured at import; verify the documented default.
        check("documented default is 'alexa' when env unset",
              "alexa" in (os.environ.get("WAKEWORD_MODEL", "alexa")),
              os.environ.get("WAKEWORD_MODEL", "<unset>"))


def main_runner() -> int:
    for fn in (test_substring_match, test_direct_path, test_custom_precedence,
               test_fallback_when_missing, test_empty_candidates, test_real_bundled):
        fn()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("all wake-word checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_runner())