#!/usr/bin/env python3
"""Speak text out loud on THIS machine's speakers (local Piper TTS).

Usage:
    .venv/bin/python say.py "Hello world"
    .venv/bin/python say.py --lang it "Ciao, come stai?"
    .venv/bin/python say.py --wav out.wav "text"   # also save the audio

Language is auto-detected (Italian/English) unless --lang is given.
Loads .env from this directory if present (only needed for camera output).
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_env(path: str = os.path.join(HERE, ".env")) -> None:
    """Minimal .env loader; never overrides variables already in the environment."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip("\"'"))


_load_env()
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from tts import PiperTTS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Speak text on the local speakers (PipeWire/sounddevice).")
    ap.add_argument("text", nargs="+", help="text to speak")
    ap.add_argument("--lang", choices=["it", "en"],
                    help="force language (default: auto-detect)")
    ap.add_argument("--wav", metavar="PATH",
                    help="also write the synthesized audio to this WAV file")
    args = ap.parse_args()
    text = " ".join(args.text)

    tts = PiperTTS()
    tts.warm()
    pcm, sr = tts.synthesize(text, detected=args.lang)
    if pcm.size == 0:
        print("[say] nothing synthesized", file=sys.stderr)
        return 1

    if args.wav:
        import wave
        with wave.open(args.wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        print(f"[say] wrote {args.wav}")

    print(f"[say] speaking {text!r} ({pcm.size / sr:.1f}s) ...")
    tts.play_pc(pcm, sr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())