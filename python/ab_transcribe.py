#!/usr/bin/env python3
"""Transcribe one 16 kHz mono WAV with two whisper configurations and compare.

A/B harness for the `transcription-fix` work: legacy settings (base model,
greedy decoding, language auto-detect) vs. current defaults (small model,
beam search, Italian forced + initial prompt).

Optionally pass --expect "the phrase actually said" to score word recall
for each configuration.

Usage:
    .venv/bin/python ab_transcribe.py clip.wav
    .venv/bin/python ab_transcribe.py clip.wav --expect "metti un timer di dieci minuti"
"""

import argparse
import re
import time
import unicodedata
import wave

import numpy as np
from faster_whisper import WhisperModel

ITALIAN_PROMPT = "Ciao! Come posso aiutarti oggi?"

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _words(text: str) -> list:
    """Lowercase, fold accents (è->e), drop punctuation, split into words."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _PUNCT_RE.sub(" ", text).split()


def _word_recall(expected: str, hypothesis: str) -> float:
    """Fraction of expected words present in the hypothesis (bag-of-words)."""
    exp, hyp = _words(expected), _words(hypothesis)
    if not exp:
        return 0.0
    hits = 0
    remaining = list(hyp)
    for w in exp:
        if w in remaining:
            hits += 1
            remaining.remove(w)
    return hits / len(exp)


def load_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise SystemExit(
                f"expected 16 kHz mono int16 WAV, got {w.getframerate()} Hz "
                f"{w.getnchannels()} ch {w.getsampwidth() * 8} bit"
            )
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def run(model: WhisperModel, audio: np.ndarray, label: str,
        language: str | None, beam: int, prompt: str | None,
        expect: str | None = None, vad_filter: bool = False) -> float:
    t0 = time.monotonic()
    segments, info = model.transcribe(
        audio.astype(np.float32) / 32768.0,
        language=language,
        beam_size=beam,
        condition_on_previous_text=False,
        initial_prompt=prompt,
        vad_filter=vad_filter,
    )
    text = " ".join(seg.text for seg in segments)
    dt = time.monotonic() - t0
    print(f"\n--- {label} ---")
    print(f"lang={info.language} (p={info.language_probability:.2f})  decode {dt:.1f}s")
    print(text)
    if expect is not None:
        recall = _word_recall(expect, text)
        print(f"word recall vs expected: {recall:.0%} "
              f"({sum(1 for w in _words(expect) if w in _words(text))}/{len(_words(expect))} words)")
    return dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="16 kHz mono int16 WAV (see test_pipeline.py --save-wav)")
    ap.add_argument("--download-root", default="models")
    ap.add_argument("--expect", default=None,
                    help="the phrase actually said; scores word recall per config")
    args = ap.parse_args()

    audio = load_wav(args.wav)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    print(f"clip: {audio.size / 16000.0:.1f}s, RMS {rms:.0f}")
    if args.expect:
        print(f"expected: {args.expect!r}")

    legacy = WhisperModel("base", device="cpu", compute_type="int8",
                          download_root=args.download_root)
    run(legacy, audio, "LEGACY  base / beam=1 / auto", None, 1, None, args.expect)

    new = WhisperModel("small", device="cpu", compute_type="int8",
                       download_root=args.download_root)
    run(new, audio, "NEW     small / beam=5 / it / prompt / vad", "it", 5,
        ITALIAN_PROMPT, args.expect, vad_filter=True)


if __name__ == "__main__":
    main()
