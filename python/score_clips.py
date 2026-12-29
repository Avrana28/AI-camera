#!/usr/bin/env python3
"""Batch A/B scoring for recorded voice clips.

Runs the LEGACY (base/beam1/auto) vs NEW (small/beam5/it/prompt/vad) whisper
configs over every clip in a manifest and prints a summary table.

Manifest format — one clip per line:

    name|expected phrase

`name` is the WAV basename without extension (looked up as
<scratch-dir>/<name>.wav). The expected phrase is optional: a line with
just `name` runs the A/B without word-recall scoring. Lines starting
with `#` and blank lines are ignored.

Usage:
    .venv/bin/python score_clips.py manifest.txt [--scratch .scratch]
"""

import argparse
import sys

import numpy as np
from faster_whisper import WhisperModel

from ab_transcribe import ITALIAN_PROMPT, _word_recall, load_wav


def _fmt_recall(expect: str | None, text: str) -> str:
    if expect is None:
        return "-"
    return f"{_word_recall(expect, text):.0%}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch A/B transcription scoring")
    ap.add_argument("manifest", help="file with `name|expected phrase` lines")
    ap.add_argument("--scratch", default=".scratch",
                    help="directory holding the WAV clips (default .scratch)")
    ap.add_argument("--download-root", default="models")
    args = ap.parse_args()

    entries = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, expect = line.partition("|")
            entries.append((name.strip(), expect.strip() or None))
    if not entries:
        print("manifest has no entries", file=sys.stderr)
        return 1

    import os
    import time

    legacy = WhisperModel("base", device="cpu", compute_type="int8",
                          download_root=args.download_root)
    new = WhisperModel("small", device="cpu", compute_type="int8",
                       download_root=args.download_root)

    rows = []
    for name, expect in entries:
        path = os.path.join(args.scratch, f"{name}.wav")
        if not os.path.isfile(path):
            print(f"[skip] {path} not found")
            continue
        try:
            audio = load_wav(path)
        except SystemExit as exc:
            print(f"[skip] {name}: {exc}")
            continue
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))

        segs_l, info_l = legacy.transcribe(
            audio.astype(np.float32) / 32768.0,
            language=None, beam_size=1,
            condition_on_previous_text=False, initial_prompt=None)
        text_l = " ".join(s.text for s in segs_l)

        t0 = time.monotonic()
        segs_n, info_n = new.transcribe(
            audio.astype(np.float32) / 32768.0,
            language="it", beam_size=5,
            condition_on_previous_text=False, initial_prompt=ITALIAN_PROMPT,
            vad_filter=True)  # match production (main.py) silence handling
        text_n = " ".join(s.text for s in segs_n)
        dt = time.monotonic() - t0

        rows.append({
            "name": name, "secs": audio.size / 16000.0, "rms": rms,
            "expect": expect,
            "legacy_lang": info_l.language,
            "legacy_recall": _fmt_recall(expect, text_l),
            "new_lang": info_n.language,
            "new_lang_p": info_n.language_probability,
            "new_recall": _fmt_recall(expect, text_n),
            "new_text": text_n.strip(),
            "decode_s": dt,
        })

    if not rows:
        print("no clips scored", file=sys.stderr)
        return 1

    print(f"\n{'clip':<16}{'secs':>6}{'rms':>7}  "
          f"{'legacy':<10}{'new':<14}{'decode':>7}  new text")
    for r in rows:
        lang_cell = (f"{r['legacy_lang']}/{r['legacy_recall']}"
                     f" -> it/{r['new_recall']}")
        print(f"{r['name']:<16}{r['secs']:>6.1f}{r['rms']:>7.0f}  "
              f"{lang_cell:<14}{r['decode_s']:>6.1f}s  {r['new_text']}")
        if r["expect"]:
            print(f"{'':<16}expected: {r['expect']}")

    scored = [r for r in rows if r["expect"]]
    if scored:
        avg = sum(float(r["new_recall"].rstrip("%")) for r in scored) / len(scored)
        print(f"\nmean NEW word recall on {len(scored)} scored clip(s): {avg:.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())