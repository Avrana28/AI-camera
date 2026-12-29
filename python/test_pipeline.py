#!/usr/bin/env python3
"""Smoke test for the RTSP pipeline.

Connects to a stream, runs the C demuxer for a few seconds, and checks that
audio samples and video frames actually flow. Exit code 0 = success.

Usage:
    python test_pipeline.py rtsp://user:pass@host:554/stream1 [--seconds N]
"""

import argparse
import sys
import time
import re

import numpy as np

from main import FastRTSP


def main() -> int:
    ap = argparse.ArgumentParser(description="RTSP pipeline smoke test")
    ap.add_argument("url", help="RTSP URL to test")
    ap.add_argument("--seconds", type=float, default=8.0,
                    help="how long to sample the stream (default 8)")
    ap.add_argument("--save-wav", metavar="PATH", default=None,
                    help="also write the captured 16 kHz mono audio to this WAV file")
    args = ap.parse_args()

    stream = FastRTSP(args.url)
    try:
        stream.start(ready_timeout_s=15.0)
    except RuntimeError as exc:
        # redact any credentials embedded in the URL before printing
        msg = re.sub(r"://[^/@\s]+:[^/@\s]+@", "://***:***@", str(exc))
        print(f"FAIL: connect: {msg}")
        return 1

    audio_samples = 0
    frames = 0
    frame_shape = None
    audio_rms = 0.0
    audio_nonzero = 0
    wav_parts: list = []
    deadline = time.monotonic() + args.seconds

    try:
        while time.monotonic() < deadline:
            chunk = stream.get_audio(4096)
            if chunk.size:
                audio_samples += chunk.size
                audio_rms += float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                audio_nonzero += int(np.count_nonzero(chunk))
                if args.save_wav:
                    wav_parts.append(chunk.copy())

            frame = stream.get_frame()
            if frame is not None:
                frames += 1
                if frame_shape is None:
                    frame_shape = frame.shape
                    if not np.any(frame):
                        print("WARN: first frame is all-black (stream may still be starting)")

            if not stream.is_alive():
                print(f"FAIL: stream died: {stream._error() or 'disconnected'}")
                return 1
            if not chunk.size and frame is None:
                time.sleep(0.01)
    finally:
        if args.save_wav and wav_parts:
            import wave

            with wave.open(args.save_wav, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(np.concatenate(wav_parts).tobytes())
            print(f"saved wav     : {args.save_wav} "
                  f"({sum(p.size for p in wav_parts) / 16000.0:.1f}s)")
        stream.close()

    avg_rms = audio_rms / max(audio_samples / 16000.0, 1e-9)
    print(f"duration      : {args.seconds:.1f}s")
    print(f"audio samples : {audio_samples} ({audio_samples / 16000.0:.1f}s @16kHz)")
    print(f"audio RMS     : {avg_rms:.0f} (non-zero: {audio_nonzero}/{audio_samples})")
    print(f"video frames  : {frames} shape={frame_shape}")

    ok = True
    if audio_samples == 0:
        print("FAIL: no audio samples received")
        ok = False
    if frames == 0:
        print("FAIL: no video frames received")
        ok = False
    if audio_samples > 0 and audio_nonzero == 0:
        print("FAIL: audio is all zeros")
        ok = False
    if ok:
        print("PASS: audio and video flowing")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
