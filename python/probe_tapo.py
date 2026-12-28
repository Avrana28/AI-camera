#!/usr/bin/env python3
"""Probe the Tapo camera: auth + two-way-audio capability.

Tries the RTSP credentials first, then reports what the camera supports.
Does NOT touch the LLM server.

Credentials are read from the environment — never hardcode them here:
    CAMERA_IP    camera host, e.g. 192.168.1.50
    CAMERA_USER  camera account user (the local RTSP account for Tapo)
    CAMERA_PASS  that account's password
"""
import os
import sys

HOST = os.environ.get("CAMERA_IP", "").strip()
_USER = os.environ.get("CAMERA_USER", "").strip()
_PASS = os.environ.get("CAMERA_PASS", "").strip()
CANDIDATE_CREDS = [(_USER, _PASS)] if _USER and _PASS else []

def try_login(user, password):
    from pytapo import Tapo
    tapo = Tapo(HOST, user, password)
    info = tapo.getBasicInfo()
    return tapo, info

def main():
    if not HOST or not CANDIDATE_CREDS:
        print("[!] Set CAMERA_IP / CAMERA_USER / CAMERA_PASS in the environment "
              "before running this probe (e.g. via python/.env or your shell).")
        return 1
    tapo = None
    for user, pw in CANDIDATE_CREDS:
        try:
            print(f"[..] trying login user={user!r}")
            tapo, info = try_login(user, pw)
            print(f"[+] LOGIN OK with user={user!r}")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[-] login failed user={user!r}: {type(exc).__name__}: {exc}")
    if tapo is None:
        print("\n[!] No credentials worked. Need the Tapo camera-account password.")
        return 1

    # Basic info
    try:
        bi = tapo.getBasicInfo()
        print("\n=== Basic Info ===")
        for k in ("ssids", "fwVersion", "hwVersion", "deviceName", "deviceModel",
                  "deviceType", "mfrInfo", "specInfo", "lanStarStatus"):
            if k in bi:
                print(f"  {k}: {bi[k]}")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] getBasicInfo failed: {exc}")

    # Look for audio / speaker related keys anywhere in info
    try:
        import json
        blob = json.dumps(tapo.getBasicInfo(), default=str)
        for kw in ("audio", "speaker", "talk", "mic", "alarm"):
            if kw in blob.lower():
                print(f"[i] info mentions '{kw}'")
    except Exception:  # noqa: BLE001
        pass

    # Check if Talk / media session machinery exists
    print("\n=== Two-way audio capability ===")
    try:
        from pytapo.media_stream._utils import StreamType
        sess = tapo.getMediaSession(StreamType.Stream)
        print(f"[+] getMediaSession OK: {type(sess).__name__}")
    except Exception as exc:  # noqa: BLE001
        print(f"[-] getMediaSession failed: {type(exc).__name__}: {exc}")

    # List public methods that look audio/speaker related
    print("\n=== Candidate Talk/audio methods on Tapo ===")
    for name in sorted(dir(tapo)):
        if any(k in name.lower() for k in ("talk", "audio", "speak", "speaker", "media")):
            print(f"  - {name}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
