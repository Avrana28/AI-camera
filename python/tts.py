"""Text-to-speech for the voice assistant.

Synthesizes speech with Piper neural voices (Italian + English) and plays it
back either on the local PC speakers (sounddevice) or through the camera's
built-in speaker: the audio is written to a temporary MP3 that pytapo's Talk
session streams to the camera (8 kHz mono A-law MPEG-TS).

Language selection:
  * ``TTS_VOICE`` env var forces a specific voice (a language code ``it``/``en``
    or a full piper voice id such as ``it_IT-paola-medium``).
  * Otherwise the language Whisper detected for the transcript is used when we
    have a matching voice.
  * Otherwise a small diacritics/word heuristic picks IT or EN.
  * Ambiguous cases default to **Italian**.

Voices are expected flat inside ``models/`` (``<voice-id>.onnx`` + ``.onnx.json``);
a missing voice is auto-downloaded on first use via ``piper_tts.download_voices``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_env(path: str | None = None) -> None:
    """Minimal .env loader; never overrides variables already in the environment.

    main.py does not source .env itself, so tts.py loads it for the camera
    credentials (CAMERA_IP, TAPO_PASS, TAPO_PASS_CLOUD, ...).
    """
    path = path or os.path.join(_HERE, ".env")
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

MODEL_DIR = os.environ.get("TTS_MODEL_DIR", os.path.join(_HERE, "models"))

# language code -> piper voice id (downloaded flat into MODEL_DIR)
_VOICES = {
    "it": "it_IT-paola-medium",
    "en": "en_US-lessac-medium",
}
_DEFAULT_LANG = "it"
_TTS_VOICE = os.environ.get("TTS_VOICE", "").strip()

# Italian diacritics — English essentially never uses these.
_IT_DIACRITICS = frozenset("àèéìòùÀÈÉÌÒÙ")

# Small word lists for the language fallback heuristic (mostly unambiguous).
_IT_WORDS = frozenset("""
sono sei è ci come cosa dove perché perche grazie pregolo ciao
buongiorno buonasera buonanotte buomattina sì si no non una uno il lo la
i gli le per con che della dello dell alla al dal di a in dentro questo
questa questi queste quanto quanta molti molta io tu lui noi voi
loro fa fare stato essere posso vuoi vuole deve devono adesso ora
sempre mai anche solo ancora già prima dopo sopra sotto molto poco tutto
tutta tutti niente qualcosa
""".split())

_EN_WORDS = frozenset("""
the is are was were what how why when where you your hello hi thanks thank
please yes this that with for and can could would should about into time
have has had do does did will just really very much many some from they
them their there here now good morning evening night welcome help answer
""".split())

# --- camera speaker (pytapo Talk) ------------------------------------------
# One cached Tapo client per credential set. pytapo's control API calls are
# synchronous, so a client is safe to reuse across asyncio.run() sessions.
_tapo_cache: dict = {}
_tapo_lock = threading.Lock()


def _get_tapo(host: str, user: str, password: str,
              cloud_password: str = ""):
    """Return a cached pytapo Tapo client (created on first use).

    ``cloud_password`` (the TP-Link account password) is required by the
    media-session API that Talk playback uses — ``example.py`` passes it and
    that is the combination the camera accepts. pytapo's TPAP transport
    always logs in as the literal username ``admin`` regardless of the
    ``user`` argument, which is what the camera's "Third-Party Compatibility"
    mode expects.
    """
    key = (host, user, password, cloud_password)
    with _tapo_lock:
        tapo = _tapo_cache.get(key)
        if tapo is None:
            from pytapo import Tapo

            tapo = Tapo(host, user, password, cloudPassword=cloud_password)
            _tapo_cache[key] = tapo
        return tapo


class PiperTTS:
    """Piper-based speech synthesis with PC and camera playback support."""

    def __init__(self, model_dir: str | os.PathLike = MODEL_DIR,
                 voice_override: str | None = None):
        self._dir = Path(model_dir)
        self._override = (voice_override or _TTS_VOICE).strip()
        self._voices: dict[str, object] = {}
        self._load_lock = threading.Lock()
        self.sample_rate: int | None = None  # set once a voice is loaded

    # ------------------------------------------------------------------ voices
    def _voice_path(self, voice_id: str) -> Path:
        return self._dir / f"{voice_id}.onnx"

    def _ensure_downloaded(self, voice_id: str) -> None:
        if self._voice_path(voice_id).is_file():
            return
        try:
            from piper_tts.download_voices import download_voice
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                f"piper_tts not available; cannot download voice '{voice_id}'"
            ) from exc
        self._dir.mkdir(parents=True, exist_ok=True)
        print(f"[tts] downloading voice '{voice_id}' into {self._dir} ...")
        download_voice(voice_id, self._dir)

    def _load_voice(self, voice_id: str):
        with self._load_lock:
            if voice_id in self._voices:
                return self._voices[voice_id]
            from piper_tts import PiperVoice
            self._ensure_downloaded(voice_id)
            voice = PiperVoice.load(str(self._voice_path(voice_id)))
            self.sample_rate = voice.config.sample_rate
            self._voices[voice_id] = voice
            return voice

    def warm(self) -> None:
        """Preload the voice that default/override selection would use.

        Call on a background thread so the first reply isn't slowed by voice
        loading. Errors are logged, not raised (TTS is best-effort).
        """
        try:
            lang = self._override_lang(self._override) if self._override else _DEFAULT_LANG
            self._load_voice(_VOICES.get(lang, _VOICES[_DEFAULT_LANG]))
        except Exception as exc:  # noqa: BLE001
            print(f"[tts] voice preload failed: {exc}")

    # --------------------------------------------------------------- language
    def resolve_language(self, text: str, detected: str | None = None) -> str:
        """Pick 'it' or 'en' for *text*, given Whisper's *detected* language."""
        if self._override:
            return self._override_lang(self._override)
        if detected and detected.strip().lower() in _VOICES:
            return detected.strip().lower()
        return self._heuristic_language(text)

    def _override_lang(self, override: str) -> str:
        if override in _VOICES:
            return override
        # full voice id like "it_IT-paola-medium" -> leading language code
        lang = override.split("_", 1)[0].strip().lower()
        return lang if lang in _VOICES else _DEFAULT_LANG

    @staticmethod
    def _heuristic_language(text: str) -> str:
        t = text or ""
        if any(ch in _IT_DIACRITICS for ch in t):
            return "it"
        words = {w.strip(".,!?;:").lower() for w in t.split()}
        it_hits = len(words & _IT_WORDS)
        en_hits = len(words & _EN_WORDS)
        if it_hits > en_hits:
            return "it"
        if en_hits > it_hits:
            return "en"
        return _DEFAULT_LANG  # ambiguous -> Italian

    # ------------------------------------------------------------ synthesis
    def synthesize(self, text: str, language: str | None = None,
                   detected: str | None = None):
        """Return ``(pcm_int16, sample_rate)`` for *text* in the chosen language."""
        text = (text or "").strip()
        sr = self.sample_rate or 22050
        if not text:
            return np.zeros(0, dtype=np.int16), sr
        lang = language or self.resolve_language(text, detected)
        voice_id = _VOICES.get(lang, _VOICES[_DEFAULT_LANG])
        voice = self._load_voice(voice_id)
        sr = voice.config.sample_rate
        parts = [chunk.audio_int16_array for chunk in voice.synthesize(text)]
        if not parts:
            return np.zeros(0, dtype=np.int16), sr
        return np.concatenate(parts), sr

    # -------------------------------------------------------- PC playback
    # Piper voices run at ~22 kHz, but many sound cards — and the ALSA path
    # PortAudio falls back to on Linux — refuse unusual sample rates. Ask the
    # default output device what it actually wants and resample to match.
    _PLAYBACK_RATES = (48000, 44100, 32000, 24000, 22050, 16000)

    @staticmethod
    def _resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        """Linear-interpolation resampler; fine for speech, zero dependencies."""
        if src_sr == dst_sr or pcm.size == 0:
            return pcm
        n_out = max(1, int(round(pcm.size * dst_sr / src_sr)))
        x_new = np.linspace(0.0, pcm.size - 1, n_out)
        out = np.interp(x_new, np.arange(pcm.size, dtype=np.float64),
                        pcm.astype(np.float64))
        return np.clip(out, -32768, 32767).astype(np.int16)

    def _playback_rates(self, native_sr: int) -> list[int]:
        """Sample rates to try, preferred first: the default output device's
        native rate, then the voice's own rate, then common card rates."""
        rates: list[int] = []
        try:
            import sounddevice as sd

            dev = sd.query_devices(kind="output")
            dev_sr = int(float(dev.get("default_samplerate") or 0))
            if dev_sr > 0:
                rates.append(dev_sr)
        except Exception:  # noqa: BLE001  # no audio subsystem -> use defaults
            pass
        for rate in (native_sr, *self._PLAYBACK_RATES):
            if rate not in rates:
                rates.append(rate)
        return rates

    def play_pc(self, pcm: np.ndarray, sr: int) -> None:
        """Play int16 PCM on the local speakers (blocking until finished).

        Order matters. Desktop players (``pw-play``/``paplay``) go through
        PipeWire/Pulse, which honours the user's *actual* default sink —
        including Bluetooth headphones. PortAudio's ALSA backend, by contrast,
        may open the raw hardware default device and silently play into the
        void when that is not where the headphones live. So try the desktop
        players first, fall back to sounddevice only when they are absent or
        fail, and keep ffplay as a last resort.
        """
        if pcm is None or pcm.size == 0:
            return
        # 1) PipeWire/Pulse desktop players — respect the default sink (BT).
        if self._play_via_players(pcm, sr, ("pw-play", "paplay")):
            return
        # 2) No desktop player (or all failed): PortAudio with rate negotiation.
        if self._play_via_sounddevice(pcm, sr):
            return
        # 3) Last resort.
        self._play_via_players(pcm, sr, ("ffplay",))

    def _play_via_players(self, pcm: np.ndarray, sr: int,
                          players: tuple[str, ...]) -> bool:
        """Write PCM to a temp WAV and play it with the first working player.

        Returns True if one of *players* played the audio successfully.
        """
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm.tobytes())
            cmds: list[list[str]] = []
            for name in players:
                exe = shutil.which(name)
                if not exe:
                    continue
                if name == "ffplay":
                    cmds.append([exe, "-nodisp", "-autoexit",
                                 "-loglevel", "error", path])
                else:
                    cmds.append([exe, path])
            if not cmds:
                return False
            for cmd in cmds:
                try:
                    result = subprocess.run(cmd, check=False,
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)
                except Exception:  # noqa: BLE001
                    continue
                if result.returncode == 0:
                    return True
                print(f"[warn] {cmd[0]} exited with {result.returncode}; "
                      "trying next player")
            return False
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _play_via_sounddevice(self, pcm: np.ndarray, sr: int) -> bool:
        """Play via PortAudio/sounddevice, negotiating the sample rate.

        Returns True on success. Only used when no desktop player is available.
        """
        try:
            import sounddevice as sd
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] sounddevice unavailable ({exc})")
            return False
        last_exc: Exception | None = None
        for rate in self._playback_rates(sr):
            try:
                data = pcm if rate == sr else self._resample_linear(pcm, sr, rate)
                sd.play(data, rate, blocking=False)
                sd.wait()
                return True
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
        print(f"[warn] sounddevice playback failed ({last_exc})")
        return False

    def _stream_media_to_camera(self, media_path: str,
                                register_cancel=None) -> bool:
        """Stream an existing media file to the camera speaker via pytapo Talk.

        Talk decodes anything ffmpeg can read to 8 kHz G.711 A-law and streams
        it at the correct rate (with a short lead-in so the speaker warms up
        before the audio).  Credentials come from the environment, like
        ``example.py``: ``CAMERA_IP`` (required), ``TAPO_PASS`` (camera account
        password) and ``TAPO_PASS_CLOUD`` (TP-Link cloud password; falls back
        to ``CAMERA_PASS``).  ``CAMERA_USER`` is optional and defaults to
        ``admin``; ``CAMERA_LEAD_IN_S`` (default 1.0) tunes the warm-up.
        Blocking until the stream finishes — raise-on-failure is left to the
        callers, which decide how to report.

        ``register_cancel`` is an optional callable invoked once the stream is
        live: it receives a zero-arg function that aborts playback from any
        thread (cancelling the task stops FFmpeg and releases the speaker —
        Talk's documented stop path).  Returns False when cancelled early.
        """
        host = os.environ.get("CAMERA_IP", "").strip()
        user = os.environ.get("CAMERA_USER", "").strip() or "admin"
        password = os.environ.get("TAPO_PASS", "").strip()
        cloud_pass = (os.environ.get("TAPO_PASS_CLOUD", "").strip()
                      or os.environ.get("CAMERA_PASS", "").strip())
        if not (host and password and cloud_pass):
            print("[tts] camera target requested but CAMERA_IP / TAPO_PASS / "
                  "TAPO_PASS_CLOUD are unset — skipping camera playback")
            return False
        try:
            import asyncio

            from pytapo.media_stream.talk import Talk
        except ImportError as exc:  # pragma: no cover
            print(f"[tts] pytapo not available for camera playback: {exc}")
            return False
        lead_in = float(os.environ.get("CAMERA_LEAD_IN_S", "1.0"))

        # Build the Tapo client *before* entering the event loop. Its
        # constructor issues synchronous control calls that run through
        # pytapo's own internal loop (run_until_complete), which cannot run
        # while another loop is active in this thread. Talk.getMediaSession
        # is fine because pytapo dispatches it via asyncio.to_thread.
        tapo = _get_tapo(host, user, password, cloud_pass)

        async def _run() -> None:
            async with Talk(tapo) as talk:
                await talk.play(media_path, lead_in_seconds=lead_in)

        # Manual loop (instead of asyncio.run) so the task stays cancellable
        # from another thread via register_cancel.
        loop = asyncio.new_event_loop()
        try:
            task = loop.create_task(_run())
            if register_cancel is not None:
                def _cancel() -> None:
                    try:
                        if not task.done():
                            loop.call_soon_threadsafe(task.cancel)
                    except RuntimeError:
                        pass  # loop already closed — playback is over anyway
                register_cancel(_cancel)
            try:
                loop.run_until_complete(task)
            except asyncio.CancelledError:
                print("[tts] camera stream stopped early")
                return False
        finally:
            loop.close()
        print("[tts] played on camera speaker")
        return True

    def play_camera(self, pcm: np.ndarray, sr: int) -> bool:
        """Play PCM through the camera speaker via pytapo Talk.

        Writes the PCM to a temporary MP3 and lets ``Talk.play`` decode it
        (see ``_stream_media_to_camera`` for the credential/stream details).
        """
        if pcm.size == 0:
            return False
        tmpdir = tempfile.mkdtemp(prefix="tapo_tts_")
        wav_path = os.path.join(tmpdir, "tts.wav")
        mp3_path = os.path.join(tmpdir, "tts.mp3")
        try:
            # 1) PCM -> temp WAV -> temp MP3 (Talk plays any ffmpeg-readable
            # media file; MP3 matches the verified manual-playback path).
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm.tobytes())
            conv = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path,
                 "-acodec", "libmp3lame", "-q:a", "4", mp3_path],
                capture_output=True, timeout=60)
            if conv.returncode != 0 or not os.path.exists(mp3_path):
                err = conv.stderr.decode(errors="replace")[:200]
                print(f"[warn] WAV->MP3 conversion failed: {err}")
                return False
            # 2) Stream the temp MP3 to the camera speaker.
            try:
                return self._stream_media_to_camera(mp3_path)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] camera playback failed: {exc}")
                return False
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def play_camera_file(self, path: str, register_cancel=None) -> bool:
        """Play an existing media file (MP3/WAV/...) on the camera speaker.

        pytapo's Talk decodes anything ffmpeg can read down to 8 kHz G.711
        A-law, so a pre-recorded file (e.g. a timer ringtone) goes straight
        through — no PCM synthesis round-trip.  Blocking until the stream
        finishes; run it in a background thread for long files.
        ``register_cancel`` works as in ``_stream_media_to_camera`` — it lets
        the caller abort the stream early (timer ringtone stop).
        """
        if not path or not os.path.isfile(path):
            print(f"[tts] camera media file not found: {path}")
            return False
        try:
            return self._stream_media_to_camera(path, register_cancel=register_cancel)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] camera file playback failed: {exc}")
            return False

    # ----------------------------------------------------- camera (A-law)
    def to_alaw_8k(self, pcm: np.ndarray, sr: int) -> bytes:
        """Convert int16 PCM -> G.711 A-law mono @ 8000 Hz (camera Talk).

        Tries ffmpeg (exact, preferred), then PyAV as an in-process fallback.
        Returns b"" if neither is available.
        """
        if pcm is None or pcm.size == 0:
            return b""
        raw = pcm.tobytes()
        if shutil.which("ffmpeg"):
            try:
                p = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error",
                     "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                     "-f", "alaw", "-ar", "8000", "-ac", "1", "pipe:1"],
                    input=raw, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, check=True)
                if p.stdout:
                    return p.stdout
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] ffmpeg A-law conversion failed ({exc})")
        try:
            import av
            resampler = av.AudioResampler(format="s16", layout="mono",
                                          rate=8000, frame_size=160)
            encoder = av.CodecContext.create("pcm_alaw", "w")
            encoder.sample_rate = 8000
            encoder.layout = "mono"
            encoder.format = "s16"
            frame = av.AudioFrame.from_ndarray(
                pcm.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = sr
            out = bytearray()
            for f in resampler.resample(frame):
                for pkt in encoder.encode(f):
                    out += bytes(pkt)
            for pkt in encoder.encode(None):
                out += bytes(pkt)
            if out:
                return bytes(out)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] PyAV A-law conversion failed ({exc})")
        return b""

    # -------------------------------------------------------------- speak
    def speak(self, text: str, detected: str | None = None,
              target: str = "pc") -> bool:
        """Synthesize *text* and play it to *target* ('pc'|'camera'|'both').

        Returns True if audio was produced and at least one target played it.
        """
        pcm, sr = self.synthesize(text, detected=detected)
        if pcm.size == 0:
            return False
        played = False
        if target in ("pc", "both"):
            self.play_pc(pcm, sr)
            played = True
        if target in ("camera", "both"):
            if self.play_camera(pcm, sr):
                played = True
        return played
