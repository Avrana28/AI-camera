# Disclaimer this project was made by AI
I was playing around with a local instance of Qwen4 and I wanted to test its capabilities; I started this project
and I never continued, from the tests I did it all seam to kind of work.
If you want to fork make it better or just use it I hope you enjoy I should have used the right license for that

# Local AI Voice Assistant for IP Cameras

A fully local voice assistant that runs against an RTSP IP camera (developed on a
Tapo TC70; any camera exposing an RTSP stream with audio works):

```
RTSP audio ──► openWakeWord (wake word, default "jarvis") ──► capture until you stop talking
            ──► faster-whisper STT ──► local LLM (OpenAI-compatible API)
            ──► Piper TTS ──► spoken reply (PC speakers, or camera talkback)
```

Nothing is sent to the cloud: wake word, speech-to-text, language model, and
text-to-speech all run on the local machine.

## Features

- **Wake word** — openWakeWord; the bundled ONNX models ship inside the wheel.
  Defaults to the custom Italian `jarvis` model (`python/models/jarvis.onnx`);
  set `WAKEWORD_MODEL` to pick a bundled model (`alexa`, `hey_jarvis`, ...) or
  a direct `.onnx` path. A wake fires only after `WAKEWORD_PATIENCE`
  consecutive above-threshold 80 ms slots — isolated noise spikes don't trigger
  it (measured: ~7x fewer false wakes at threshold 0.5 / patience 3).
- **Voice-activity capture** — silero VAD records from speech onset until ~5 s
  of trailing silence; hard cap 30 s (`MAX_CLIP_S`, configurable).
- **Speech-to-text** — faster-whisper on CPU (int8); the `medium` model is
  downloaded to `python/models/` on first run (~1.5 GB). **Tuned for Italian**: the
  language is forced to Italian by default (`WHISPER_LANGUAGE=it`) with beam
  search decoding (`WHISPER_BEAM`), which is far more reliable than whisper's
  auto-detection on short commands. ⚠️ Non-Italian speech will be transcribed
  as Italian (and come out garbled) — set `WHISPER_LANGUAGE=auto` to let
  whisper detect the language, or a specific code (`en`, `fr`, …) to force
  another one.
- **LLM** — any OpenAI-compatible server (`/v1/chat/completions`).
- **Skills** — the model can *act*, not just chat: it invokes registered
  skills (timers, alarms, the clock and web search out of the box — real
  timers and alarms that ring on a countdown or at a specific time like "le
  cinque del pomeriggio", time/date awareness, and news/research questions
  answered from a local searXNG instance). The registry is rendered into the
  system prompt automatically; adding a capability = one module + one
  import. See [Skills](#skills-harness).
- **Text-to-speech** — Piper neural voices, Italian/English auto-detected from
  the reply. Plays on the PC by default; with `TTS_TARGET=camera` the audio is
  written to a temporary MP3 and streamed to the camera's speaker via pytapo's
  Talk session.
- **Hand detection** — MediaPipe hand landmarker prints `✋ Hands detected`
  (a side channel usable for gestures). A steady **thumbs-up** while a timer
  ringtone is playing stops it on every speaker.
- **Camera vision** — a background monitor samples the RTSP frames every ~2 s
  and asks a vision-language model on the LAN (e.g. Qwen2.5-VL on your GPU
  server) for a detailed scene summary (3–4 sentences: people, objects,
  anything noteworthy). The summary reaches the assistant's
  LLM context **only after the wake word** and only while fresh (≤30 s) — the
  room is never sent to the text LLM on its own, and a cheap motion gate skips
  the VLM while nothing changes. The assistant can also *steer* the camera with
  a `vision_focus` skill — point it at "the phone on the table" and get a
  focused description instead of a bland scene dump. See
  [Camera vision](#camera-vision).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/rtsp_demuxer.c` | C shared library: RTSP demux → 16 kHz mono PCM + RGB frames |
| `Makefile` | builds `librtsp_demuxer.so` |
| `python/main.py` | the assistant pipeline (ctypes bridge to the C library) |
| `python/tts.py` | Piper TTS backends (PC playback / camera talkback) |
| `python/skills.py` | Skills harness: registry, prompt rendering, invocation parser, dispatcher |
| `python/timers.py` | Timer & alarm skills (`timer_set` / `alarm_set` / `timer_list` / `timer_cancel`) + in-process scheduler |
| `python/clock.py` | Clock skill (`current_time`) + the day-granularity date line for the system prompt |
| `python/websearch.py` | Web search skill (`web_search`) — queries the local searXNG instance; results are summarised by a follow-up LLM call |
| `python/vision.py` | Vision monitor: samples the camera frames, asks a LAN VLM for a scene summary, injects it after the wake word (motion-gated) |
| `python/ringtones/` | Timer-expiry ringtone(s) — first audio file plays on expiry, routed per `TTS_TARGET` (`TIMER_SOUND` overrides) |
| `python/test_skills.py` | Offline tests for the harness, the timer skills and the web search skill |
| `python/test_vision.py` | Offline tests for the vision monitor (synthetic frames + fake VLM) |
| `python/say.py`, `python/say` | standalone "say anything" CLI (TTS testing) |
| `python/probe_tapo.py` | diagnostic: Tapo auth + two-way-audio capability |
| `python/test_pipeline.py` | offline pipeline test |
| `python/pyproject.toml`, `uv.lock` | Python dependencies |

## Prerequisites

### To build the C library

- `gcc` + `make`
- FFmpeg development libraries (libavformat, libavcodec, libswresample,
  libswscale, libavutil):

  ```sh
  # Debian / Ubuntu
  sudo apt install build-essential libavformat-dev libavcodec-dev \
      libswresample-dev libswscale-dev libavutil-dev
  # Fedora
  sudo dnf install gcc make ffmpeg-devel
  ```

### To run the assistant

- Python 3.10 – 3.12 (3.12 recommended; openwakeword is pinned `<0.5` because
  ≥0.5 requires tflite-runtime, which has no 3.12 wheels).
- [uv](https://docs.astral.sh/uv/) (recommended) or pip.
- PortAudio runtime for audio playback: `sudo apt install libportaudio2`.
- A local LLM server exposing an OpenAI-compatible API, e.g.:

  ```sh
  llama-server -m /path/to/model.gguf --port 8080
  ```

  Anything that answers `GET /v1/models` and `POST /v1/chat/completions` works
  (llama.cpp, ollama, LM Studio, vLLM, …).
- An IP camera with RTSP enabled. For Tapo cameras: create a **camera local
  account** (Tapo app → camera Settings → Advanced Settings → Camera Account)
  and use it in the RTSP URL — the cloud-account password does *not* work for
  RTSP. URL-encode special characters in the password (`@` → `%40`).

## Build

```sh
make          # produces ./librtsp_demuxer.so (gitignored build artifact)
make clean    # remove the artifact
```

## Python setup

```sh
cd python
uv sync       # creates .venv from uv.lock
# — or without uv:
python3 -m venv .venv
.venv/bin/pip install .
```

No manual model downloads are needed — on first run these are fetched
automatically into `python/models/` (gitignored):

- whisper `medium` weights (faster-whisper; change size with `WHISPER_MODEL`)
- `hand_landmarker.task` (MediaPipe)
- Piper voices `it_IT-paola-medium` + `en_US-lessac-medium`

Wake-word models ship inside the openwakeword wheel. Custom `.onnx` models can be
dropped into `python/models/` and selected with `WAKEWORD_MODEL` (custom models
take precedence over bundled ones).

Detections use a patience filter: a wake fires only after `WAKEWORD_PATIENCE`
consecutive 80 ms slots at/above `WAKEWORD_THRESHOLD` (plus a 4 s cooldown).
Measured on 10.7 h of real room audio with the custom Italian "jarvis" model
(threshold 0.5): patience 1 → ~2.4 false wakes/hr, 2 → ~0.8, 3 → ~0.35,
4 → ~0.09; recall on 130 held-out clips: ~99% (patience 1–2), ~86–90%
(patience 3), ~62–87% (patience 4). The default (3) trades a few percent of
recall for ~7x fewer false wakes; set `WAKEWORD_PATIENCE=1` for the old
single-slot behaviour.

## Configuration

Everything is configured via environment variables (defaults shown). Keep
secrets in `python/.env` (gitignored) or your shell — never in tracked files.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RTSP_URL` | — | `rtsp://USER:PASS@CAM_IP:554/stream1` (or pass as argv[1]) |
| `WAKEWORD_MODEL` | `jarvis` | Wake-word model: a substring of a bundled model (`alexa`, `hey_jarvis`, `hey_marvin`, `timer`, `weather`), or a custom `.onnx` in `python/models/`. Default `jarvis` = the custom Italian model; falls back to the bundled `hey_jarvis` if that file is missing |
| `WAKEWORD_THRESHOLD` | `0.5` | Detection confidence threshold (0–1); lower = more sensitive, more false positives |
| `WAKEWORD_PATIENCE` | `3` | Consecutive above-threshold 80 ms slots required before a wake fires; higher = fewer false wakes, slightly lower recall (`1` = old single-slot behaviour) |
| `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | *(auto)* | Model id to use. Auto-detect prefers a model the server reports as `loaded` (avoids triggering a load that can collide with the resident model on constrained VRAM/RAM); set explicitly to pin a specific model |
| `LLM_API_KEY` | *(empty)* | Bearer token, if your server requires one |
| `LLM_MAX_TOKENS` | `1024` | Ceiling on reply length, not a target — generation stops at the model's natural end, so short replies are unaffected |
| `LLM_TIMEOUT_S` | `300` | Request timeout (first call may load the model) |
| `LLM_DRY_RUN` | off | Print the LLM request instead of sending it |
| `LLM_HISTORY_TURNS` | `3` | Recent exchanges kept as conversation memory so follow-ups have context; `0` = stateless (hot-swappable via `assistant_config.json`) |
| `LLM_HISTORY_TTL_S` | `600` | Clear the memory after this many idle seconds (stale context won't leak into a new conversation; hot-swappable) |
| `LLM_ENABLE_THINKING` | `off` | Thinking channel for reasoning models (e.g. Qwen4): `off` = never think (fastest, good for commands); `on` = always think (best for complex questions); `auto` = decide per utterance (see below). Hot-swappable via `assistant_config.json` |
| `WHISPER_MODEL` | `medium` | `tiny` / `base` / `small` / `medium` — default tuned for Italian accuracy on CPU (~2.8 s per utterance) |
| `WHISPER_LANGUAGE` | `it` | language policy: `it` forces Italian (default — tuned for it, most reliable); any ISO code (`en`, `fr`, …) forces that language; `auto` / `detect` / `none` lets whisper detect it (weaker on short phrases) |
| `WHISPER_BEAM` | `5` | beam size (`1` = greedy: faster, less accurate) |
| `WHISPER_VAD_FILTER` | on | silero VAD inside whisper: drops silence, prevents hallucinated text on silent clips |
| `VAD_THRESHOLD` | `0.5` | silero speech probability threshold |
| `SILENCE_END_S` | `5.0` | stop capture after this much trailing silence |
| `MAX_CLIP_S` | `30.0` | hard cap on capture length |
| `PREROLL_S` / `MIN_CLIP_S` | `2.0` / `0.8` | pre-wake audio kept / min clip length |
| `NO_SPEECH_ABORT_S` / `FIXED_CAPTURE_S` | `8.0` / `6.0` | abort on silence after wake / fallback capture length |
| `TTS_ENABLED` | `1` | `0` disables spoken output |
| `TTS_TARGET` | `pc` | `pc` \| `camera` \| `both` — output for voice replies **and** the timer ringtone |
| `TTS_VOICE` | *(auto)* | `it`, `en`, or a full voice id like `it_IT-paola-medium` |
| `TIMERS_ENABLED` | `1` | `0` disables the skills system (no skills registered and no date line; model keeps the "I can't do that" honesty) |
| `TIMERS_MAX` | `8` | Max concurrent timers/alarms (1 s – 48 h each) |
| `TIMER_SOUND` | *(auto)* | Ringtone path for timer/alarm expiry; auto = first audio file in `python/ringtones/`, fallback = spoken announcement |
| `TIMER_RING_MAX_S` | `600` | Hard cap on ringtone duration — a forgotten ring stops itself after this many seconds (`0` = no cap) |
| `SEARXNG_URL` | `http://127.0.0.1:8888` | Base URL of the local searXNG instance used by the `web_search` skill (JSON API) |
| `VISION_ENABLED` | `1` | `0` disables the camera vision monitor entirely |
| `VISION_URL` | `http://192.168.1.50:8080/v1` | OpenAI-compatible VLM endpoint (your GPU server) |
| `VISION_MODEL` | `qwen2.5-vl-7b` | Vision model id on that server |
| `VISION_INTERVAL_S` | `2.0` | Scene-summary sampling interval |
| `VISION_MAX_AGE_S` | `30.0` | Summaries older than this are never injected into the LLM context |
| `VISION_MOTION_GATE` | `1` | Skip the VLM while the scene is unchanged (cheap thumbnail diff) |
| `VISION_MOTION_THRESHOLD` | `6.0` | Mean pixel difference (0–255) above which the scene counts as changed |
| `VISION_MAX_WIDTH` / `VISION_MAX_TOKENS` | `640` / `200` | Frame downscale width before upload / summary length ceiling (200 tokens leaves room for the 3–4 sentence description; lower it for terser replies) |
| `VISION_TIMEOUT_S` / `VISION_BACKOFF_S` | `25` / `30` | VLM request timeout / pause after a failure (warn once, then retry) |
| `VISION_FOCUS_TTL_S` | `90.0` | How long a `vision_focus` hint keeps steering background summaries |
| `HAND_STOP_HOLD_S` | `0.4` | How long a thumbs-up must be held (while ringing) to stop the ringtone |
| `CAMERA_IP` / `CAMERA_USER` | — | Camera IP and username (default `admin`); `probe_tapo.py` |
| `CAMERA_PASS` | — | Camera password; `probe_tapo.py`, and fallback cloud password for talkback |
| `TAPO_PASS` / `TAPO_PASS_CLOUD` | — | Talk playback (`TTS_TARGET=camera`): camera local account password and TP-Link cloud password (same values as `python/example.py`) |

### Runtime tuning (hot swap)

`python/assistant_config.json` overrides the env vars above and is re-read
whenever the file changes — edit it **while the assistant is running** to A/B
configurations without restarting:

```json
{
  "llm_enable_thinking": "auto",
  "llm_max_tokens": 1024,
  "llm_history_turns": 3,
  "llm_history_ttl_s": 600,
  "tts_strip_markdown": true
}
```

- `llm_enable_thinking` — `off`: never think (fastest for commands); `on`:
  always think (the model takes its time to reason — best for complex
  questions); `auto`: decide per utterance. Under `auto`, requests that look
  like explanation/analysis ("spiega perché…", "raccontami…", "why…", or
  utterances of 12+ words) get the thinking channel, while short commands
  ("che ore sono", "imposta un timer di 5 minuti") answer immediately.
- `llm_max_tokens` — reply-length ceiling per request (not a target).
- `llm_history_turns` — how many recent exchanges are kept as context for
  follow-ups ("e domattina?"); `0` makes the assistant stateless.
- `llm_history_ttl_s` — clear the memory after this many idle seconds.
- `tts_strip_markdown` — when `true` (default), markdown markup is removed
  from the spoken text so Piper doesn't read out asterisks and backticks;
  the printed reply keeps its formatting. Set `false` to speak it raw.

The file is git-ignored (like `.env`); unknown keys are ignored. Every request
logs its decision, e.g. `[llm] thinking: on (auto: complex request)`. Note
that thinking is deeper *reasoning* within the model's knowledge — it is not
web research.

## Skills (harness)

The LLM can *act* through registered **skills** (`python/skills.py`). The
whole registry is rendered into the system prompt automatically, so the model
always knows what it can do. When it decides an action is needed, it emits one
invocation line in its reply:

```
SKILL: {"name": "timer_set", "args": {"seconds": 600, "label": "pasta"}}
```

The assistant parses it, runs the skill, and speaks the **skill's result**
(Italian, no emoji) instead of the raw reply. The model may add one short
sentence before the line ("Subito, lo imposto."), but the prompt forbids it
from predicting or simulating skill results — what you hear always comes from
a real execution. `TOOL:` is accepted as an alias, and fenced JSON blocks,
bare `{"skill": …}` objects, and leaked native tool-call blocks
(`<function=name>…</function>`, `{{function_call=name(…)}}`, `{{name: {…}}`
for registered names) are parsed as fallbacks — the deployed model changes
formats between runs, so the parser covers every shape observed in the wild.

### Built-in skills

| Skill | Args | What it does |
| --- | --- | --- |
| `timer_set` | `seconds` or `minutes` (countdown), or `hour` (+ `minute`, `tomorrow`) for a specific time; optional `label` | Sets a timer — 1 s – 48 h; on expiry a ringtone plays, routed per `TTS_TARGET` like the voice |
| `alarm_set` | `hour` (+ `minute`, `tomorrow`, `repeat_daily`), optional `label` | Sets an alarm at a specific time; `repeat_daily` rings it every day at the same hour until cancelled |
| `timer_list` | — | Lists active timers and alarms by name with remaining time |
| `timer_cancel` | `label` (optional) | Cancels one timer or alarm by its label; omit it only when exactly one is active |
| `current_time` | — | Speaks the current local time and date ("Sono le 16 e 59, martedì 29 dicembre 2026"); the only way the model learns the hour |
| `web_search` | `query` (required), `category?`, `time_range?`, `max_results?` | Searches the local searXNG instance for news/research; the results are summarised by a follow-up LLM call, and the summary is spoken and kept in history |

Timers and alarms live in the assistant process (lost on restart), share the
`TIMERS_MAX` cap (default 8), and the worker polls for expiry every ~250 ms
even while idle — the ringtone never waits for a wake word. Timers and alarms
are identified by **label**, never by an internal number (the ids count up
forever and mean nothing): no spoken text carries one. On expiry the first
audio file in `python/ringtones/` (or `TIMER_SOUND`) plays **on the speakers
`TTS_TARGET` enables**, in background threads so a long file never blocks the
worker: on the PC via `pw-play`/`paplay`/`ffplay`, on the camera by streaming
the file straight through pytapo's Talk session (`python/tts.py`,
`play_camera_file` — no PCM round-trip); `both` rings simultaneously. If no
ringtone file is found the assistant falls back to announcing the event
through the normal TTS path ("Timer pasta scaduto — impostato 10 minuti fa."
/ "Sveglia risveglio — è ora!").

A ringing timer is **stoppable**: hold a steady thumbs-up toward the camera
(`HAND_STOP_HOLD_S`, default 0.4 s) and the ring cuts out on every speaker,
with a spoken "Va bene, ho fermato il suono." as confirmation. On the PC the
player subprocess is terminated; on the camera the Talk stream task is
cancelled (pytapo's documented stop path, which also releases the speaker).
As a backstop, `TIMER_RING_MAX_S` (default 600, `0` = off) stops a ring that
nobody heard about automatically.

### Time & date awareness

The model has no internal clock, so it cannot know the hour on its own. Two
pieces give it time awareness:

- **`current_time` skill** — when the user asks "che ore sono?", the model
  calls this skill and its result ("Sono le 16 e 59, martedì 29 dicembre
  2026.") is spoken verbatim. This is the only way the model learns the
  exact hour.
- **A date line in the system prompt** — `python/clock.py` injects a
  day-granularity "Today is Tuesday, December 29, 2026." line (English, to
  match the base prompt), so the model can answer date-only questions ("che
  giorno è?") and do date arithmetic ("quanto manca a Capodanno?") without a
  skill call. Day granularity is deliberate: a per-minute timestamp would
  change the system prompt on every request and bust the llama.cpp KV-cache
  prefix each time, while a day-stable line keeps the prefix cached all day.
  The exact clock time is fetched on demand through the skill instead.

Both follow the host's local timezone, so the assistant tells the time where
it actually is.

### Time-of-day timers & alarms

"Imposta un timer per le cinque del pomeriggio" works end to end: the model
converts the spoken time into `hour`/`minute` arguments and the *skill* does
the calendar math — the model only knows today's date (the prompt's date
line), not the hour, and there is no tool loop. `timers.resolve_target()`
picks the next occurrence — today's HH:MM if it is still ahead, tomorrow's
otherwise — and `tomorrow: true` forces tomorrow. The wait is therefore
always under 48 h, which is also the per-item cap (`MAX_DURATION_S`).

Daily alarms (`alarm_set` with `repeat_daily: true`) reschedule themselves
for the next day at ring time with wall-clock arithmetic, so they survive DST
changes and keep ringing until cancelled ("annulla la sveglia"). Timers and
alarms share one manager, one list and one cancel, and the same ringtone
machinery; only the spoken text differs — "Timer pasta impostato: suonerà
oggi alle 17." vs "Sveglia lavoro impostata: suonerà per la prima volta
domani alle 7, poi ogni giorno alla stessa ora."

### Web search (searXNG)

"Che news ci sono oggi?" works against a **local searXNG instance**
(`SEARXNG_URL`, default `http://127.0.0.1:8888`, JSON API): the `web_search`
skill queries it (`category=news` + `time_range=day` for freshness; the
model's natural phrasings like `today` or `last_week` are normalised onto
`day`/`week`/`month`/`year`). The raw digest is **not** read out — a follow-up
LLM call turns it into a short spoken answer in Italian that names the
sources and never reads URLs. The summary is what gets spoken *and* what
enters the conversation history, so follow-ups ("e per domani?") stay
grounded in the results. Failures stay honest: if searXNG is down, returns a
malformed response, or finds nothing, the assistant says so instead of
inventing news; if the summarisation call itself fails, a fixed fallback
message is spoken rather than raw result lists.

### Adding a skill

1. Create a module (e.g. `python/lights.py`) with a handler that returns
   `skills.SkillResult(text=…, ok=…)` and call `skills.register(skills.Skill(…))`
   at import time — `python/timers.py` is the complete example.
2. Import it from `main.py` next to `import timers`.
3. Done: the skill shows up in the prompt on the next request.

Conventions: arg types are `int` / `float` / `str` / `bool` and are coerced
leniently (the string `"1"` for an int id is fine); the `description` is what
tells the model *when* to use the skill, so write it for the model; one
invocation per turn; on failure return `SkillResult(ok=False)` with an honest
message — the model will relay it verbatim. `TIMERS_ENABLED=0` switches the
whole skill system off. Unit tests: `python/.venv/bin/python test_skills.py`.

## Camera vision

The assistant can *see* the room — without spying on it. A background monitor
(`python/vision.py`) taps the same RTSP frames the hand detector already
receives (no second connection), samples them every `VISION_INTERVAL_S`
(default 2 s), and asks a vision-language model on the LAN for a detailed
Italian description of the scene — 3–4 sentences covering how many people are
present and what they're doing, the main objects and furniture, and anything
noteworthy (someone entering or leaving, moved objects, pets, open
doors/windows).

**Privacy gate:** summaries are produced in the background, but they reach the
text LLM **only after the wake word fires** — the worker prepends the latest
fresh summary (`[Contesto telecamera — 12s fa] …`) to your utterance, and
only while it is ≤ `VISION_MAX_AGE_S` old (default 30 s). Nothing about the
room is ever sent to the LLM on its own; with `VISION_ENABLED=0` the monitor
never runs at all.

**Cost control:** a cheap 32×24 grayscale thumbnail diff (the motion gate)
skips the VLM entirely while the scene is unchanged — a static room costs
nothing after the first summary. Frames are downscaled to 640 px-wide JPEGs
before upload; on VLM failure the monitor warns once, backs off for
`VISION_BACKOFF_S`, and never blocks the main loop.

**Focus steering:** the assistant can call the `vision_focus` skill to say
*what* to look for ("il telefono sul tavolino"). The monitor forces one
re-sample even when the scene is static, appends the hint to the VLM prompt
(`Focus della conversazione: «…»`), and keeps it active for
`VISION_FOCUS_TTL_S` (default 90 s) so later background summaries stay
on-topic. The skill waits for that focused summary and hands it to the model
as follow-up material, so the user gets an answer about the thing they asked
about — not a bland description of unimportant things.

The VLM endpoint is any OpenAI-compatible server with image support — by
default `http://192.168.1.50:8080/v1`, a llama.cpp router on your GPU server
serving `qwen2.5-vl-7b` (a `[qwen2.5-vl-7b]` preset with `model` + `mmproj`
in its `config.ini`). Frames travel over the LAN to your own hardware;
nothing else leaves the machine.

Unit tests (offline, synthetic frames + fake VLM):
`python/.venv/bin/python test_vision.py`.

## Run

```sh
cd python
RTSP_URL="rtsp://USER:PASS@CAM_IP:554/stream1" \
LLM_MODEL=your-model-id \
.venv/bin/python main.py
# or: .venv/bin/python main.py "rtsp://USER:PASS@CAM_IP:554/stream1"
```

Say the wake word (**"jarvis"** by default — change with `WAKEWORD_MODEL`), then
speak (up to 30 s; it stops after 5 s of silence).
The transcript and the LLM reply are printed, and the reply is spoken aloud.

Quick TTS smoke test (no camera required):

```sh
python/say "Ciao, come stai?"
```

## Testing transcription quality

Record a clip straight from the camera mic (credentials are read from
`python/.env`, nothing to type):

```sh
cd python
./record_clip.sh timer_pasta 12        # saves .scratch/timer_pasta.wav
```

Score it against what you actually said — compares the old pipeline config
(`base` model, language auto-detect, greedy) with the new one (`small`,
forced Italian, beam 5, Italian prompt, silence VAD):

```sh
.venv/bin/python ab_transcribe.py .scratch/timer_pasta.wav \
    --expect "imposta un timer di dieci minuti"
```

For a batch of clips, write a manifest (`name|expected phrase`, one per line,
`#` comments allowed) and run:

```sh
.venv/bin/python score_clips.py my_manifest.txt
```

It prints a per-clip table (language, word recall old vs new, decode time)
plus the mean word recall of the new config.

## Notes & troubleshooting

- The `onnxruntime` telemetry warning at startup is harmless.
- If the LLM server lists several models, always set `LLM_MODEL` explicitly —
  auto-detect takes the first entry, which may be unloaded/wrong.

- Camera talkback (`TTS_TARGET=camera`) writes a temporary MP3 and streams it
  through pytapo's Talk session (verified on the Tapo TC70). It needs the
  `ffmpeg` CLI on PATH and cleans up its temp files after each reply.
- `python/.env` is loaded by `say.py` and `tts.py`, but **not** by `main.py` —
  export `RTSP_URL` / `LLM_MODEL` in your shell (or source the file), or start
  `main.py` from a wrapper that does. Camera credentials for talkback are read
  from `.env` automatically.
