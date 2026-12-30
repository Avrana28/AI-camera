# PLAN — Voice assistant working doc

**Branch:** `vision` (from `31d01cf` on `online-search` — the web search
skill; `main` = `c20f245`). The earlier `transcription-fix` work (§§1–10) was
merged into main by the user.
**Current goal (§16):** camera vision monitor — sample the RTSP frames every
~2 s, ask a VLM on the LAN (Qwen2.5-VL on the gpu-server) for a detailed
scene summary (3–4 sentences), and inject it into the assistant's context
**only after the wake word** so the room is never monitored on its own.

**Working tree:** dirty — §16 work complete (new `python/vision.py` +
`python/test_vision.py`, `python/main.py` wiring, docs). Unit suites: 73
vision checks + 162 skills checks pass. Server side: VLM weights + preset in
place; the first live check passed on Vulkan but then **froze the box** (host
RAM exhaustion — see §16 "Incident & ROCm rebuild"); llama.cpp was rebuilt with
the ROCm backend (gfx1030) on the gpu-server and the **real camera-frame check
passed on the live service** (13.2 s, correct Italian summary, no freeze).
Commit awaits explicit user OK.

---

## Diagnosis (confirmed)

| # | Symptom | Cause | Evidence |
|---|---------|-------|----------|
| 1 | Wrong language | Auto-detect on short, noisy mic clips; no language pinned, no bias | Reproduced on self-test clip: legacy `base`+auto guessed **`nn`** (Norwegian, p=0.66) and output **empty text**; new `small`+`it`+prompt forces `it` (p=1.00) |
| 2 | ~2/3 of words | `beam_size=1` greedy decoding + weak `base` model for Italian | Code read; faster-whisper 1.2.1 API verified |
| 3 | Possible truncation | `MAX_CLIP_S=20` hard-coded; `SILENCE_END_S=5` cuts on mid-sentence pauses | Code read; now env-configurable, cap 30 s |
| 4 | Fidelity ceiling | **Camera audio is `pcm_alaw` @ 8 kHz mono, 64 kbps** (telephony quality). Resampling to 16 kHz adds no information | ffprobe on stream1 with RTSP creds — verified. Hardware limit, not fixable in code. **BUT codec-degradation test (2026-12-29): clean phrase pushed through 16k→8k-A-law→16k still scores 100% word recall on both configs** — the codec alone does not cause word misses. The user's misses must come from mic distance/noise/reverb (what the real-voice clips will measure), not the codec |

Audio path itself is sound: C demuxer (`src/rtsp_demuxer.c`) decodes into a
5 s ring buffer (16 kHz mono S16); ring only overflows if the main loop stalls
>5 s (MediaPipe stalls ~100 ms) → no systematic drops.

## Changes applied (all done)

### 1. `python/main.py` — STT quality
- `WHISPER_MODEL` default `base` → **`small`** (round 14), then → **`medium`**
  (round 24 — see §10; env override kept).
- New `WHISPER_LANGUAGE` (default **`it`**; `auto`/`detect`/`none`/empty =
  auto-detect) → passed as `language=`. Kills misdetection for the common case.
- New `WHISPER_BEAM` (default **5**) → `beam_size=`.
- New `WHISPER_INITIAL_PROMPT` = `"Ciao! Come posso aiutarti oggi?"`, passed
  only when language == `it` (biases vocabulary/punctuation).
- New `WHISPER_VAD_FILTER` (default **on**) → `vad_filter=`: silero VAD inside
  faster-whisper strips silence. Found via degradation test (2026-12-29):
  without it, a 2 s silent clip hallucinated *"Sottotitoli a cura di QTSS"*
  (classic whisper subtitle hallucination) and the worker would send that
  garbage to the LLM. With it: silence → empty text; all real clips (clean,
  codec-degraded, 5 dB noise, reverb) keep 100% recall; a 0.86 s short command
  ("che ore sono") transcribes intact. Verified on production `WhisperSTT`.
  **Round-19 fix**: the truthy set was `("1","true","yes")`, but the README env
  table shows the default as `on` — so `WHISPER_VAD_FILTER=on` silently *disabled*
  VAD (re-introducing the hallucination). Added `"on"` to the truthy tuple;
  verified `1/true/yes/on`→True and `0/false/no/off/garbage`→False.
- `transcribe()` also sets `condition_on_previous_text=False`; keeps
  `compute_type=int8`.

### 2. `python/main.py` — capture knobs (env-configurable, defaults unchanged
except `MAX_CLIP_S` 20 → **30**)
`PREROLL_S` (2.0), `SILENCE_END_S` (5.0), `MAX_CLIP_S` (30.0), `MIN_CLIP_S`
(0.8), `NO_SPEECH_ABORT_S` (8.0), `FIXED_CAPTURE_S` (6.0).

### 3. Tooling
- `python/test_pipeline.py`: new `--save-wav PATH` — dumps the recorded camera
  audio (16 kHz mono int16) to a WAV for offline tests. Verified working.
- `python/ab_transcribe.py` (new): loads a 16 kHz WAV, runs **LEGACY**
  (`base`, beam 1, auto lang, no prompt) vs **NEW** (`small`, beam 5, `it`,
  prompt), prints detected lang+prob, decode time, and text for each.
  Optional `--expect "phrase said"` scores **word recall** per config
  (accent-folded: `è`==`e`, punctuation ignored) — use it when scoring the
  user's recorded lines. Usage:
  `.venv/bin/python ab_transcribe.py clip.wav --expect "metti un timer..."`.
  Verified working (recall 100% on clean phrase after accent fold).
- `python/record_clip.sh` (new): one-command recorder — `./record_clip.sh NAME
  [SECONDS]` builds the RTSP URL from `.env` (nothing typed/printed) and saves
  `.scratch/NAME.wav` via `test_pipeline.py --save-wav`. Smoke-tested.
- `python/score_clips.py` (new): batch A/B scorer — reads a manifest of
  `name|expected phrase` lines, runs both configs over every `.scratch/NAME.wav`,
  prints a summary table (lang, word recall, decode time) + mean recall.
  Verified on existing clips (100% on clean phrase, missing clips skipped).
  **Round-16 fix**: its NEW config now passes `vad_filter=True` to match
  production `main.py` and `ab_transcribe.py` (it had been omitting vad, so the
  batch scorer under-tested the real config on clips with pauses/silence).
  Re-verified: clean phrase 100%, silence clip → empty (decode 0.0 s).

### 4. Docs
- `README.md`: capture bullet (30 s cap, `MAX_CLIP_S`), STT bullet (`small`,
  forced Italian, beam search), dependency line, env table (new rows:
  `WHISPER_LANGUAGE`, `WHISPER_BEAM`, `SILENCE_END_S`, `MAX_CLIP_S`,
  `PREROLL_S`/`MIN_CLIP_S`, `NO_SPEECH_ABORT_S`/`FIXED_CAPTURE_S`,
  `WHISPER_VAD_FILTER`; `WHISPER_MODEL` default → `small`).
- `README.md` (round 15): new **"Testing transcription quality"** section —
  self-serve workflow for the user (`record_clip.sh NAME [SECONDS]` →
  `ab_transcribe.py --expect` / `score_clips.py manifest`), so they can score
  real-voice clips without asking. Also fixed a stale "up to 20 s" capture
  line → 30 s (matches `MAX_CLIP_S` default).

### 5. Credential redaction (safety)
- `main.py`: new `_redact_url()` — the "Connected:" log and connect-error
  message now print `rtsp://***:***@host:554/stream1` instead of the real
  user:pass.
- `test_pipeline.py`: same redaction on the `FAIL: connect:` message.

### 6. Honest-capability system prompt (2026-12-29)
- Live LLM smoke test (one request to the LIVE :8080 server) exposed a real
  problem: asked to set a pasta timer, the model replied *"Timer impostato:
  dieci minuti per la pasta. Ti avviso quando scade."* — a **false
  confirmation**; no timer/device action exists in this codebase.
- `ASSISTANT_SYSTEM_PROMPT` now states the assistant can chat/answer but
  **cannot** control devices or set real timers, and must never claim actions
  it cannot perform. Re-tested: honest reply (*"Purtroppo non posso impostare
  timer…"*) with a suggestion to use the phone. Verified.
- **Feature gap (needs user decision):** actual timer execution (intent →
  schedule → speak announcement at expiry via Piper/Talk) is NOT implemented.
  User mentioned wanting the assistant to handle "timers and things" — if
  they want real timers, this is the next feature to build.
  **User decision (2026-12-29): not yet** — asked for a timer three times in
  the live test; the honest-capability prompt correctly declines each time.
  Revisit when they want it.
- **Timer feature design sketch** (⚠️ **superseded by §11** — built as an
  LLM-NLU skills harness instead of regex parsing; kept for history):
  1. After transcription, `timer_parse(text)` regex/keyword match (it+en):
     "timer", "ricorda/ricordami", "avvisami", "fra X minut/i/ore",
     "X minuti".
  2. On match: schedule via a small scheduler thread (heapq of
     (deadline, message)); support multiple concurrent timers.
  3. On expiry: `tts.speak("Il timer di X minuti è scaduto",
     target=TTS_TARGET)` (camera speaker or PC per existing config).
  4. Update `ASSISTANT_SYSTEM_PROMPT`: assistant CAN set timers (system
     executes them) — keeps confirmations honest.
  5. Limits: timers live in the main.py process only (lost on restart); cap
     at ~8; optional: persist to JSON + re-arm on startup.
  6. Gate behind `TIMERS_ENABLED=1` env flag (default off) until user
     confirms.

### 7. Short-term conversation memory (2026-12-29, round 21)
- Gap found: `build_llm_request` sent only system prompt + current utterance —
  fully stateless, so follow-ups ("Che ore sono?" → "E domattina?") lost
  context. Not "Alexa-style".
- Added bounded sliding-window memory in `_assistant_worker`: keeps the last
  `LLM_HISTORY_TURNS` exchanges (2 messages each, default **3**) as
  `user`/`assistant` history, passed between system prompt and the new user
  turn. `LLM_HISTORY_TTL_S` (default **600**) clears memory after idle so
  stale context doesn't leak into a later unrelated conversation.
  `LLM_HISTORY_TURNS=0` → stateless (exact old behavior, verified).
- History only appended on a **successful** non-dry-run reply; failed requests
  leave memory untouched. Empty transcripts still skipped (nothing appended).
- **Verified live**: turn 1 "Mi chiamo Marco e il mio gatto si chiama Fuffi."
  → turn 2 "Come mi chiamo e come si chiama il mio gatto?" → *"Ti chiami Marco
  e il tuo gatto si chiama Fuffi. Me l'hai appena detto!"* — memory works
  against the real LLM. Payload shape unit-checked (stateless & history).
- README env table: two new rows (`LLM_HISTORY_TURNS`, `LLM_HISTORY_TTL_S`).

### 8. LLM model detection, thinking policy, hot-swap config (round 22)
- `_detect_llm_model()` now prefers a model the server reports as already
  `loaded` (status.value) instead of blindly taking `data[0]`: requesting an
  unloaded model can trigger a load that collides with the resident one on
  VRAM-constrained machines (a Qwen3.8-27B auto-load previously crashed the
  box; Qwen4-35B stays resident at ~23.6/24 GB). Logs `[llm] using model: …`.
- Thinking policy: `LLM_ENABLE_THINKING` (`off` default / `on` / `auto`),
  sent as `chat_template_kwargs={"enable_thinking": …}` (Qwen-style templates
  honour it; others ignore it). `auto` thinks only for complex requests
  (`_COMPLEX_REQUEST_RE`: "spiega/raccontami/why/how does…" style) or
  utterances of ≥12 words; quick commands answer immediately. Every request
  logs `[llm] thinking: on|off (reason)`.
- `ask_llm()` handles empty replies: warns with `finish_reason` +
  `reasoning_content` length (thinking ate the token budget) instead of
  silently printing nothing.
- `LLM_MAX_TOKENS` default 512 → **1024** (ceiling, not target — generation
  stops at the model's natural end).
- **Hot-swappable runtime config**: `python/assistant_config.json` (git-
  ignored) overrides env defaults and is re-read on mtime change — edit it
  *while the assistant runs*. Keys: `llm_enable_thinking`, `llm_max_tokens`,
  `llm_history_turns`, `llm_history_ttl_s`, `tts_strip_markdown`. Typed
  getters (`_cfg_int/_cfg_float/_cfg_bool`) fall back to env defaults on bad
  values. `ConvHistory` trims on access (not deque maxlen) so turn-count
  changes apply on the next utterance without a restart.
- `_strip_markdown()` (+ `tts_strip_markdown`, default on): markdown removed
  from the *spoken* text only (printed reply keeps formatting), so Piper
  doesn't read out asterisks/backticks.

### 9. TTS playback routing fix (round 23, user-confirmed)
- **Regression**: after sounddevice-first playback landed, PC/headphone TTS
  went silent. Root cause: PortAudio's ALSA backend opens the raw *hardware*
  default device; the user's Bluetooth headphones live on a PipeWire sink —
  audio played into the void, no error raised, so no fallback ever ran.
- **Fix** (`tts.py` `play_pc`): order is now `pw-play`/`paplay` (PipeWire-
  native, honours the real default sink incl. BT) → sounddevice with rate
  negotiation (`_playback_rates`: device-native rate first, then common
  rates; `_resample_linear` for the 22.05 kHz Piper voices) → ffplay last.
  Old `_play_fallback` split into `_play_via_players(...) -> bool` and
  `_play_via_sounddevice(...) -> bool`; players checked by exit code.
- **Verified**: order-logic tests (`.scratch/test_tts_order.py`), real player
  smoke test, and the user confirmed audio in the headphones.
- **Camera TTS confirmed end-to-end** (user): mic → STT → LLM → camera
  speaker via pytapo `Talk.play` (`[tts] played on camera speaker`). Network
  streamed, so no sink-routing issue. Prereqs checked: pytapo import, .env
  keys, camera reachable.
- Emoji side-note: Piper synthesizes 😊 into real audio (~+1.6 s per emoji,
  not silence) — ruled out as a cause. Optional cleanup: strip emoji from
  spoken text.

### 10. STT default → medium + latency readout (round 24, user-confirmed)
- `WHISPER_MODEL` default `small` → **`medium`** (weights already present,
  1.5 GB verified). Rationale: 22-clip benchmark medium **81%** vs small
  **67%** overall word recall; user's live test: clean Italian transcripts
  ("Puoi impostare un timer di 15 minuti?" verbatim), steady-state **stt
  2.7–2.9 s** / **turnaround ~3.3 s** on CPU int8 — acceptable, no GPU
  offload needed (parked: the RX 6700 box could host whisper via Vulkan/
  ROCm later if latency ever matters).
- First utterance after model load costs ~10 s (cold-start graph init);
  subsequent ones ~2.8 s. User declined a warm-up pass.
- Transcript line now reports STT latency separately:
  `📝 Transcript (8.3s audio, stt 2.8s, lang=it): …`.
- The `CUDAExecutionProvider not available` warning at startup is expected
  (CPU int8 fallback; AMD GPU has no CUDA). Harmless.
- README: `WHISPER_MODEL` default → `medium` (bullet, models section, env
  table).

### 11. Skills harness + real timers (round 25, branch `timers`)

User directive (2026-12-29): make real timers work, and build a generic
skills harness so the LLM knows what it can do. **This supersedes the §6
regex sketch**: instead of parsing Italian transcriptions with regexes, the
**LLM itself is the NLU layer** — more generic (any language/phrasing, no
per-feature regex maintenance) and it converts spoken durations to numbers
itself.

**Design:**
- `python/skills.py` — the harness: `Skill(name, description, args, handler)`
  / `SkillResult(text, ok, data)` (`text` is what the user hears); thread-safe
  registry; `render_prompt()` renders the registry into the system prompt as a
  **static** section (no live state → preserves the llama.cpp KV-cache prefix);
  `parse_skill_call()`; `validate_args()` (lenient coercion: `"1"`→int,
  `"sì"`→bool, …); `execute()` never raises — unknown skill / bad args /
  handler exception → honest `SkillResult(ok=False)` Italian text.
- Protocol: the model emits **one** `SKILL: {"name": …, "args": {…}}` line
  (own line; `TOOL:` alias; fenced-json, bare-object, and leaked-native-
  tool-call `<function=name>…</function>` fallbacks; single quotes + trailing
  commas tolerated). First match per turn only. The skill's `text` is spoken;
  the model may add one short sentence before the line.
- Prompt rules, iterated against observed live model failures: reply in the
  user's language (Italian by default); **never write/predict/simulate skill
  results**; **never claim success without a real skill call returning
  success**; **never answer live state from memory — call the skill**; convert
  spoken durations to numbers; never invent names/args; no skill for chat.
- `python/timers.py` — reference skill module: `timer_set(seconds?/minutes?,
  label?)`, `timer_list()`, `timer_cancel(id)`; heapq `TimerManager`; Italian
  result texts, no emoji; 1 s – 24 h per timer, `TIMERS_MAX` concurrent (default
  8); in-process only (lost on restart — same as the §6 sketch).
- `main.py` wiring: `build_system_prompt()` = base prompt + skills section;
  skill dispatch after `ask_llm` (speak `result.text`, store it in history);
  worker loop polls `timers.poll_due()` every ~250 ms
  (`clip_q.get(timeout=0.25)`) and announces expiry via `_announce()` through
  the normal TTS path (`TTS_TARGET`; `speaking` event suppresses wake
  re-trigger).
- `TIMERS_ENABLED` default **ON** (user asked for working timers; `0` disables
  the whole skill system → the model keeps the old honest "I can't do that").

**Live-test iterations** (4-turn Italian script via the real `ask_llm` path,
`.scratch/live_skill_test.py` — not committed):
1. Model leaked native tool-call syntax (`<function=timer_list=…>`, Qwen
   template) → added the `_TOOL_CALL_RE`/`_PARAM_RE` fallback parser.
2. Model hallucinated timer state from history ("9 minuti e 43 secondi" —
   fabricated, never called `timer_list`) → added the "never answer live state
   from memory" rule.
3. Model simulated a result inside its reply / claimed "Ho cancellato" without
   calling anything → added the anti-fabrication rules above; sharpened the
   `timer_cancel` description ("call THIS directly … do not just list").
4. Final run: **ALL TURNS OK** — correct skills, correct args (string `"1"`
   coerced to int; id inferred from history), Italian, honest results. The
   tool-call leak recurs in ~2 of 3 runs; the fallback catches it silently
   (known limitation; long-term alternative — switch the template to tools —
   parked).

**Verification:** `python/test_skills.py` — **38 checks, all pass** (parse
variants incl. 3 tool-call forms + junk rejection, coercion, dispatch error
paths, `TimerManager` with a real 1.1 s expiry + cap + cancel,
`fmt_duration`, prompt rendering). Secret scan clean; `py_compile` OK on all
touched files.

**Files (commit pending user OK, branch `timers`):**

| file | change |
|------|--------|
| `python/skills.py` | new: skills harness — registry, prompt rendering, invocation parser, validator, dispatcher |
| `python/timers.py` | new: timer skills + heapq scheduler + Italian announcement texts |
| `python/test_skills.py` | new: 38 offline checks |
| `python/main.py` | skills prompt in the system prompt; skill dispatch after `ask_llm`; timer polling + `_announce()` in the worker; `TIMERS_ENABLED`/`TIMERS_MAX` env |
| `README.md` | "Skills (harness)" section; env-table rows (`TIMERS_ENABLED`, `TIMERS_MAX`); Features + layout entries |

Suggested commit message:
```
Voice assistant: skills harness + real timers

- python/skills.py: generic skills harness — Skill/SkillResult, thread-safe
  registry auto-rendered into the system prompt (static section, KV-cache
  friendly), SKILL-line invocation protocol with lenient fallbacks (TOOL
  alias, fenced JSON, bare objects, leaked native tool-call blocks), arg
  coercion/validation, never-raising dispatcher with honest Italian failures.
- python/timers.py: reference skill module — timer_set/timer_list/
  timer_cancel, heapq scheduler, 1 s-24 h, TIMERS_MAX cap, in-process;
  Italian spoken texts.
- main.py: system prompt includes the rendered skill registry; replies with
  a SKILL call execute the skill and speak its result (stored in history);
  worker polls due timers every ~250 ms and announces expiry via TTS
  (TTS_TARGET, speaking-event guarded). TIMERS_ENABLED (default on) gates
  the whole skill system; TIMERS_MAX (default 8).
- test_skills.py: 38 offline checks (parsing, coercion, dispatch, manager,
  prompt) — all pass; live 4-turn Italian protocol test all-OK.
- README: Skills section, env rows, Features/layout entries.
```

### 12. Timer ringtone + label-based timers (round 26, branch `timers`)

User directive (2026-12-29): *"I put an mp3 file there to play at the end of
the timer; other than that I wouldn't put a number in the timer tag since they
do not reset after they end, they just count up."*

Two changes, one rationale — the user never sees timer ids (they count up
forever across sessions), so numbers in spoken text are noise:

- **Ringtone on expiry** (`main.py`): `_resolve_ringtone()` — `TIMER_SOUND`
  (explicit path, must be a file) wins, else the first audio file (sorted) in
  `python/ringtones/` (`.mp3 .wav .ogg .flac`); `None` when neither exists.
  `_play_ringtone()` runs the first working desktop player (`pw-play` →
  `paplay` → `ffplay -nodisp -autoexit`, same order as `tts.play_pc` —
  PipeWire/Pulse honours the real default sink incl. Bluetooth) in a
  **daemon thread**: the sample MP3 is 58 s long and must never block the
  worker's ~250 ms polling loop. Player failures are warned per-player, then
  the next is tried. No ringtone file → fallback to the spoken
  `announce_text` via the normal TTS path (`_announce`, unchanged).
  Terminal line on expiry: `⏰ Timer 'pasta' scaduto (10 minuti) — 🔔 file.mp3`.
- **No numbers, cancel by label** (`timers.py`): every spoken text drops
  `#N` — set ("Timer pasta impostato: scade tra 10 minuti."), list
  ("Timer attivi: pasta (tra 9 minuti)."), expiry fallback ("Timer pasta
  scaduto — impostato 10 minuti fa."). `timer_cancel` switches from required
  `id` to **optional `label`**: `cancel_label()` matches case-insensitively
  (exact first, then substring either direction; most recent wins among
  several), and on failure lists the active labels so the model can recover
  in a follow-up turn. With no label: single active timer → cancel it;
  several → ask which (ok=False, lists names); none → "Nessun timer attivo."
  Internal `cancel(id)` kept for the single-active fallback and tests.
  `render_prompt()` is fully dynamic, so the updated skill descriptions
  (label, no visible numbers, ringtone on expiry) reach the prompt with no
  `skills.py` change.
- User's placeholder ringtone: `python/ringtones/file_example_MP3_1MG.mp3`
  (1 MB, 58 s, 44.1 kHz VBR joint stereo) — committed as the default until
  the user swaps in a real one (user's file, user's call).
- Tests: `test_skills.py` updated for label semantics — cancel-by-label
  cases (case-insensitive, substring/newest-wins, unknown → lists actives),
  single-active fallback, and `#`-absence assertions on all spoken texts;
  plus `test_ring_routing` (players monkeypatched, still offline): ring
  follows `TTS_TARGET` pc/camera/both, camera-without-TTS declines honestly.
  **52 checks, all pass.** `py_compile` OK on all files; resolver
  smoke-tested (auto / bad override → None / empty → auto).
- **Follow-up — ringtone routing** (user: *"the speaker for the ringtone is
  not the camera, why?"*): the first pass scoped the ring to the PC because
  the desktop players take a file while `play_camera` took PCM.  Now the
  ringtone follows `TTS_TARGET` like the voice: `tts.play_camera_file(path)`
  streams any ffmpeg-readable file straight to the camera speaker (pytapo
  Talk decodes to 8 kHz A-law — no PCM round-trip), extracted from
  `play_camera` as `_stream_media_to_camera()` (same credential/Talk/async
  machinery, behaviour unchanged for the voice path); `main._ring_on_targets`
  dispatches pc/camera/both — **both rings simultaneously** (an alert, not a
  message: no reason to ring twice in sequence) — each target in its own
  daemon thread.  `tts=None` (`TTS_ENABLED=0`) → camera target unavailable,
  the spoken fallback stays silent too (honest, by design).  Terminal line
  now shows the target: `🔔 file.mp3 [camera]`.
- **Follow-up — ringtone stop** (user: *"And we need a way to stop it after I
  hear it"* → chose a **thumbs-up via the existing hand detection** over
  voice/keypress, and a **600 s cap**): a ring is now a stoppable session.
  - `_RingSession` (`main.py`): one playback per speaker target, with a
    `stopped` event and an abort callable attached once playback starts
    (`attach_cancel` fires immediately if already stopped — race-safe).
    Registry (`_new_ring_session`/`_end_ring_session`/`_ring_active`/
    `_ring_stop_all`) tracks live rings; a `threading.Timer` cap
    (`TIMER_RING_MAX_S`, default 600, `0` = off) auto-stops forgotten rings.
  - PC route: `_play_ringtone` switches `subprocess.run` → `Popen` and
    attaches `proc.terminate`; a stop is never mistaken for a player failure
    that would fall through to the next player.
  - Camera route: `tts._stream_media_to_camera`/`play_camera_file` accept
    `register_cancel` — `asyncio.run` replaced by a manual loop so another
    thread can `task.cancel()` the Talk stream; pytapo's documented stop path
    (its `finally` terminates FFmpeg: terminate → 3 s → kill, speaker
    released).  Cancelling early returns False and prints a neutral line —
    the caller suppresses the "did not play" warning when `stopped` is set.
  - Gesture: `_is_thumbs_up(hand)` classifies the 21 MediaPipe landmarks —
    fist (each finger tip closer to the wrist than its PIP, rotation-
    invariant) + thumb extended away from the palm (tip ≥ 0.7 × palm from
    the middle MCP) + pointing up in image space.  The main loop gates on
    `_ring_active()` (no accidental stops in normal use), requires a steady
    hold (`HAND_STOP_HOLD_S`, default 0.4 s, filters passing movements),
    then `_ring_stop_all()` + spoken confirmation
    ("Va bene, ho fermato il suono.") via `_announce` in a daemon thread.
  - Tests: `test_ring_stop` — stop-before-attach fires on attach, stop
    without/failing cancel is safe, `_ring_stop_all` + registry lifecycle,
    cap auto-stop (monkeypatched 0.3 s), and synthetic thumbs-up geometry
    (up / open hand / folded thumb / thumbs-down / degenerate palm).
    **65 checks, all pass.**

**Files (commit pending user OK, branch `timers`):**

| file | change |
|------|--------|
| `python/main.py` | ringtone resolution + background playback (`TIMER_SOUND`, `python/ringtones/`), `_ring_on_targets` dispatches pc/camera/both per `TTS_TARGET`, expiry prefers ringtone over spoken fallback; stoppable rings (`_RingSession` registry, `TIMER_RING_MAX_S` cap, Popen+terminate on PC) + thumbs-up gesture stop (`_is_thumbs_up`, `HAND_STOP_HOLD_S`); `shutil`/`subprocess`/`math`/`typing` imports |
| `python/tts.py` | `_stream_media_to_camera()` extracted from `play_camera` (shared credential/Talk/async core); new `play_camera_file(path)` — pre-recorded file straight to the camera speaker; both accept `register_cancel` (manual event loop → cross-thread `task.cancel()` stops the Talk stream) |
| `python/timers.py` | no `#N` in any spoken text; `cancel_label()`; `timer_cancel` arg `id`→optional `label` with single-active fallback; skill descriptions updated |
| `python/test_skills.py` | label-based cancel tests + no-number assertions + ring routing tests + ring-stop tests (sessions, cap, gesture geometry) (65 checks) |
| `python/ringtones/file_example_MP3_1MG.mp3` | user's placeholder ringtone (default until replaced) |
| `README.md` | ringtone behaviour in Skills section + env rows `TIMER_SOUND`/`TTS_TARGET`/`TIMER_RING_MAX_S`/`HAND_STOP_HOLD_S` + layout row `python/ringtones/` |

Suggested commit message (replaces the §11 draft — same branch, one commit):
```
Voice assistant: skills harness + real timers with ringtone expiry

- python/skills.py: generic skills harness — Skill/SkillResult, thread-safe
  registry auto-rendered into the system prompt (static section, KV-cache
  friendly), SKILL-line invocation protocol with lenient fallbacks (TOOL
  alias, fenced JSON, bare objects, leaked native tool-call blocks), arg
  coercion/validation, never-raising dispatcher with honest Italian failures.
- python/timers.py: reference skill module — timer_set/timer_list/
  timer_cancel (cancel by label; ids stay internal — they count up forever
  and never appear in spoken text), heapq scheduler, 1 s-24 h, TIMERS_MAX
  cap, in-process; Italian spoken texts.
- python/ringtones/: timer-expiry ringtone routed like the voice via
  TTS_TARGET — pc: pw-play/paplay/ffplay; camera: the file is streamed
  straight through pytapo Talk (no PCM round-trip); both: simultaneous.
  Background threads so long files never block polling; TIMER_SOUND
  overrides, spoken announcement is the no-file fallback.  Rings are
  stoppable: a steady thumbs-up to the camera cancels them on every
  speaker (Popen.terminate on PC, Talk task cancel on camera), and
  TIMER_RING_MAX_S (default 600 s) stops forgotten rings automatically.
- python/tts.py: play_camera_file() + _stream_media_to_camera() refactor
  (shared credential/Talk/async core; voice path behaviour unchanged);
  register_cancel hook lets the ringtone be stopped mid-stream.
- main.py: system prompt includes the rendered skill registry; replies with
  a SKILL call execute the skill and speak its result (stored in history);
  worker polls due timers every ~250 ms and rings/plays on expiry.
  TIMERS_ENABLED (default on) gates the whole skill system; TIMERS_MAX
  (default 8); TIMER_SOUND optional.
- test_skills.py: 65 offline checks (parsing, coercion, dispatch, manager,
  label cancel, prompt, ring routing, ring stop) — all pass; live 4-turn
  Italian protocol test all-OK.
- README: Skills section, env rows, Features/layout entries.
```

### 13. Time & date awareness (round 27, branch `time-skill`)

User directive (2026-12-29): *"We should now be in the time-skill branch, I
want it to respond to time sensitive questions so it has to be able to query
time and date."*

The model has no internal clock — "che ore sono?" would otherwise be a
hallucination (or an honest "non lo so"). Two complementary pieces, chosen
after reading the dispatch flow (the model emits a `SKILL:` line → the skill
runs → **the result is spoken verbatim**, there is no tool loop):

- **`current_time` skill** (`python/clock.py`, new module): the model calls it
  for any "che ore sono?" question; the result is one spoken-Italian sentence.
  `fmt_time_it` handles the special cases — mezzanotte/mezzogiorno, "È l'una"
  for one o'clock, "in punto" on the hour — and uses digits (not words), the
  style of `timers.fmt_duration` that Piper reads naturally; `fmt_date_it`
  gives "martedì 29 dicembre 2026". Together: "Sono le 16 e 59, martedì 29
  dicembre 2026.". It also returns structured `data` (`hour`/`minute`/`iso`)
  for future skills. Both follow the host timezone (Europe/Rome), so the
  assistant tells the time where it actually is.
- **Day-granularity date line in the system prompt** (`clock.prompt_date_line`,
  wired into `main.build_system_prompt` between the base prompt and the skills
  section): "Today is Tuesday, December 29, 2026." (English, to match the base
  prompt). This lets the model answer date-only questions ("che giorno è?")
  and date arithmetic ("quanto manca a Capodanno?") **without a skill call**.
  Day granularity is deliberate: llama.cpp caches the prompt prefix (KV cache),
  so a per-minute timestamp would change the system prompt on every request and
  bust the cache each time, while a day-stable line keeps the prefix cached all
  day. The exact clock time is fetched on demand through the skill instead —
  that is the only place the hour ever appears.
- `skills.render_prompt()` live-state rule extended to name the clock: "Never
  answer from memory about live state (active timers, their remaining time,
  **the current clock time**, …)" — steers the model to call `current_time`
  rather than guess.
- `TIMERS_ENABLED=0` gates the clock too (no skill registered, no date line),
  keeping the whole skill system behind the single existing switch.
- Live verification (2026-12-29): "Che ore sono?" against the running
  llama.cpp server → the model emits exactly
  `SKILL: {"name": "current_time", "args": {}}`; dispatch speaks "Sono le 16 e
  59, martedì 29 dicembre 2026.".

**Files (commit pending user OK, branch `time-skill`):**

| file | change |
|------|--------|
| `python/clock.py` | new — `current_time` skill + Italian time/date formatters + `prompt_date_line()` (injectable `now` for tests) |
| `python/main.py` | imports `clock` next to `timers` (same `TIMERS_ENABLED` gate); `build_system_prompt()` injects the day-granularity date line |
| `python/skills.py` | `render_prompt()` live-state rule now explicitly covers the current clock time |
| `python/test_skills.py` | `test_clock()` — formatters (all special cases), date line (Tue/Sun fixtures), registration/dispatch, system-prompt integration; prompt-lists check extended to `current_time` (**87 checks, all pass**) |
| `README.md` | Features bullet, layout row `python/clock.py`, `TIMERS_ENABLED` row, `current_time` skills-table row, new "Time & date awareness" subsection |

### 14. Absolute-time timers & alarms (round 28, branch `timers`)

User directive (2026-12-29): *"Now we are back in the timers branch, we should
add the possibility to give a date/time to set a time like 'imposta un timer
per le cinque del pomeriggio' it does the math with the date and sets up the
timer, same with an allarm"*.

The model knows today's date (the §13 date line) but not the hour, and there
is no tool loop, so the calendar math for "le cinque del pomeriggio" cannot
live in the prompt — it lives in the skill. The division of labour is
unchanged: the model converts the spoken time into arguments, the skill
resolves them against the clock.

- **`resolve_target(hour, minute, tomorrow, now=None)`** (pure, injectable
  `now` for tests): next-occurrence semantics — today's HH:MM if still ahead,
  tomorrow's otherwise; `tomorrow` forces tomorrow. Always strictly future, so
  the wait is always < 48 h. `MAX_DURATION_S` raised 24 h → 48 h so "domani
  alle 23:59" set just after midnight never fails. `fmt_at_it` renders the
  spoken time ("alle 17", "a mezzanotte").
- **`timer_set` gains absolute mode**: `hour`/`minute`/`tomorrow` alongside
  `seconds`/`minutes` (mixing the two → honest error "…non entrambi.").
  **`alarm_set`** is new: the same handler plus `repeat_daily`. Kind-aware
  confirmations: "Timer pasta impostato: suonerà oggi alle 17." / "Sveglia
  lavoro impostata: suonerà per la prima volta domani alle 7, poi ogni giorno
  alla stessa ora."
- **Daily alarms reschedule at ring time** with wall-clock arithmetic
  (`(now + 1 day).replace(hour=…, minute=…)`), so they survive DST changes;
  the pushed wait is always < 48 h, inside the cap. Alarms use the same
  ringtone machinery and target routing; the spoken fallback is "Sveglia X —
  è ora!" and the terminal line marks repeats ("— ogni giorno"). One heap, one
  `timer_list` ("Attivi: Timer pasta (tra 5 minuti), Sveglia X (ogni giorno
  alle 7, tra 14 ore)."), one `timer_cancel` ("Sveglia X annullata." vs
  "Timer X annullato.").
- **Live verification** (2026-12-29): 4/4 against the running llama.cpp
  server — model detection prefers the `loaded` Qwen4-35B-A3B (no 27B load
  triggered). "le cinque del pomeriggio" → `timer_set {hour: 17}`; "sveglia
  … le sette del mattino, tutti i giorni" → `alarm_set {hour: 7,
  repeat_daily: true}`; "le 17 e mezza di domani" → `timer_set {hour: 17,
  minute: 30, tomorrow: true}`; "mezzogiorno" → `alarm_set {hour: 12}`.

**Files (committed on branch `timers`, push on hold per user — 2026-12-29):**

| file | change |
|------|--------|
| `python/timers.py` | rewritten — `resolve_target`/`fmt_at_it`, 48 h cap, kind-aware manager (heap tuple + `add(kind, at_hm, repeat)`), daily reschedule in `poll_due`, shared `_set_absolute` handler, new `alarm_set` registration, kind-aware list/cancel texts |
| `python/main.py` | expiry branch kind-aware: "Sveglia 'X'" + "— ogni giorno" for repeats; timer output byte-identical to before |
| `python/test_skills.py` | `test_absolute()` — `resolve_target` fixtures (fixed `now`), `fmt_at_it`, 48 h cap, dispatch incl. the mixing-mode error, daily-reschedule on a private manager (**121 checks, all pass** — 87 previous + 34 new, no regressions) |
| `README.md` | Features bullet, layout row, skills table (`timer_set` two-mode, new `alarm_set` row, list/cancel mention alarms), new "Time-of-day timers & alarms" subsection |

### 15. Web search skill — local searXNG (round 31, branch `online-search`)

User request (2026-12-29): *"I have on the same machine: localhost:8888 a
searXNG point that respond json, I would like to expose it to the model in a
search skill so I can ask it for news or research + triggering more message
context for this kind of request"*.

Design: the skill returns the **raw digest as material**, never as the spoken
answer — a `followup` flag on `SkillResult` tells the assistant to make one
follow-up LLM call that turns the material into a short spoken Italian answer
(naming sources, never reading URLs). The summary is what gets spoken *and*
what enters history, so follow-ups stay grounded in the results.

- **`python/websearch.py`** (new): `SEARXNG_URL` env (default
  `http://127.0.0.1:8888`); `fetch_results()` GETs `/search?q=…&format=json`
  (+ `categories`, `time_range`), raises on bad shape; `format_digest()`
  builds a numbered plain-text digest (title / snippet ≤ 350 chars / url /
  publishedDate); `_web_search()` validates query / category / time_range /
  max_results (clamp 1..10), maps natural phrasings (`today`, `last_week`, …)
  onto day/week/month/year, and reports transport errors, malformed responses
  and empty result sets honestly. Registers the `web_search` skill.
- **`python/skills.py`**: `SkillResult.followup` flag; the parser gained two
  leak forms observed live from the deployed Qwen4-35B — `{{function_call=name(…)}}`
  and `{{name: {…}}}` (registry-guarded, so template artefacts like
  `{{agent_response: …}}` stay ignored). The model's output format varies run
  to run (SKILL:, `<function=…>`, both `{{…}}` forms, artefacts) — all real
  shapes parse now.
- **`python/main.py`**: `_summarize_result()` (one-shot LLM call; strips a
  smuggled SKILL invocation from the summary) and `_dispatch_skill_call()`
  (runs the skill; for `followup` results speaks the summary, or an honest
  fallback message if the summarisation call fails). The worker stores the
  spoken summary in history.
- **`python/test_skills.py`**: `test_websearch()` (pure digest/formatting +
  handler with monkeypatched `fetch_results`: passthrough, coercions, alias
  normalisation, caps, all failure paths) and `test_search_followup()`
  (summary spoken, prompt content, history identity, LLM failure → fallback,
  skill-only summary → fallback, smuggled skill stripped). **162 checks, all
  pass.**
- **Live verification** (2026-12-29, real searXNG + real LLM, 3 stages,
  FAILURES: 0): direct `skills.execute` → real digest with the followup flag;
  `_dispatch_skill_call` → fluent Italian summary citing Meteo Giuliacci /
  Sky TG24 / iLMeteo, no URLs read out; `ask_llm` picks `web_search` for
  "Che news ci sono oggi sul meteo?".

**Files (committed + pushed on `online-search`, 2026-12-29 — user: "commit
and push"):**

| file | change |
|------|--------|
| `python/websearch.py` | new — searXNG client, digest formatting, `web_search` skill with honest failure paths |
| `python/skills.py` | `followup` flag + two new parser leak forms (`{{function_call=…}}`, `{{name: …}}`) |
| `python/main.py` | `_summarize_result` / `_dispatch_skill_call` follow-up path |
| `python/test_skills.py` | `test_websearch` + `test_search_followup` (162 checks) |
| `README.md` | Features bullet, layout row, `SEARXNG_URL` env row, parser fallback list, skills table row, new "Web search (searXNG)" subsection |

### 16. Camera vision monitor — VLM scene summaries (round 33, branch `vision`)

User request (2026-12-29): *"I would start now to work on the visual
integration in the agent; lets add a visual model that samples the images
every 2s give a summary of what it can see and send it to the LLM as context
after the wake work is called so it does not spy on my room all the time"*.

Design: privacy-first — the VLM summarises the scene in the background, but
summaries reach the text LLM **only after the wake word + transcription**, and
only while fresh (≤ `VISION_MAX_AGE_S`, default 30 s). A cheap motion gate
(32×24 grayscale thumbnail diff) skips VLM calls while nothing changes — a
static room costs nothing. The monitor taps the frames already decoded for
hand detection (no second RTSP connection).

- **`python/vision.py`** (new): `VisionMonitor` (daemon thread
  "vision-monitor") — `start()`/`stop()`, `on_frame(frame)` copies the frame
  only when a tick is pending (the RTSP frame buffer is reused), `context_line()`
  → `[Contesto telecamera — {age}s fa] {summary}` or "" when stale/missing.
  `_tick` requests a frame (≤1.5 s wait); `_process` applies the motion gate,
  JPEG-encodes (PIL, ≤640 px wide, q85) and POSTs an OpenAI vision payload
  (`content: [text, image_url]`, detailed Italian prompt — 3–4 sentences,
  ≤200 tokens, temp 0.1) to `VISION_URL` (default `http://192.168.1.50:8080/v1`, model
  `qwen2.5-vl-7b`). On failure: warn once + `VISION_BACKOFF_S` pause (default
  30 s); never crashes or blocks the main loop. Config via env vars (read per
  instance; constructor args override) + `monitor_from_env()` factory.
- **`python/main.py`**: `vision = monitor_from_env()` in `run()` (when STT is
  available); the main loop feeds frames (`vision.on_frame`); the worker
  (`_assistant_worker(…, vision=None)`) prepends `vision.context_line()` to
  the transcript before `ask_llm` (history keeps the raw transcript); the
  system prompt explains the bracketed camera line; `vision.stop()` in
  `finally`. `VISION_ENABLED=0` → no monitor at all.
- **`python/test_vision.py`** (new): offline suite, synthetic frames + fake
  VLM — JPEG encoding (downscale/aspect/magic bytes), thumbnail/diff, payload
  shape, context-line format, env/constructor config, on_frame copy semantics,
  motion gate (identical frames skip, change re-calls, gate off = always),
  error backoff + warn-once, full loop integration (real thread, fake VLM),
  stale-summary rejection, factory. **41 checks, all pass** (162 skills checks
  still green).
- **Server side (gpu-server 192.168.1.50)**: downloaded
  `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` (4.68 GB) + `mmproj-F16.gguf` (1.35 GB)
  from `unsloth/Qwen2.5-VL-7B-Instruct-GGUF` into `~/.llama.cpp/models/`;
  appended a `[qwen2.5-vl-7b]` preset (`model` + `mmproj` + ctx 8192 + temp
  0.1) to the router's `config.ini` (backup `config.ini.bak-vision`). Needs
  `sudo systemctl restart llama-server` (user action — sudo needs a password;
  all 4 resident models were unloaded, so nothing was interrupted). The
  preset's `mmproj` key support is untested until that restart.

**Live check #1 (synthetic frame, Vulkan build — passed, then crashed the
box):** after the service restart, a synthetic-image check against the live
router succeeded — cold load 41.8 s, warm 0.4 s, correct Italian one-liner
(*"Nessuna persona, due forme geometriche e una parete vuota."*). ~2 min
later the whole gpu-server froze (ping alive, SSH/HTTP dead) and rebooted at
17:45:36 UTC.

**Incident post-mortem — RAM exhaustion, not VRAM:** the box has 7.2 GB RAM
and is *not* idle: a Java app (`paper-26.3-278.jar`, `-Xmx4G`, 2.5 GB RSS) +
audiobookshelf + 2 Docker streaming services eat ~3.5 GB at idle (~3.6 GB
available). Loading 4.7 GB model + 1.35 GB mmproj pushed host RAM into the
4 GB swapfile → thrash → total freeze. Aggravating factor: the llama.cpp
build was **Vulkan-only** (`GGML_VULKAN=ON`, `GGML_HIP=OFF`) and the log shows
*"the mmproj graph uses unsupported operators by the backend"* → partial CPU
fallback → extra host-RAM churn + slow decode (15.7 tok/s). The 10 GB VRAM
was never the bottleneck. Kernel amdgpu reset/resume lines around the crash
were a symptom.

**Fix — ROCm rebuild (done, live-verified):** GPU is Navi 22 (RX 6700 XT class,
**gfx1031**); ROCm 7.2.4 runtime was installed but the binary was Vulkan-only.
User installed the Ubuntu ROCm dev libs (`libhipblas-dev`/`librocblas-dev`
7.1.0). Two gotchas found while testing:
1. Ubuntu's rocBLAS ships **no Tensile library for gfx1031** (only gfx1030,
   gfx11xx, gfx12xx, gfx9xx) → a gfx1031-targeted build crashes at inference
   with *"Cannot read TensileLibrary.dat … for GPU arch : gfx1031"*.
2. Building for gfx1031 **and** setting `HSA_OVERRIDE_GFX_VERSION=10.3.0`
   (already in the service unit) **segfaults** at load (kernel/code-object
   arch mismatch).
   The working combo: **build for gfx1030** (`-DGPU_TARGETS=gfx1030`) +
   `HSA_OVERRIDE_GFX_VERSION=10.3.0` — gfx1030 code runs on gfx1031 hardware,
   and rocBLAS finds its gfx1030 Tensile data. Build lives in
   `~/llama.cpp/build-rocm/` (the user's Vulkan `build/` stays as fallback
   until the new binary proves itself).
3. VRAM budget on the 10 GB card: the 4.83 GiB graph-buffer "out of memory"
   line is **non-fatal** on the gfx1030 build — it is the worst-case
   vision-graph reservation (image-max-tokens capped at 2116); real frames
   allocate lazily and fit (`graph reallocs = 0`, 16 graphs reused). Scratch
   tests on port 8081 passed all three configs: ctx 8192/ubatch 256 → 12.9 s,
   ctx 16384/ubatch 256 → 12.8 s, **ctx 16384/default ubatch → 10.4 s**
   (prompt eval 369.6 tok/s, gen 55.7 tok/s). The original fatal OOM was
   specific to the broken gfx1031/Vulkan builds, not a VRAM ceiling. **No
   unit-file edit needed** — the service keeps `--ctx-size 16384`, no ubatch
   flag, and the default ubatch is the fastest.
4. **Router ctx precedence (from `server-models.cpp`)**: the router's CLI
   `--ctx-size` is applied *on top of* per-model presets — the `[qwen2.5-vl-7b]`
   preset's `ctx-size = 8192` is **ignored** whenever the service passes
   `--ctx-size 16384` (confirmed: the child got 16384 both times). So the
   VLM cannot get a smaller ctx via the preset alone; the fix is either
   dropping `--ctx-size` from ExecStart (then each model's preset wins — but
   the coder models have no preset and the gemma preset asks 32768, changing
   other models' behaviour) or keeping 16384 and shrinking the compute buffer
   via `--ubatch-size`. **Resolution:** keep ctx 16384 and the default ubatch —
   the scratch test showed default ubatch is both fastest (10.4 s) and stable
   on the gfx1030 build, so no unit-file change is required.

**Live check #2 (real camera frame, ROCm build — passed on the live service):**
the gfx1030 build finished (`DONE_RC=0`), `libggml-hip.so.1.3.0` is a real
125 MB kernel blob, CMakeCache confirms `GPU_TARGETS=gfx1030`. Symlink
`~/.llama.cpp/bin` repointed `build/bin` → `build-rocm/bin` (the user's Vulkan
`build/` untouched as fallback). The service unit needed **no edit** — it
already had `HSA_OVERRIDE_GFX_VERSION=10.3.0` (now genuinely required) and
`--ctx-size 16384`. User ran `sudo systemctl restart llama-server`
(19:08:37 UTC, MainPID 41510, HTTP 200 on :8080). A **real 1920×1080 camera
frame** round-tripped in **13.2 s** and the VLM returned the correct Italian
one-liner: *"Una persona in pigiama con cuffie su, seduta su un divano, con un
computer portatile, la stanza appare vuota."* Journal confirms the child spawned
from `build-rocm/bin/llama-server` + ROCm0 buffer lines. RAM peak 2084 MB used /
5285 MB available (no swap thrash — the freeze scenario is eliminated); VRAM
7.7 GiB used with headroom. The 4.83 GiB "out of memory" line still appears but
is non-fatal (worst-case vision-graph reservation; `graph reallocs = 0`).

**Live check #3 (full end-to-end monitor, user in frame, 2026-12-29):** ran the
real `VisionMonitor` + `FastRTSP` against the live camera for 60 s
(`.scratch/e2e_vision_test.py`): **905 frames fed, 25 VLM calls, 0 errors**.
Motion gate behaved exactly as designed — it skipped VLM ticks when the user sat
still (diff below threshold 6.0) and fired on movement; post-wake
`context_line()` injection produced a fresh age-stamped line
(`[Contesto telecamera — 5s fa] …`). The model kept up with the 2 s interval
(warm). **Gesture recognition confirmed**: the user was deliberately showing the
middle finger and the VLM repeatedly reported *"mostra il medio dito"*. Two
limitations diagnosed (both input-quality, not pipeline bugs): (a) the room was
dark and the camera fell back to **infrared**, so scene detail was poor and the
model kept saying the room "looked empty" — ambient light would fix this; (b) it
reported *"due persone"* a few times — a **person shown on the user's monitor**
was miscounted as a real second person (a known VLM weakness with screens /
images-of-people). Net: person + gesture + object recognition all functional;
tuning opportunities are the empty-room phrasing and screen-reflection
miscounts, not the plumbing.

**Focus steering (new, uncommitted):** the assistant LLM can steer what the
camera looks at, so summaries describe what matters in the conversation
instead of everything. New `vision_focus(target, seconds?)` skill
(registered by `vision.py` on import): sanitises the hint, calls
`mon.set_focus()` — which forces one re-sample even when the scene is static
(motion-gate bypass) and appends `Focus della conversazione: «…»` to the VLM
prompt — then waits for the next summary carrying that exact hint and returns
it as follow-up material (`SkillResult(text=summary, followup=True,
data={"kind": "vision", "focus": target})`). The hint stays active for
`VISION_FOCUS_TTL_S` (default 90 s, clamped 5–600) so background summaries
stay on-topic; `main.py` registers the running monitor via
`vision.set_active_monitor()` and `_summarize_result()` grew a `kind="vision"`
path that answers the user's question from the camera description (falls back
to the raw summary when the LLM is down). Live-verified end-to-end:
`vision_focus("il telefono sul tavolino")` → 5.4 s, focused description of
the black phone on the table; the follow-up summariser answered "com'è il
telefono?" with *"Il telefono è nero e sta sul tavolino, accanto a un
contenitore bianco…"*.

**Files (uncommitted on `vision` — commit awaits user OK):**

| file | change |
|------|--------|
| `python/vision.py` | new — vision monitor: sampling thread, motion gate, VLM client, context line, focus steering + `vision_focus` skill |
| `python/main.py` | vision wiring: factory in `run()`, frame feed, post-wake context injection, system-prompt note, monitor registration, vision follow-up summarisation, cleanup |
| `python/test_vision.py` | new — 73 offline checks |
| `README.md` | Features bullet, layout rows, `VISION_*` env rows, "Camera vision" section + focus-steering paragraph |

## Verification done

- [x] All touched files compile (`python -m py_compile`).
- [x] Codec probe: `pcm_alaw`, 8000 Hz, 1 ch, 64 kbps on stream1.
- [x] RTSP auth works: **`kernCamera` + `TAPO_PASS`** (URL-encoded).
      `CAMERA_USER`/`CAMERA_PASS` give 401 on RTSP — do not use for RTSP.
- [x] `small` weights present in `python/models/` (alongside `base`).
- [x] `--save-wav` and `ab_transcribe.py` run end-to-end.
- [x] Legacy failure mode reproduced (wrong language `nn`, empty text).
- [x] Baseline on real camera-mic clip `st_talk.wav` (RMS 30, camera-speaker
      self-test): LEGACY → `lang=nn` (p=0.66), **empty text**; NEW → `lang=it`
      (p=1.00), still empty — RMS 30 is below any usable threshold, so this
      clip confirms the language fix but cannot score words. User voice clips
      at normal distance are required for word-level numbers.
- [x] Startup smoke test (2026-12-29): `main.py` with new config connects,
      loads wake-word (`hey_jarvis_v0.1`) + hands detectors, loads whisper
      `small` ("Whisper model ready."), capture loop listens — no errors.
      URL logs verified redacted (`rtsp://***:***@…`).
- [x] **180 s stability run** (2026-12-29): `main.py` ran 3 minutes
      continuous — zero errors/tracebacks, stayed listening throughout.
      Re-run 90 s after the vad_filter change (2026-12-29): also clean —
      connect, listening, "Whisper model ready.", zero errors.
- [x] **`WHISPER_VAD_FILTER=0` opt-out verified**: env var correctly disables
      the filter (hallucinated silence text returns), proving the switch works.
- [x] **`WHISPER_LANGUAGE=auto` fallback verified**: with language=""
      (auto-detect), production `WhisperSTT` still returns `lang=it` and the
      verbatim text on clean audio — the opt-out escape hatch works.
- [x] Capture-loop robustness review: `put_nowait` + `queue.Full` handling
      (drops clip with warning when assistant busy), MIN_CLIP_S filter,
      no-speech abort — sound, unchanged.
- [x] **Codec-degradation test** (2026-12-29): clean phrase pushed through the
      camera's actual chain (16 kHz → 8 kHz `pcm_alaw` → 16 kHz, ffmpeg) then
      A/B'd → **100% word recall on BOTH configs**, `lang=it` p=1.00. The 8 kHz
      codec alone does not cause word misses; real-voice mic distance/noise is
      the remaining variable (user clips will quantify it).
- [x] **Noise sweep** (2026-12-29): clean phrase mixed with white noise at
      SNR 20/10/5/0 dB, batch-scored (`score_clips.py`):
      | SNR | condition | NEW recall | LEGACY recall |
      |-----|-----------|-----------|---------------|
      | 20 dB | quiet room | 100% | 100% |
      | 10 dB | noisy room | 100% | 100% |
      | 5 dB | very noisy | 100% | 100% |
      | 0 dB | extreme | 33% | 22–44%* |
      *0 dB decodes are non-deterministic garbage (verified: two LEGACY runs on
      the same clip give different text) — CPU int8 threading noise; not a
      regression. Re-run 2026-12-29 with the final config (NEW incl.
      vad_filter): envelope unchanged — 100% down to 5 dB.
      NEW config holds 100% down to **5 dB SNR**; both configs degrade to garbage
      at 0 dB (single-sample, not statistically meaningful). The user's
      "2/3 of words" symptom maps to sub-5 dB conditions and/or legacy
      language-detection collapse on marginal audio — real-voice clips will
      show which. Clips kept: `.scratch/noisy_snr*.wav` + `noise_manifest.txt`.
- [x] **Reverb test** (2026-12-29): clean phrase + moderate room reverb
      (ffmpeg `aecho=0.8:0.7:60:0.4`) → **100% word recall on BOTH configs**,
      `lang=it`. Reverb alone does not cause misses either. Robustness envelope
      now: codec ✓, noise (≥5 dB SNR) ✓, reverb ✓ — only real-voice mic
      distance/level remains untested (user clips).
- [x] **Offline end-to-end worker test** (2026-12-29): ran the real
      `_assistant_worker` function over a clean clip with the NEW config —
      transcript `lang=it` verbatim, LLM request formatted correctly (system
      prompt includes honest-capability clause), dry-run reply, no errors.
      (Worker is an infinite loop by design, so the test harness timeout is
      expected, not a failure.)
- [x] **Live-LLM end-to-end acceptance test** (2026-12-29, round 17): full
      chain against the **real** LLM (`Qwen4-35B-A3B-UD-IQ4_XS`, not dry-run)
      with the final config. Fresh synthesized timer phrase
      "imposta un timer di dieci minuti" → STT `lang=it` *"Imposta un timer di
      10 minuti."* → live reply *"Purtroppo non riesco a impostare timer — non
      ho questa funzione…"* → **honest-capability OK (no false timer claim)** →
      TTS synthesized 8.0 s of reply audio. Confirms the whole assistant path
      (transcribe → reason → honest answer → speak) works end to end.
- [x] **Final comprehensive regression** (round 18): `score_clips.py` over all
      16 kHz reference clips (manifest `.scratch/final_acceptance.txt`), NEW
      config = production config incl. vad. Clean / codec-degraded / reverb /
      noise 20/10/5 dB / short command all **100% word recall**; e2e_timer 83%
      (only because whisper wrote "10" for spoken "dieci" — number normalization
      the scorer doesn't fold, identical on both configs, not a word miss);
      silence → empty (vad path). **Mean NEW recall 98%** on 8 scored clips.
      Acceptance evidence complete pending real-user-voice clips.
- [x] **Production-class STT verification** (2026-12-29): `WhisperSTT` (the
      real class used by the pipeline, not the A/B harness) on clean known
      audio (`.scratch/test_phrase_16k.wav`, synthesized
      "questo e un test di trascrizione vocale in italiano") →
      `lang=it`, text verbatim: *"Questo è un test di trascrizione vocale in
      italiano."* — 0 words missed on clean audio. (Clean TTS audio is the
      upper bound; real-voice mic A/B still pending.)
- [x] **Live real-voice acceptance** (2026-12-29, round 24, user present,
      camera TTS + medium): full chain wake → capture → STT → live LLM →
      camera speaker, 4 utterances. "Puoi impostare un timer di 15 minuti?"
      and "Che tempo fa oggi?" transcribed **verbatim**; the timer command
      was clean (vs legacy `passantimer` garble). stt 2.7–2.9 s steady
      (10.0 s first call = cold-start graph init; warm-up declined),
      turnaround ~3.3 s. TTS confirmed on both headphones (after the routing
      fix) and the camera speaker. Wake scores 0.62–0.95.
- Self-test clips in `python/.scratch/` (gitignored): `st_talk.wav` (camera
  Talk self-test, weak), `test_phrase.wav` (synthesized phrase).

## Remaining work (how to resume)

### 1. Word-level A/B with the user's real voice  (superseded by the live test, round 24 — clip scoring remains optional tuning)
Self-tests were weak: the camera's own speaker→mic path records very quietly
(RMS ~30–68), and the PC's audio output goes to **BT headphones**, so PC
playback is not heard by the camera. User offered to record voice lines.

**To capture a clip (user speaks Italian at the camera during recording):**
```bash
cd python
./record_clip.sh timer1 12    # -> .scratch/timer1.wav, 12 s window
```
Repeat per line/phrase (one clip per phrase is easiest to score). Then A/B
with the phrase you actually said, so each config gets a word-recall score:
```bash
.venv/bin/python ab_transcribe.py .scratch/timer1.wav \
  --expect "metti un timer di dieci minuti per la pasta"
```
Compare LEGACY vs NEW `lang`, text, and word-recall %. Accent-folded
(`è`==`e`), punctuation ignored.

**Suggested lines to record** (natural assistant commands, one clip each —
mix timers, device requests, and free-form questions):
| clip name | phrase to say |
|-----------|---------------|
| `timer_pasta` | "metti un timer di dieci minuti per la pasta" |
| `timer_ora` | "imposta un timer per le sei di sera" |
| `timer_cinque` | "ricordami tra cinque minuti di girare la carne" |
| `luce` | "accendi la luce in soggiorno" |
| `domanda_ora` | "che ore sono" |
| `domanda_meteo` | "che tempo fa oggi" |
| `libero` | any free-form question you would actually ask |

**Batch scoring** (once several clips exist): write a manifest of
`name|phrase` lines, then one command scores them all:
```bash
cd python
printf '%s\n' \
  'timer_pasta|metti un timer di dieci minuti per la pasta' \
  'timer_ora|imposta un timer per le sei di sera' > .scratch/manifest.txt
.venv/bin/python score_clips.py .scratch/manifest.txt
```

### 2. Live end-to-end dry run  (done for real, round 24 — see Verification)
```bash
cd python
set -a && . ./.env && set +a
RTSP_URL="rtsp://kernCamera:$(python3 -c 'import os,urllib.parse;print(urllib.parse.quote(os.environ["TAPO_PASS"],safe=""))')@${CAMERA_IP}:554/stream1"
LLM_DRY_RUN=1 TTS_TARGET=camera RTSP_URL="$RTSP_URL" \
  LLM_MODEL=Qwen4-35B-A3B-UD-IQ4_XS .venv/bin/python main.py
```
Say the wake word + a command; check transcript accuracy and turnaround.
(`LLM_DRY_RUN=1` keeps it offline; llama-server on :8080 stays untouched.)
**Done 2026-12-29 for real** (not dry-run): `TTS_TARGET=camera
./run_assistant.sh` — 4 utterances, clean transcripts, ~3.3 s turnaround,
camera TTS confirmed.

### 3. Optional tuning if word misses persist
- ~~`WHISPER_MODEL=medium`~~ — now the **default** (round 24, §10).
- Raise `SILENCE_END_S` if mid-sentence pauses still cut clips.
- VAD threshold / `MIN_CLIP_S` if short commands are dropped.

### 4. Commit (needs explicit user OK)  — done 2026-12-29, superseded by §12
*(The transcription-fix commit below landed as `c20f245` on main; the timers
work was approved and committed separately on branch `timers` — see §12.)*
Pre-commit checks done (2026-12-29):
- [x] **Credential-leak scan** (round 21): all pending files checked against
      every `.env` secret value (plain + URL-encoded) — clean. One hit was a
      false positive (`CAMERA_USER` = generic default `admin`, already
      documented). **Re-run the scan over the final file list before the
      actual commit** (round 24 added `tts.py`, `run_assistant.sh`, PLAN.md).
- [x] `py_compile` on all Python files; `bash -n` on the `.sh` scripts — OK.
- [x] Redaction verified at every URL print site (`main.py` connect/error,
      `test_pipeline.py` connect failure).

On approval, stage on `transcription-fix` and
**do not push without asking.** Files:

| file | change |
|------|--------|
| `python/main.py` | STT: `medium` default, forced Italian, beam 5, initial prompt, vad filter; env-configurable capture timings; STT-latency readout; `_redact_url()`; honest-capability system prompt; conversation memory (`LLM_HISTORY_TURNS`/`LLM_HISTORY_TTL_S`); thinking policy (`LLM_ENABLE_THINKING`); hot-swappable `assistant_config.json`; markdown strip for TTS; empty-reply diagnostic |
| `python/tts.py` | `play_pc` reorder: pw-play/paplay → sounddevice (rate negotiation) → ffplay — fixes silent BT-headphone playback; `_play_via_players`/`_play_via_sounddevice` return bool |
| `python/test_pipeline.py` | `--save-wav`; credential redaction on connect failure |
| `python/ab_transcribe.py` | new: A/B harness + `--expect` word-recall scoring |
| `python/score_clips.py` | new: batch manifest scorer + summary table |
| `python/record_clip.sh` | new: one-command clip recorder (creds from `.env`) |
| `python/run_assistant.sh` | new: launcher — builds RTSP URL from `.env`, never prints creds |
| `README.md` | capture/STT/thinking/hot-swap/TTS docs; env table rows; "Testing transcription quality" section; `WHISPER_MODEL` default → `medium` |
| `.gitignore` | ignore `python/assistant_config.json` + root `.scratch/` |
| `PLAN.md` | this working doc (commit or delete — user's call) |

Suggested single commit message:
```
Voice assistant: medium Whisper STT, TTS routing fix, thinking policy, hot-swap config

- WhisperSTT: default model base->medium (22-clip bench: 81% vs 67% word
  recall; live test: clean Italian transcripts, stt ~2.8 s steady / turnaround
  ~3.3 s on CPU int8); transcript line reports stt latency separately.
  Forced Italian (WHISPER_LANGUAGE), beam 5, Italian initial prompt, silero
  vad_filter; capture timings env-configurable (PREROLL_S/SILENCE_END_S/
  MAX_CLIP_S 20->30/MIN_CLIP_S/NO_SPEECH_ABORT_S/FIXED_CAPTURE_S).
- LLM: model detection prefers the already-loaded model (avoids colliding
  loads on VRAM-constrained machines); thinking policy (LLM_ENABLE_THINKING
  off/on/auto) via chat_template_kwargs, logged each turn; hot-swappable
  assistant_config.json (thinking, max_tokens, history turns/TTL, markdown
  strip) re-read on mtime change, no restart; conversation memory
  (LLM_HISTORY_TURNS/TTL_S); honest-capability system prompt; empty-reply
  diagnostic; LLM_MAX_TOKENS 512->1024.
- TTS: play_pc reorder pw-play/paplay -> sounddevice (rate negotiation) ->
  ffplay — fixes silent playback when the ALSA default device is not the
  real output (Bluetooth headphones); markdown stripped from spoken text
  (tts_strip_markdown); camera-speaker playback confirmed end-to-end.
- Safety/tooling: RTSP credential redaction in all logs (_redact_url);
  run_assistant.sh launcher (creds from .env, nothing printed);
  ab_transcribe.py / score_clips.py / record_clip.sh / test_pipeline.py
  --save-wav for STT clip scoring.
- README: env table, hot-swap config, testing section; WHISPER_MODEL
  default -> medium. .gitignore: assistant_config.json + .scratch/.
```

## Constraints & gotchas
- **Never print** `CAMERA_PASS` / `TAPO_PASS` / RTSP URLs with credentials
  (build them from `.env` as above; redact in any output).
- Do **not** restart the LIVE llama-server on :8080.
- `FastRTSP` needs an explicit `.start()` before `get_audio()` (ad-hoc scripts
  must call it; `test_pipeline.py` already does).
- Camera Talk playback works, but speaker→mic audio is weak — don't rely on
  Talk-based self-tests for word-level checks.
- `python/example.py` is the user's Talk reference — leave as-is.
- No commits/pushes without explicit user confirmation.

## Status
- [x] Diagnosis (code read, API verified, failure mode reproduced)
- [x] Code changes (`main.py`, `tts.py`, `test_pipeline.py`, tooling scripts, README)
- [x] `medium` model downloaded (1.5 GB verified) + live-tested as default
- [x] Codec check (ffprobe): pcm_alaw 8 kHz mono
- [x] A/B harness built + smoke-run (language fix confirmed)
- [x] **Live real-voice test** (user present, round 24): clean transcripts,
      ~3.3 s turnaround, camera + headphone TTS confirmed (§Verification)
- [ ] Word-level A/B on scored clips (optional tuning — superseded by live test)
- [x] **Skills harness + real timers** (round 25, §11): implemented, 38 unit
      checks pass, live 4-turn Italian protocol test all-OK — commit pending
- [x] **Ringtone expiry + label-based timers** (round 26, §12): ringtone
      routed per `TTS_TARGET` (PC players / camera Talk, background threads),
      `#N` removed from all spoken text, `timer_cancel` by label
- [x] **Ringtone stop** (round 26 follow-up, §12): thumbs-up gesture stop
      (gated on ring-active, hold time) + `TIMER_RING_MAX_S` cap + camera
      Talk task-cancel — 65 checks pass; user live-test pending
- [x] **Commit** (user approval 2026-12-29: "the timer skill is done you can
      commit and push") — branch `timers`, incl. the placeholder ringtone as
      the default (user's file, user's call — swap when a real one exists)
- [x] **Time & date awareness** (round 27, §13): `current_time` skill +
      day-granularity date line in the system prompt — implemented, 87 checks
      pass, live-verified the model emits `SKILL: current_time` for
      "Che ore sono?"
- [x] **Commit** (user approval 2026-12-29: "Lets commit and push") —
      branch `time-skill`, credential scan clean
- [x] **Absolute-time timers & alarms** (round 28, §14): "timer per le 17" /
      sveglie con `repeat_daily` — implemented, 121 unit checks pass, live
      4/4 LLM check OK — committed on `timers` (user: "commit only", push on
      hold), credential scan clean
- [x] **Web search skill (searXNG)** (round 31, §15): `web_search` skill +
      follow-up summarisation (summary spoken + kept in history) —
      implemented, 162 unit checks pass, live 3-stage check green (real
      searXNG + real LLM), credential scan clean — committed + pushed on
      `online-search` (user: "commit and push", 2026-12-29)
- [x] **Camera vision monitor** (round 33, §16): `python/vision.py` + main.py
      wiring — background VLM sampling (every 2 s) with motion gate, injected
      into the LLM context only after the wake word — implemented, 41 unit
      checks pass (162 skills checks still green), credential scan clean;
      gpu-server weights downloaded + router preset added; ROCm (gfx1030)
      rebuild done and **real camera-frame check passed on the live service**
      (13.2 s, correct Italian summary, no freeze) — pending: commit (user OK)
