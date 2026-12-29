#!/usr/bin/env python3
"""Offline tests for the skills harness + the timer skills.

No audio, no network, no camera — pure logic.  Run:

    .venv/bin/python test_skills.py

Covers: invocation parsing (all accepted forms + junk rejection), argument
validation/coercion, dispatch error paths, the TimerManager (scheduling,
expiry, cap, cancel), absolute-time resolution ("timer per le 17" / alarms,
daily repeat + reschedule), the rendered skills prompt, the clock skill
(Italian time/date formatting, the day-granularity date line), ringtone
target routing (TTS_TARGET), and ringtone stop (ring sessions, duration cap,
thumbs-up gesture geometry).
"""

import sys
import time
from datetime import datetime, timedelta

import clock
import skills
import timers
from skills import Skill, SkillResult, validate_args

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "ok  " if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def test_parse() -> None:
    r = skills.parse_skill_call('SKILL: {"name": "timer_set", "args": {"seconds": 600}}')
    check("plain SKILL line", r == ("timer_set", {"seconds": 600}, ""), repr(r))

    r = skills.parse_skill_call(
        'Certo!\nSKILL: {"name": "timer_cancel", "args": {"label": "pasta"}}\nA dopo!'
    )
    check(
        "SKILL line with company text",
        r is not None and r[0] == "timer_cancel" and r[1] == {"label": "pasta"}
        and "Certo!" in r[2] and "A dopo!" in r[2],
        repr(r),
    )

    r = skills.parse_skill_call('TOOL: {"name": "timer_list", "args": {}}')
    check("TOOL: alias", r is not None and r[0] == "timer_list", repr(r))

    r = skills.parse_skill_call('SKILL: timer_list')
    check("bare name, no args", r == ("timer_list", {}, ""), repr(r))

    r = skills.parse_skill_call('SKILL: timer_set {"seconds": 60, "label": "uova"}')
    check(
        "bare name + JSON args",
        r is not None and r[0] == "timer_set" and r[1] == {"seconds": 60, "label": "uova"},
        repr(r),
    )

    r = skills.parse_skill_call(
        'Ecco:\n```json\n{"skill": "timer_set", "args": {"minutes": 5}}\n```'
    )
    check(
        "fenced json block (skill key)",
        r is not None and r[0] == "timer_set" and r[1] == {"minutes": 5},
        repr(r),
    )

    r = skills.parse_skill_call("SKILL: {'name': 'timer_set', 'args': {'seconds': 30,},}")
    check(
        "single quotes + trailing comma",
        r is not None and r[0] == "timer_set" and r[1] == {"seconds": 30},
        repr(r),
    )

    r = skills.parse_skill_call(
        'Posso farlo così {"skill": "timer_cancel", "args": {"label": "pasta"}} va bene?'
    )
    check("bare object embedded in text", r is not None and r[0] == "timer_cancel", repr(r))

    r = skills.parse_skill_call(
        "<function=timer_list=...>\n</function>\n<function=timer_list=...>\n"
    )
    check("leaked native tool-call block", r is not None and r[0] == "timer_list", repr(r))

    r = skills.parse_skill_call(
        '<function=timer_set>{"minutes": 10, "label": "pasta"}</function>'
    )
    check(
        "tool-call block with JSON body",
        r is not None and r[0] == "timer_set" and r[1] == {"minutes": 10, "label": "pasta"},
        repr(r),
    )

    r = skills.parse_skill_call(
        "<function=timer_set>\n<parameter=minutes>10</parameter>\n"
        "<parameter=label>pasta</parameter>\n</function>"
    )
    check(
        "tool-call block with parameter tags",
        r is not None and r[0] == "timer_set"
        and r[1] == {"minutes": "10", "label": "pasta"},
        repr(r),
    )

    check("no invocation -> None", skills.parse_skill_call("Ciao, come stai?") is None)
    check("empty -> None", skills.parse_skill_call("") is None)
    check(
        "junk JSON -> None",
        skills.parse_skill_call("SKILL: {not valid json at all}") is None,
    )
    check(
        "unknown bare name -> None",
        skills.parse_skill_call("SKILL: brew_coffee") is None,
    )


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def test_validate() -> None:
    skill = skills.get("timer_set")
    clean, errors = validate_args(skill, {"seconds": "600", "label": 42})
    check(
        "coercion: str->int, int->str",
        clean == {"seconds": 600, "label": "42"} and not errors,
        repr((clean, errors)),
    )

    clean, errors = validate_args(skill, {"minutes": "2.5"})
    check("float arg from string", clean == {"minutes": 2.5} and not errors, repr(clean))

    clean, errors = validate_args(skills.get("timer_cancel"), {})
    check("timer_cancel: label optional", clean == {} and not errors, repr((clean, errors)))

    clean, errors = validate_args(skill, {"seconds": "dieci minuti"})
    check(
        "wrong type -> error",
        not clean and len(errors) == 1 and "seconds" in errors[0],
        repr(errors),
    )

    clean, errors = validate_args(skill, {"seconds": 60, "bogus": 1})
    check("unknown keys dropped silently", clean == {"seconds": 60} and not errors)


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------

def test_execute() -> None:
    r = skills.execute("brew_coffee", {})
    check("unknown skill -> honest failure", not r.ok and "sconosciuta" in r.text.lower())

    r = skills.execute("timer_set", {})
    check("timer_set without duration -> error", not r.ok and "durata" in r.text.lower())

    r = skills.execute("timer_set", {"minutes": 10, "label": "pasta"})
    check(
        "timer_set via minutes (label, no number)",
        r.ok and "pasta" in r.text and "10 minuti" in r.text and "#" not in r.text,
        repr(r.text),
    )

    r = skills.execute("timer_list", {})
    check(
        "timer_list shows it by name",
        r.ok and "pasta" in r.text and "#" not in r.text,
        repr(r.text),
    )

    r = skills.execute("timer_cancel", {"label": "pasta"})
    check("timer_cancel by label ok", r.ok and "annullato" in r.text.lower(), repr(r.text))

    r = skills.execute("timer_cancel", {"label": "inesistente"})
    check("timer_cancel unknown label -> error", not r.ok, repr(r.text))

    r = skills.execute("timer_set", {"minutes": 1, "label": "uova"})
    r = skills.execute("timer_cancel", {})
    check(
        "timer_cancel single-active fallback",
        r.ok and "uova" in r.text.lower(),
        repr(r.text),
    )

    r = skills.execute("timer_list", {})
    check("list empty again", r.ok and "nessun timer" in r.text.lower(), repr(r.text))


# --------------------------------------------------------------------------
# TimerManager (own instances; the module-level one was used above)
# --------------------------------------------------------------------------

def test_manager() -> None:
    tm = timers.TimerManager(max_timers=2)

    ok, text = tm.add(1.0, "test")
    check("add 1s ok (label, no number)", ok and "test" in text and "#" not in text, repr(text))
    check("nothing due yet", tm.poll_due() == [])
    time.sleep(1.1)
    due = tm.poll_due()
    check(
        "expires + announce text",
        len(due) == 1 and due[0]["id"] == 1 and "scaduto" in due[0]["announce_text"],
        repr(due),
    )
    check("poll again -> empty", tm.poll_due() == [])

    ok, _ = tm.add(300, "a")
    ok2, _ = tm.add(300, "b")
    ok3, text3 = tm.add(300, "c")
    check(
        "cap enforced",
        ok and ok2 and not ok3 and "limite" in text3.lower(),
        repr((ok3, text3)),
    )

    ok, text = tm.cancel(2)
    check("cancel by id", ok and "annullato" in text, repr(text))
    ok, text = tm.cancel(77)
    check("cancel unknown -> error", not ok, repr(text))

    # --- cancel_label: case-insensitive exact, substring, newest wins -------
    ok, _ = tm.add(300, "Pasta")
    ok, text = tm.cancel_label("pasta")
    check("cancel_label case-insensitive", ok and "Pasta" in text, repr(text))
    for t in tm.active():  # clear the rest
        tm.cancel(t["id"])
    tm.add(300, "pomodoro")
    tm.add(300, "pomodoro lungo")
    ok, text = tm.cancel_label("pomodor")
    check(
        "cancel_label substring, newest wins",
        ok and "pomodoro lungo" in text,
        repr(text),
    )
    ok, text = tm.cancel_label("niente")
    check(
        "cancel_label unknown -> lists actives",
        not ok and "pomodoro" in text,
        repr(text),
    )

    ok, text = tm.add(0, "")
    check("zero duration rejected", not ok)
    ok, text = tm.add(timers.MAX_DURATION_S + 1, "")
    check("over-cap duration rejected", not ok)

    dur = timers.fmt_duration(3720)
    check("fmt_duration 3720", dur == "1 ora e 2 minuti", dur)
    check("fmt_duration 1", timers.fmt_duration(1) == "1 secondo")
    check("fmt_duration 3600", timers.fmt_duration(3600) == "1 ora")


# --------------------------------------------------------------------------
# Prompt rendering
# --------------------------------------------------------------------------

def test_prompt() -> None:
    section = skills.render_prompt()
    check("prompt mentions SKILL protocol", "SKILL:" in section)
    for name in ("timer_set", "alarm_set", "timer_list", "timer_cancel",
                 "current_time"):
        check(f"prompt lists {name}", f"- {name}" in section)
    check("prompt has rules", "Never invent skill names" in section)


# --------------------------------------------------------------------------
# Clock skill (time & date awareness)
# --------------------------------------------------------------------------

def test_clock() -> None:
    """Italian time/date formatting, the day-granularity date line, and the
    current_time skill registration/dispatch — all offline."""
    # --- fmt_time_it: special cases + regular forms -------------------------
    check("mezzanotte", clock.fmt_time_it(0, 0) == "È mezzanotte",
          clock.fmt_time_it(0, 0))
    check("mezzanotte e 30", clock.fmt_time_it(0, 30) == "È mezzanotte e 30",
          clock.fmt_time_it(0, 30))
    check("l'una in punto", clock.fmt_time_it(1, 0) == "È l'una in punto",
          clock.fmt_time_it(1, 0))
    check("l'una e 5", clock.fmt_time_it(1, 5) == "È l'una e 5",
          clock.fmt_time_it(1, 5))
    check("mezzogiorno", clock.fmt_time_it(12, 0) == "È mezzogiorno",
          clock.fmt_time_it(12, 0))
    check("le 12 e 30", clock.fmt_time_it(12, 30) == "Sono le 12 e 30",
          clock.fmt_time_it(12, 30))
    check("le 16 e 55", clock.fmt_time_it(16, 55) == "Sono le 16 e 55",
          clock.fmt_time_it(16, 55))
    check("le 13 in punto", clock.fmt_time_it(13, 0) == "Sono le 13 in punto",
          clock.fmt_time_it(13, 0))
    check("le 23 e 59", clock.fmt_time_it(23, 59) == "Sono le 23 e 59",
          clock.fmt_time_it(23, 59))

    # --- fmt_date_it: fixed struct_time fixtures -----------------------------
    # 2026-12-29 = Tuesday (tm_wday=1), 2026-12-27 = Sunday (tm_wday=6).
    tue = time.strptime("2026-12-29 16:55", "%Y-%m-%d %H:%M")
    sun = time.strptime("2026-12-27 09:00", "%Y-%m-%d %H:%M")
    check("date Tuesday", clock.fmt_date_it(tue) == "martedì 29 dicembre 2026",
          clock.fmt_date_it(tue))
    check("date Sunday", clock.fmt_date_it(sun) == "domenica 27 dicembre 2026",
          clock.fmt_date_it(sun))

    # --- prompt_date_line: injectable, day granularity -----------------------
    check("date line Tuesday",
          clock.prompt_date_line(tue) == "Today is Tuesday, December 29, 2026.",
          clock.prompt_date_line(tue))
    check("date line Sunday",
          clock.prompt_date_line(sun) == "Today is Sunday, December 27, 2026.",
          clock.prompt_date_line(sun))
    # No-arg call uses the host clock; just check the shape.
    check("date line no-arg starts 'Today is'",
          clock.prompt_date_line().startswith("Today is "),
          clock.prompt_date_line())

    # --- skill registration + dispatch ---------------------------------------
    check("current_time registered", skills.get("current_time") is not None)
    res = skills.execute("current_time", {})
    check("current_time ok", res.ok, res.text)
    # Spoken text: "<time>, <date>." — starts with the time phrase, ends with '.'.
    check("current_time text shape",
          res.text.startswith(("Sono le", "È ")) and res.text.endswith("."),
          res.text)
    check("current_time data iso", len(res.data.get("iso", "")) == 10,
          repr(res.data))
    check("current_time data hour range", 0 <= res.data.get("hour", -1) <= 23,
          repr(res.data))

    # --- system prompt integration (main.build_system_prompt) ----------------
    import main
    prompt = main.build_system_prompt()
    check("system prompt has date line", "Today is" in prompt, prompt[:200])
    check("date line before skills section",
          prompt.index("Today is") < prompt.index("## Skills"))


# --------------------------------------------------------------------------
# Absolute-time timers & alarms ("timer per le 17", sveglie, repeat_daily)
# --------------------------------------------------------------------------

def test_absolute() -> None:
    """resolve_target math, fmt_at_it, absolute-mode dispatch, daily-alarm
    reschedule — all offline (resolve_target takes an injectable now)."""
    # --- resolve_target: next-occurrence semantics --------------------------
    now = datetime(2026, 12, 29, 16, 0, 0)  # Tuesday
    target, secs = timers.resolve_target(17, 0, False, now)
    check("17:00 still ahead today",
          target == datetime(2026, 12, 29, 17, 0) and secs == 3600,
          f"{target} {secs}")
    target, secs = timers.resolve_target(17, 0, False,
                                         now + timedelta(minutes=90))
    check("17:00 already passed -> tomorrow",
          target == datetime(2026, 12, 30, 17, 0)
          and secs == 23 * 3600 + 30 * 60,
          f"{target} {secs}")
    target, secs = timers.resolve_target(17, 0, False,
                                         datetime(2026, 12, 29, 17, 0, 0))
    check("exactly at 17:00 -> strictly future (tomorrow)",
          target == datetime(2026, 12, 30, 17, 0) and secs == 86400,
          f"{target} {secs}")
    target, secs = timers.resolve_target(9, 0, True,
                                         datetime(2026, 12, 29, 8, 0))
    check("tomorrow flag wins over today's still-ahead 9:00",
          target == datetime(2026, 12, 30, 9, 0) and secs == 25 * 3600,
          f"{target} {secs}")
    target, secs = timers.resolve_target(0, 0, True,
                                         datetime(2026, 12, 29, 23, 59))
    check("23:59 -> tomorrow 00:00 in 60 s",
          target == datetime(2026, 12, 30, 0, 0) and secs == 60,
          f"{target} {secs}")
    target, secs = timers.resolve_target(0, 0, False,
                                         datetime(2026, 12, 29, 0, 0, 30))
    check("00:00:30 -> tomorrow 00:00 (24 h - 30 s)",
          target == datetime(2026, 12, 30, 0, 0) and secs == 24 * 3600 - 30,
          f"{target} {secs}")
    for h, m in ((24, 0), (0, 60), (-1, 0), (17, 90)):
        try:
            timers.resolve_target(h, m, False, now)
            check(f"resolve_target rejects hour={h} minute={m}", False)
        except ValueError:
            check(f"resolve_target rejects hour={h} minute={m}", True)

    # --- fmt_at_it ------------------------------------------------------------
    check("fmt_at_it 17:00 -> 'alle 17'", timers.fmt_at_it(17, 0) == "alle 17")
    check("fmt_at_it 7:30 -> 'alle 7 e 30'",
          timers.fmt_at_it(7, 30) == "alle 7 e 30")
    check("fmt_at_it 0:00 -> 'a mezzanotte'",
          timers.fmt_at_it(0, 0) == "a mezzanotte")

    # --- cap raised to 48 h (covers 'tomorrow 23:59' set at 00:00:30) --------
    check("cap is 48 h", timers.MAX_DURATION_S == 48 * 3600)
    tm_cap = timers.TimerManager()
    ok, _ = tm_cap.add(timers.MAX_DURATION_S, "cap")
    check("48 h accepted", ok)
    ok, text = tm_cap.add(timers.MAX_DURATION_S + 1, "over")
    check("over 48 h rejected", not ok and "48 ore" in text, repr(text))

    # --- dispatch through the registry (module-level manager, cleaned up) ----
    r = skills.execute("timer_set", {"hour": 17, "label": "pasta"})
    check("timer_set hour -> ok, names label + time",
          r.ok and "pasta" in r.text and "alle 17" in r.text
          and "suonerà" in r.text, repr(r.text))
    r = skills.execute("timer_set", {"seconds": 60, "hour": 17})
    check("timer_set duration + hour -> error",
          not r.ok and "entrambi" in r.text, repr(r.text))
    r = skills.execute("timer_set", {"hour": 25})
    check("timer_set hour 25 -> error", not r.ok, repr(r.text))
    r = skills.execute("timer_cancel", {"label": "pasta"})
    check("timer_cancel after absolute set",
          r.ok and "annullato" in r.text, repr(r.text))

    r = skills.execute("alarm_set", {})
    check("alarm_set without hour -> error", not r.ok, repr(r.text))
    r = skills.execute("alarm_set", {"hour": 7, "label": "risveglio"})
    check("alarm_set ok",
          r.ok and "Sveglia risveglio" in r.text and "suonerà" in r.text,
          repr(r.text))
    r = skills.execute("timer_list", {})
    check("timer_list shows the alarm",
          r.ok and "Sveglia risveglio" in r.text, repr(r.text))
    r = skills.execute("alarm_set", {"hour": 7, "repeat_daily": True,
                                     "label": "palestra"})
    check("alarm_set repeat_daily ok", r.ok and "ogni giorno" in r.text,
          repr(r.text))
    r = skills.execute("timer_list", {})
    check("list shows daily alarm", "ogni giorno alle 7" in r.text,
          repr(r.text))
    r = skills.execute("timer_cancel", {"label": "risveglio"})
    check("alarm cancel -> 'annullata'", r.ok and "annullata" in r.text,
          repr(r.text))
    r = skills.execute("timer_cancel", {"label": "palestra"})
    check("daily alarm cancel ok", r.ok and "annullata" in r.text,
          repr(r.text))
    for t in timers._timers.active():  # leave the module manager empty
        timers._timers.cancel(t["id"])
    r = skills.execute("timer_list", {})
    check("manager empty again", "nessun timer" in r.text.lower(),
          repr(r.text))

    # --- daily alarm reschedules itself on ring ------------------------------
    tm = timers.TimerManager(max_timers=2)
    ok, _ = tm.add(1.0, "fisico", kind="allarme", at_hm=(6, 45), repeat=True)
    check("daily alarm add ok", ok)
    time.sleep(1.1)
    due = tm.poll_due()
    check("daily alarm fired with repeat flag",
          len(due) == 1 and due[0]["repeat"] and due[0]["kind"] == "allarme"
          and "è ora" in due[0]["announce_text"], repr(due))
    check("daily alarm rescheduled (still 1 active)", len(tm) == 1)
    rem = tm.active()[0]["remaining"]
    check("rescheduled ~24 h away", rem > 6 * 3600, str(rem))
    ok, text = tm.cancel_label("fisico")
    check("daily alarm cancel_label", ok and "annullata" in text,
          repr(text))


# --------------------------------------------------------------------------
# Ringtone target routing (main.py; players monkeypatched — still offline)
# --------------------------------------------------------------------------

def test_ring_routing() -> None:
    """The expiry ringtone follows TTS_TARGET, like the voice."""
    import main

    calls: list[str] = []
    orig = (main.TTS_TARGET, main._play_ringtone, main._play_ringtone_camera)
    main._play_ringtone = lambda p: calls.append("pc") or True
    main._play_ringtone_camera = lambda tts, p: calls.append("camera") or True
    try:
        for target, expected in (("pc", ["pc"]), ("camera", ["camera"]),
                                 ("both", ["pc", "camera"])):
            main.TTS_TARGET = target
            calls.clear()
            ok = main._ring_on_targets(None, "/tmp/ring.mp3")
            check(f"ring routes to {target!r}", ok and calls == expected, repr(calls))
        # camera-only with TTS disabled (tts=None): the real helper declines,
        # nothing plays, and the caller may fall back to the spoken path.
        main.TTS_TARGET = "camera"
        main._play_ringtone_camera = orig[2]
        check("camera ring needs a TTS instance",
              not main._ring_on_targets(None, "/tmp/ring.mp3"))
    finally:
        main.TTS_TARGET, main._play_ringtone, main._play_ringtone_camera = orig


# --------------------------------------------------------------------------
# Ringtone stop (sessions, duration cap, thumbs-up geometry)
# --------------------------------------------------------------------------

def test_ring_stop() -> None:
    """Stopping a ringing timer: session semantics, the TIMER_RING_MAX_S cap
    and the thumbs-up heuristic — all offline (no players, no camera)."""
    import main

    # --- session semantics ---------------------------------------------------
    fired: list[int] = []
    s = main._RingSession()
    s.stop()  # stopped before playback attached its cancel callable
    s.attach_cancel(lambda: fired.append(1))
    check("stop-before-attach fires on attach", fired == [1] and s.stopped.is_set())

    s2 = main._RingSession()
    try:
        s2.stop()  # no cancel attached yet — must not raise
        ok = True
    except Exception:  # noqa: BLE001
        ok = False
    check("stop without cancel is harmless", ok)

    s3 = main._RingSession()
    s3.attach_cancel(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        s3.stop()  # a failing cancel only warns, never propagates
        ok = True
    except Exception:  # noqa: BLE001
        ok = False
    check("failing cancel does not propagate", ok)

    # --- registry: stop-all + active flag ------------------------------------
    a, b = main._new_ring_session(), main._new_ring_session()
    check("ring active while sessions registered", main._ring_active())
    n = main._ring_stop_all()
    check("_ring_stop_all stops everything",
          n == 2 and a.stopped.is_set() and b.stopped.is_set(), repr(n))
    main._end_ring_session(a)
    main._end_ring_session(b)
    check("registry empty after end", not main._ring_active())

    # --- duration cap ---------------------------------------------------------
    orig_cap = main.TIMER_RING_MAX_S
    capped = None
    try:
        main.TIMER_RING_MAX_S = 0.3
        capped = main._new_ring_session()
        check("cap timer running", capped.cap_timer is not None)
        time.sleep(0.5)
        check("ring auto-stops at the cap", capped.stopped.is_set())
    finally:
        main.TIMER_RING_MAX_S = orig_cap
        if capped is not None:
            main._end_ring_session(capped)

    # --- thumbs-up geometry (synthetic landmarks; y grows downward) -----------
    class P:
        __slots__ = ("x", "y")

        def __init__(self, x: float, y: float) -> None:
            self.x, self.y = x, y

    def hand(points: dict) -> list:
        """21 landmarks; unset ones stay at the origin (never consulted)."""
        hand = [P(0.0, 0.0) for _ in range(21)]
        for i, (x, y) in points.items():
            hand[i] = P(x, y)
        return hand

    # A fist: all four finger tips closer to the wrist than their PIP joint.
    fist = {6: (0.50, 0.72), 8: (0.50, 0.88),    # index
            10: (0.50, 0.72), 12: (0.50, 0.88),  # middle
            14: (0.50, 0.72), 16: (0.50, 0.88),  # ring
            18: (0.50, 0.72), 20: (0.50, 0.88)}  # pinky
    # Palm: wrist (0.50, 0.90) -> middle MCP (0.50, 0.70), so palm = 0.20.
    # Thumb tip (0.38, 0.55) is ~0.19 from the middle MCP (>= 0.7 * 0.20)
    # and above both the thumb MCP and the wrist.
    up = {**fist, 0: (0.50, 0.90), 9: (0.50, 0.70),
          2: (0.40, 0.72), 4: (0.38, 0.55)}
    check("thumbs-up detected", main._is_thumbs_up(hand(up)))

    open_hand = {**fist, 0: (0.50, 0.90), 9: (0.50, 0.70),
                 6: (0.50, 0.60), 8: (0.50, 0.40),
                 10: (0.50, 0.60), 12: (0.50, 0.40),
                 14: (0.50, 0.60), 16: (0.50, 0.40),
                 18: (0.50, 0.60), 20: (0.50, 0.40),
                 2: (0.40, 0.72), 4: (0.35, 0.55)}
    check("open hand -> not a fist", not main._is_thumbs_up(hand(open_hand)))

    # Fist with the thumb folded across the palm (tip ~0.03 from middle MCP).
    folded = {**fist, 0: (0.50, 0.90), 9: (0.50, 0.70),
              2: (0.40, 0.75), 4: (0.48, 0.72)}
    check("fist with folded thumb -> False", not main._is_thumbs_up(hand(folded)))

    # Fist, thumb extended but pointing down (tip below the thumb MCP).
    down = {**fist, 0: (0.50, 0.90), 9: (0.50, 0.70),
            2: (0.40, 0.60), 4: (0.38, 0.80)}
    check("thumbs-down -> False", not main._is_thumbs_up(hand(down)))

    check("degenerate palm -> False",
          not main._is_thumbs_up(hand({0: (0.5, 0.7), 9: (0.5, 0.7)})))


def main() -> int:
    for fn in (test_parse, test_validate, test_execute, test_manager,
               test_prompt, test_clock, test_absolute, test_ring_routing,
               test_ring_stop):
        print(f"\n--- {fn.__name__} ---")
        fn()
    print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILURE(S): {FAILURES}'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())