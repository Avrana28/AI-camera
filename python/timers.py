#!/usr/bin/env python3
"""Timer & alarm skills — the reference example of the skills harness (see skills.py).

Four skills are registered on import: ``timer_set``, ``timer_list``,
``timer_cancel``, ``alarm_set``.  The model does the language understanding
(it converts "dieci minuti" to a number and "le cinque del pomeriggio" to
``hour=17``); this module only schedules, queries and executes — that is the
harness division of labour.

The clock math for absolute times ("timer per le 17", "sveglia domani alle 9")
lives HERE, not in the model: the model does not know the current hour (the
system prompt carries only the date) and there is no tool loop, so the skill
resolves the next occurrence itself — today's date at hour:minute when it is
still ahead, tomorrow's otherwise (``resolve_target()``).  The wait is
therefore always under 48 h, which is also the per-item sanity cap.

Timers and alarms live in this process only (lost on restart), capped by
``TIMERS_MAX`` (default 8 concurrent).  The assistant worker calls
``poll_due()`` every ~250 ms; on expiry it plays a ringtone (first audio file
in ``python/ringtones/`` or the ``TIMER_SOUND`` override) on the PC, falling
back to speaking ``announce_text`` through the normal TTS path when no
ringtone file is found.  Daily alarms (``repeat_daily``) reschedule themselves
for the next day's occurrence at ring time — wall-clock math, so they survive
DST changes — until cancelled.

Timers are identified by their **label**, never by an internal number: the
ids count up forever and mean nothing to the user, so no spoken text carries
one — ``timer_cancel`` matches by label instead (timers and alarms alike).

Spoken result texts are in Italian — this assistant is tuned for Italian;
a skill author may choose any language.
"""

from __future__ import annotations

import heapq
import math
import os
import threading
import time
from datetime import datetime, timedelta

import skills
from skills import Skill, SkillResult

# 48 h sanity cap per item.  An absolute-time set is always < 48 h: "tomorrow
# 23:59" chosen at 00:00:30 is 47 h 59 m, the worst case.
MAX_DURATION_S = 48 * 3600


def fmt_duration(total_s: float) -> str:
    """Italian human-readable duration: 3720 -> '1 ora e 2 minuti'."""
    total = int(round(total_s))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} ora" if h == 1 else f"{h} ore")
    if m:
        parts.append(f"{m} minuto" if m == 1 else f"{m} minuti")
    if s or not parts:
        parts.append(f"{s} secondo" if s == 1 else f"{s} secondi")
    return " e ".join(parts)


def fmt_at_it(hour: int, minute: int) -> str:
    """Italian 'at <clock time>' phrase for confirmations:
    (17, 0) -> 'alle 17', (7, 30) -> 'alle 7 e 30', (0, 0) -> 'a mezzanotte'.
    Digits (not words) match fmt_duration / clock.fmt_time_it; Piper reads
    them naturally."""
    if hour == 0:
        return "a mezzanotte" if minute == 0 else f"a mezzanotte e {minute}"
    if minute == 0:
        return f"alle {hour}"
    return f"alle {hour} e {minute}"


def resolve_target(hour: int, minute: int, tomorrow: bool,
                   now: datetime | None = None) -> tuple[datetime, int]:
    """Wall-clock target for an absolute-time timer/alarm, and the seconds
    until it.

    ``tomorrow=True``  -> tomorrow's date at hour:minute (always in the
    future, even when today's time is still ahead).
    ``tomorrow=False`` -> today's hour:minute when still strictly ahead,
    otherwise tomorrow's — "next occurrence" semantics, so the wait never
    exceeds 48 h and fits the sanity cap.

    Pure function (``now`` injectable) so the math is testable without
    waiting; the returned seconds are ceil'd and at least 1.  Raises
    ``ValueError`` for out-of-range hour/minute.
    """
    if not 0 <= hour <= 23:
        raise ValueError(f"ora non valida: {hour} (usa 0-23)")
    if not 0 <= minute <= 59:
        raise ValueError(f"minuti non validi: {minute} (usa 0-59)")
    now = now or datetime.now()
    base = now + timedelta(days=1) if tomorrow else now
    target = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if not tomorrow and target <= now:
        target += timedelta(days=1)
    return target, max(1, math.ceil((target - now).total_seconds()))


def _what(kind: str, label: str) -> str:
    """Spoken noun: 'Timer pasta' / 'Timer' / 'Sveglia risveglio' / 'Sveglia'."""
    if kind == "allarme":
        return f"Sveglia {label}" if label else "Sveglia"
    return f"Timer {label}" if label else "Timer"


class TimerManager:
    """Min-heap of (expiry_mono, id, seconds, label, kind, repeat, at_hm);
    thread-safe.  ``kind`` is "timer" or "allarme"; ``repeat`` marks a daily
    alarm; ``at_hm`` is the (hour, minute) an absolute-time set targeted
    (None for countdowns).  The id sits at index 1 so tuple comparison never
    reaches the fields after it."""

    def __init__(self, max_timers: int = 8) -> None:
        self._heap: list[tuple] = []
        self._next_id = 1
        self._max = max(1, max_timers)
        self._lock = threading.Lock()

    def add(self, seconds: float, label: str = "", kind: str = "timer",
            at_hm: tuple[int, int] | None = None,
            repeat: bool = False) -> tuple[bool, str]:
        seconds = int(round(seconds))
        if seconds < 1 or seconds > MAX_DURATION_S:
            return False, (
                f"Durata non valida: {fmt_duration(seconds)}. "
                "Usa un valore tra 1 secondo e 48 ore."
            )
        label = " ".join(label.split())[:40]
        with self._lock:
            if len(self._heap) >= self._max:
                return False, (
                    f"Limite di {self._max} timer raggiunto — "
                    "annulla prima un timer (timer_cancel)."
                )
            tid = self._next_id
            self._next_id += 1
            heapq.heappush(
                self._heap,
                (time.monotonic() + seconds, tid, float(seconds), label,
                 kind, repeat, at_hm),
            )
        verb = "impostata" if kind == "allarme" else "impostato"
        return True, f"{_what(kind, label)} {verb}: scade tra {fmt_duration(seconds)}."

    def active(self) -> list[dict]:
        """Active timers/alarms sorted by expiry, with remaining seconds."""
        now = time.monotonic()
        with self._lock:
            items = sorted(self._heap)
        return [
            {
                "id": tid,
                "seconds": secs,
                "label": label,
                "kind": kind,
                "repeat": repeat,
                "at_hm": at_hm,
                "remaining": max(0.0, exp - now),
            }
            for exp, tid, secs, label, kind, repeat, at_hm in items
        ]

    @staticmethod
    def _cancel_text(kind: str, label: str) -> str:
        what = _what(kind, label)
        return f"{what} annullata." if kind == "allarme" else f"{what} annullato."

    def cancel(self, tid: int) -> tuple[bool, str]:
        """Cancel by internal id (used for the single-active-timer fallback)."""
        with self._lock:
            for entry in list(self._heap):
                if entry[1] == tid:
                    self._heap.remove(entry)
                    heapq.heapify(self._heap)
                    label, kind = entry[3], entry[4]
                    break
            else:
                return False, "Non esiste un timer con quell'identificativo."
        return True, self._cancel_text(kind, label)

    def cancel_label(self, label: str) -> tuple[bool, str]:
        """Cancel the timer/alarm matching *label* (case-insensitive).

        Exact match first, then substring in either direction; among several
        matches the most recently added wins.  On failure the error lists the
        active labels so the model and the user can recover.
        """
        label = " ".join(label.split())
        if not label:
            return False, "Manca il nome del timer da annullare."
        needle = label.casefold()
        with self._lock:
            entries = sorted(self._heap, key=lambda e: e[1])  # oldest first
            exact = [e for e in entries if e[3].casefold() == needle]
            match = exact[-1] if exact else None
            if match is None:
                partial = [
                    e for e in entries
                    if needle in e[3].casefold() or e[3].casefold() in needle
                ]
                match = partial[-1] if partial else None
            if match is None:
                labels = ", ".join(e[3] or "senza nome" for e in entries)
                if labels:
                    return False, (
                        f"Non esiste un timer chiamato '{label}'. "
                        f"Timer attivi: {labels}."
                    )
                return False, (
                    f"Non esiste un timer chiamato '{label}'. "
                    "Nessun timer attivo."
                )
            self._heap.remove(match)
            heapq.heapify(self._heap)
            stored = match[3] or label
            kind = match[4]
        return True, self._cancel_text(kind, stored)

    def poll_due(self) -> list[dict]:
        """Pop and return every expired timer/alarm, each with ``announce_text``.

        A daily alarm is rescheduled for tomorrow's occurrence at ring time —
        wall-clock math, DST-safe, and the wait is always < 48 h, so the entry
        is pushed straight back onto the heap keeping the same id — until it
        is cancelled; the fired dict carries ``repeat=True`` for it.
        """
        now = time.monotonic()
        due: list[dict] = []
        with self._lock:
            while self._heap and self._heap[0][0] <= now:
                _exp, tid, secs, label, kind, repeat, at_hm = heapq.heappop(self._heap)
                if repeat and at_hm is not None:
                    wall_now = datetime.now()
                    nxt = (wall_now + timedelta(days=1)).replace(
                        hour=at_hm[0], minute=at_hm[1],
                        second=0, microsecond=0)
                    heapq.heappush(
                        self._heap,
                        (time.monotonic() + max(
                            1, (nxt - wall_now).total_seconds()),
                         tid, secs, label, kind, repeat, at_hm),
                    )
                due.append({"id": tid, "seconds": secs, "label": label,
                            "kind": kind, "repeat": repeat, "at_hm": at_hm})
        for t in due:
            what = _what(t["kind"], t["label"])
            if t["kind"] == "allarme":
                t["announce_text"] = f"{what} — è ora!"
            else:
                t["announce_text"] = (
                    f"{what} scaduto — impostato {fmt_duration(t['seconds'])} fa."
                )
        return due

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)


_timers = TimerManager(int(os.environ.get("TIMERS_MAX", "8")))


# --- skill handlers ----------------------------------------------------------

def _set_absolute(args: dict, kind: str) -> SkillResult:
    """Shared implementation of the absolute-time mode (``timer_set`` with an
    ``hour``, and ``alarm_set``): resolve the next occurrence of the clock
    time, schedule it, confirm in Italian."""
    if args.get("seconds") is not None or args.get("minutes") is not None:
        return SkillResult(
            text="Puoi usare o il conto alla rovescia ('seconds'/'minutes') "
                 "o un orario specifico ('hour'), non entrambi.",
            ok=False,
        )
    hour = args["hour"]
    minute = int(args.get("minute") or 0)
    tomorrow = bool(args.get("tomorrow", False))
    repeat = bool(args.get("repeat_daily", False)) and kind == "allarme"
    try:
        target, secs = resolve_target(hour, minute, tomorrow)
    except ValueError as exc:
        return SkillResult(text=f"Orario non valido: {exc}.", ok=False)
    label = str(args.get("label", ""))
    day = "oggi" if target.date() == datetime.now().date() else "domani"
    at = fmt_at_it(hour, minute)
    if kind == "allarme":
        if repeat:
            text = (f"{_what(kind, label)} impostata: suonerà per la prima "
                    f"volta {day} {at}, poi ogni giorno alla stessa ora.")
        else:
            text = f"{_what(kind, label)} impostata: suonerà {day} {at}."
    else:
        text = f"{_what(kind, label)} impostato: suonerà {day} {at}."
    ok, err = _timers.add(secs, label, kind=kind, at_hm=(hour, minute),
                          repeat=repeat)
    if not ok:
        return SkillResult(text=err, ok=False)
    data = {"hour": hour, "minute": minute, "seconds": secs,
            "target_iso": target.isoformat(timespec="seconds")}
    if kind == "allarme":
        data["repeat_daily"] = repeat
    return SkillResult(text=text, ok=True, data=data)


def _timer_set(args: dict) -> SkillResult:
    if args.get("hour") is not None:
        return _set_absolute(args, kind="timer")
    seconds = args.get("seconds")
    minutes = args.get("minutes")
    if seconds is None and minutes is not None:
        seconds = int(round(minutes * 60))
    if seconds is None:
        return SkillResult(
            text="Manca la durata: passa 'seconds' oppure 'minutes' "
                 "(oppure 'hour' per un orario specifico).",
            ok=False,
        )
    ok, text = _timers.add(float(seconds), str(args.get("label", "")))
    return SkillResult(text=text, ok=ok, data={"seconds": seconds})


def _alarm_set(args: dict) -> SkillResult:
    return _set_absolute(args, kind="allarme")


def _timer_list(args: dict) -> SkillResult:
    items = _timers.active()
    if not items:
        return SkillResult(text="Nessun timer o sveglia attivi.")
    parts = []
    for t in items:
        name = t["label"] or "senza nome"
        if t["kind"] == "allarme":
            when = fmt_at_it(*t["at_hm"]) if t["at_hm"] else ""
            every = "ogni giorno " if t["repeat"] else ""
            parts.append(
                f"Sveglia {name} ({every}{when}, "
                f"tra {fmt_duration(t['remaining'])})"
            )
        else:
            parts.append(f"Timer {name} (tra {fmt_duration(t['remaining'])})")
    return SkillResult(text="Attivi: " + ", ".join(parts) + ".")


def _timer_cancel(args: dict) -> SkillResult:
    label = str(args.get("label") or "").strip()
    if not label:
        # No label given: only unambiguous when a single timer is active.
        items = _timers.active()
        if not items:
            return SkillResult(text="Nessun timer attivo.", ok=False)
        if len(items) == 1:
            ok, text = _timers.cancel(items[0]["id"])
            return SkillResult(text=text, ok=ok)
        names = ", ".join(t["label"] or "senza nome" for t in items)
        return SkillResult(
            text=f"Quale timer devo annullare? Attivi: {names}.",
            ok=False,
        )
    ok, text = _timers.cancel_label(label)
    return SkillResult(text=text, ok=ok)


skills.register(Skill(
    name="timer_set",
    description=(
        "Set a timer — either a countdown or a specific time of day. "
        "Countdown: convert the spoken duration to numbers ('dieci minuti' -> "
        "minutes 10, 'un'ora' -> minutes 60).  Specific time: give hour in 24 h "
        "format ('le cinque del pomeriggio' -> hour 17, 'mezzogiorno' -> 12, "
        "'mezzanotte' -> 0) plus optional minute; the system computes whether "
        "that is today or tomorrow — set tomorrow true for 'domani'.  Never "
        "give a duration together with an hour.  Always give a short label "
        "naming the timer ('pasta'): the label is how the user knows and "
        "cancels it — there are no visible numbers.  A ringtone plays on "
        "expiry."
    ),
    args={
        "seconds": {
            "type": "int", "required": False,
            "description": "Countdown duration in seconds (1..172800); alternative to minutes/hour",
        },
        "minutes": {
            "type": "float", "required": False,
            "description": "Countdown duration in minutes; alternative to seconds/hour",
        },
        "hour": {
            "type": "int", "required": False,
            "description": (
                "Specific time of day, 24 h (0-23): 'alle 17' -> 17, "
                "'mezzogiorno' -> 12, 'mezzanotte' -> 0. Use INSTEAD of "
                "seconds/minutes, never together with them"
            ),
        },
        "minute": {
            "type": "int", "required": False,
            "description": (
                "Minutes of the clock time (0-59), only with hour: "
                "'le 17 e mezza' -> hour 17, minute 30"
            ),
        },
        "tomorrow": {
            "type": "bool", "required": False,
            "description": (
                "True for 'domani' ('domani alle 9'): the time is tomorrow "
                "even if today's is still ahead"
            ),
        },
        "label": {
            "type": "str", "required": False,
            "description": (
                "Short name identifying the timer (e.g. 'pasta'); infer it from "
                "the request. The user cancels the timer by this name."
            ),
        },
    },
    handler=_timer_set,
))

skills.register(Skill(
    name="alarm_set",
    description=(
        "Set an alarm (sveglia) for a specific time of day — use this whenever "
        "the user says 'sveglia'; timer_set is for countdowns.  Give hour in "
        "24 h format ('le sette del mattino' -> hour 7, 'mezzogiorno' -> 12, "
        "'mezzanotte' -> 0) plus optional minute; the system computes whether "
        "that is today or tomorrow — set tomorrow true for 'domani'.  Set "
        "repeat_daily true only when the user says 'ogni giorno'/'tutti i "
        "giorni': the alarm then rings every day at that time until cancelled "
        "with timer_cancel.  An optional label names the alarm."
    ),
    args={
        "hour": {
            "type": "int", "required": True,
            "description": "Alarm time, 24 h (0-23): 'le 7 del mattino' -> 7",
        },
        "minute": {
            "type": "int", "required": False,
            "description": "Minutes of the clock time (0-59): 'le 7 e mezza' -> minute 30",
        },
        "tomorrow": {
            "type": "bool", "required": False,
            "description": "True for 'domani' ('domani alle 9')",
        },
        "repeat_daily": {
            "type": "bool", "required": False,
            "description": (
                "True only for 'ogni giorno'/'tutti i giorni': rings daily at "
                "that time until cancelled"
            ),
        },
        "label": {
            "type": "str", "required": False,
            "description": (
                "Short name for the alarm (e.g. 'risveglio'); the user cancels "
                "it by this name"
            ),
        },
    },
    handler=_alarm_set,
))

skills.register(Skill(
    name="timer_list",
    description="List the active timers and alarms by name (label) with remaining time.",
    args={},
    handler=_timer_list,
))

skills.register(Skill(
    name="timer_cancel",
    description=(
        "Cancel a timer or alarm by its label. Call THIS directly when the user "
        "asks to stop, remove or cancel a timer or sveglia — match the label "
        "from timer_list results or conversation history; do not just list the "
        "timers. Omit the label only when exactly one timer/alarm is active."
    ),
    args={
        "label": {
            "type": "str", "required": False,
            "description": "Label of the timer/alarm to cancel, as listed by timer_list",
        },
    },
    handler=_timer_cancel,
))


# --- hooks used by main.py ---------------------------------------------------

def poll_due() -> list[dict]:
    """Expired timers/alarms due for announcement (assistant worker loop)."""
    return _timers.poll_due()


def active_summary() -> str:
    """One-line live state for logs; '' when no timers are active."""
    items = _timers.active()
    if not items:
        return ""
    return ", ".join(
        (t["label"] or "senza nome")
        + f" ({fmt_duration(t['remaining'])} left)"
        for t in items
    )