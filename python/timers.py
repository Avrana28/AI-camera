#!/usr/bin/env python3
"""Timer skills — the reference example of the skills harness (see skills.py).

Three skills are registered on import: ``timer_set``, ``timer_list``,
``timer_cancel``.  The model does the language understanding (it converts
"dieci minuti" to a number itself); this module only schedules, queries and
executes — that is the harness division of labour.

Timers live in this process only (lost on restart), capped by ``TIMERS_MAX``
(default 8 concurrent, 1 s .. 24 h each).  The assistant worker calls
``poll_due()`` every ~250 ms; on expiry it plays a ringtone (first audio file
in ``python/ringtones/`` or the ``TIMER_SOUND`` override) on the PC, falling
back to speaking ``announce_text`` through the normal TTS path when no
ringtone file is found.

Timers are identified by their **label**, never by an internal number: the
ids count up forever and mean nothing to the user, so no spoken text carries
one — ``timer_cancel`` matches by label instead.

Spoken result texts are in Italian — this assistant is tuned for Italian;
a skill author may choose any language.
"""

from __future__ import annotations

import heapq
import os
import threading
import time

import skills
from skills import Skill, SkillResult

MAX_DURATION_S = 24 * 3600  # 24 h sanity cap per timer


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


class TimerManager:
    """Min-heap of (expiry_mono, id, seconds, label); thread-safe."""

    def __init__(self, max_timers: int = 8) -> None:
        self._heap: list[tuple[float, int, float, str]] = []
        self._next_id = 1
        self._max = max(1, max_timers)
        self._lock = threading.Lock()

    def add(self, seconds: float, label: str = "") -> tuple[bool, str]:
        seconds = int(round(seconds))
        if seconds < 1 or seconds > MAX_DURATION_S:
            return False, (
                f"Durata non valida: {fmt_duration(seconds)}. "
                "Usa un valore tra 1 secondo e 24 ore."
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
                (time.monotonic() + seconds, tid, float(seconds), label),
            )
        what = f"Timer {label}" if label else "Timer"
        return True, f"{what} impostato: scade tra {fmt_duration(seconds)}."

    def active(self) -> list[dict]:
        """Active timers sorted by expiry, with remaining seconds."""
        now = time.monotonic()
        with self._lock:
            items = sorted(self._heap)
        return [
            {
                "id": tid,
                "seconds": secs,
                "label": label,
                "remaining": max(0.0, exp - now),
            }
            for exp, tid, secs, label in items
        ]

    def cancel(self, tid: int) -> tuple[bool, str]:
        """Cancel by internal id (used for the single-active-timer fallback)."""
        with self._lock:
            for entry in list(self._heap):
                if entry[1] == tid:
                    self._heap.remove(entry)
                    heapq.heapify(self._heap)
                    label = entry[3]
                    break
            else:
                return False, "Non esiste un timer con quell'identificativo."
        what = f"Timer {label}" if label else "Timer"
        return True, f"{what} annullato."

    def cancel_label(self, label: str) -> tuple[bool, str]:
        """Cancel the timer matching *label* (case-insensitive).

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
        return True, f"Timer {stored} annullato."

    def poll_due(self) -> list[dict]:
        """Pop and return every expired timer, each with ``announce_text``."""
        now = time.monotonic()
        due: list[dict] = []
        with self._lock:
            while self._heap and self._heap[0][0] <= now:
                _exp, tid, secs, label = heapq.heappop(self._heap)
                due.append({"id": tid, "seconds": secs, "label": label})
        for t in due:
            what = f"Timer {t['label']}" if t["label"] else "Timer"
            t["announce_text"] = (
                f"{what} scaduto — impostato {fmt_duration(t['seconds'])} fa."
            )
        return due

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)


_timers = TimerManager(int(os.environ.get("TIMERS_MAX", "8")))


# --- skill registrations ----------------------------------------------------

def _timer_set(args: dict) -> SkillResult:
    seconds = args.get("seconds")
    minutes = args.get("minutes")
    if seconds is None and minutes is not None:
        seconds = int(round(minutes * 60))
    if seconds is None:
        return SkillResult(
            text="Manca la durata: passa 'seconds' oppure 'minutes'.", ok=False
        )
    ok, text = _timers.add(float(seconds), str(args.get("label", "")))
    return SkillResult(text=text, ok=ok, data={"seconds": seconds})


def _timer_list(args: dict) -> SkillResult:
    items = _timers.active()
    if not items:
        return SkillResult(text="Nessun timer attivo.")
    parts = [
        (t["label"] or "senza nome")
        + f" (tra {fmt_duration(t['remaining'])})"
        for t in items
    ]
    return SkillResult(text="Timer attivi: " + ", ".join(parts) + ".")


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
        "Set a timer. Convert the user's spoken duration to a number "
        "('dieci minuti' -> seconds 600 or minutes 10). Always give it a short "
        "label naming the timer ('pasta'): the label is how the user knows and "
        "cancels the timer — there are no visible numbers. A ringtone plays on "
        "expiry."
    ),
    args={
        "seconds": {
            "type": "int", "required": False,
            "description": "Total duration in seconds (1..86400)",
        },
        "minutes": {
            "type": "float", "required": False,
            "description": "Duration in minutes (alternative to seconds)",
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
    name="timer_list",
    description="List the active timers by name (label) with remaining time.",
    args={},
    handler=_timer_list,
))

skills.register(Skill(
    name="timer_cancel",
    description=(
        "Cancel a timer by its label. Call THIS directly when the user asks to "
        "stop, remove or cancel a timer — match the label from timer_list "
        "results or conversation history; do not just list the timers. Omit the "
        "label only when exactly one timer is active."
    ),
    args={
        "label": {
            "type": "str", "required": False,
            "description": "Label of the timer to cancel, as listed by timer_list",
        },
    },
    handler=_timer_cancel,
))


# --- hooks used by main.py ---------------------------------------------------

def poll_due() -> list[dict]:
    """Expired timers due for announcement (assistant worker loop)."""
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