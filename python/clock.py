#!/usr/bin/env python3
"""Clock skill — time and date awareness for the assistant.

The model has no internal clock, so "che ore sono?" would otherwise be a
hallucination (or an honest "non lo so").  Two complementary pieces give it
time awareness:

- the ``current_time`` skill (registered here) returns the exact local time
  and date as one spoken-Italian sentence; the model calls it whenever the
  user asks what time it is;
- ``prompt_date_line()`` adds a *day-granularity* "Today is …" line to the
  system prompt (main.build_system_prompt), so the model can also answer
  date-only questions and do date arithmetic ("quanto manca a Capodanno?")
  without a skill call.  Day granularity keeps the prompt prefix stable for
  the whole day — a per-minute timestamp would change the system prompt on
  every request and bust the llama.cpp KV-cache prefix each time.

Both follow the host's local timezone (Europe/Rome here), so the assistant
tells the time where it actually is.

Spoken texts are in Italian — this assistant is tuned for Italian; a skill
author may choose any language.  The prompt line is in English to match the
base system prompt.
"""

from __future__ import annotations

import time

import skills
from skills import Skill, SkillResult

_WEEKDAYS_IT = ("lunedì", "martedì", "mercoledì", "giovedì",
                "venerdì", "sabato", "domenica")          # tm_wday: Monday=0
_MONTHS_IT = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
              "luglio", "agosto", "settembre", "ottobre", "novembre",
              "dicembre")
_WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday")
_MONTHS_EN = ("January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November",
              "December")


def fmt_time_it(hour: int, minute: int) -> str:
    """Italian spoken clock time, 24 h: (16, 55) -> 'Sono le 16 e 55'.

    Special cases: mezzanotte/mezzogiorno, 'È l'una' for one o'clock,
    'in punto' on the hour.  Digits (not words) match the style of
    timers.fmt_duration, and Piper reads them naturally.
    """
    if hour == 0:
        return "È mezzanotte" if minute == 0 else f"È mezzanotte e {minute}"
    if hour == 12:
        return "È mezzogiorno" if minute == 0 else f"Sono le 12 e {minute}"
    if hour == 1:
        return "È l'una in punto" if minute == 0 else f"È l'una e {minute}"
    if minute == 0:
        return f"Sono le {hour} in punto"
    return f"Sono le {hour} e {minute}"


def fmt_date_it(t: time.struct_time) -> str:
    """Italian date: 'martedì 29 dicembre 2026' (t.tm_wday: Monday=0)."""
    return (f"{_WEEKDAYS_IT[t.tm_wday]} {t.tm_mday} "
            f"{_MONTHS_IT[t.tm_mon - 1]} {t.tm_year}")


def prompt_date_line(now: time.struct_time | None = None) -> str:
    """Day-granularity date line for the system prompt.

    Stable for the whole day on purpose (see module docstring); ``now`` is
    injectable for tests.
    """
    t = now or time.localtime()
    return (f"Today is {_WEEKDAYS_EN[t.tm_wday]}, "
            f"{_MONTHS_EN[t.tm_mon - 1]} {t.tm_mday}, {t.tm_year}.")


# --- skill registration ------------------------------------------------------

def _current_time(args: dict) -> SkillResult:
    t = time.localtime()
    text = f"{fmt_time_it(t.tm_hour, t.tm_min)}, {fmt_date_it(t)}."
    return SkillResult(
        text=text,
        data={
            "hour": t.tm_hour,
            "minute": t.tm_min,
            "iso": f"{t.tm_year:04d}-{t.tm_mon:02d}-{t.tm_mday:02d}",
        },
    )


skills.register(Skill(
    name="current_time",
    description=(
        "Get the current local time and date. Call this when the user asks "
        "what time it is or what the time is — the system prompt only "
        "contains today's date, never the clock time, so this is the only "
        "way to know the hour. The result is spoken directly and already "
        "answers in full Italian."
    ),
    args={},
    handler=_current_time,
))