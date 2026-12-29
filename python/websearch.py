#!/usr/bin/env python3
"""Web search skill — the local searXNG instance as a model tool.

The assistant can answer "cerca le ultime notizie sul meteo" or research
questions by querying the user's own searXNG endpoint (standard JSON API:
``GET {SEARXNG_URL}/search?q=...&format=json``) instead of guessing from
training data.

Search results are *material*, not a spoken answer: a raw result list
(titles, snippets, URLs) would be unreadable over TTS.  So the handler
returns the top hits as a compact numbered digest and sets
``SkillResult.followup=True`` — the assistant then makes one follow-up LLM
call ("summarise these results for the user") and speaks that summary.
The summary is what lands in conversation history, so follow-ups
("e più dettagli?") stay grounded; if the model needs more it can search
again.

Config:
- ``SEARXNG_URL`` — base URL of the searXNG instance
  (default ``http://127.0.0.1:8888``).

Spoken fallback texts are in Italian — this assistant is tuned for Italian;
a skill author may choose any language.
"""

from __future__ import annotations

import os

import requests

import skills

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888").rstrip("/")

# (connect, read) timeout — a cold search-engine cache can be slow.
SEARCH_TIMEOUT_S = (5, 15)

# Digest shaping: the follow-up prompt must stay small (the model has to
# summarise it), so snippets are truncated and the result count clamped.
SNIPPET_MAX_CHARS = 350
TITLE_MAX_CHARS = 120
MAX_RESULTS_DEFAULT = 5
MAX_RESULTS_CAP = 10

_VALID_CATEGORIES = ("general", "news", "images", "videos", "map")
_VALID_TIME_RANGES = ("day", "week", "month", "year")
# The model sometimes emits natural phrasings ("today", "last week" —
# observed live) — map them onto searXNG's four freshness buckets.
_TIME_RANGE_ALIASES = {
    "today": "day", "oggi": "day", "24h": "day",
    "last_week": "week", "settimana": "week",
    "last_month": "month", "mese": "month",
    "last_year": "year", "anno": "year",
}


# --------------------------------------------------------------------------
# searXNG plumbing (pure enough to test without a network)
# --------------------------------------------------------------------------

def _clean(text: str, limit: int) -> str:
    """Collapse whitespace and truncate to ``limit`` chars, word-safe."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:  # don't end mid-word
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:.") + "…"


def fetch_results(query: str, category: str = "general",
                  time_range: str | None = None,
                  base_url: str | None = None,
                  timeout=SEARCH_TIMEOUT_S) -> list:
    """Query searXNG and return its raw ``results`` list (may be empty).

    Raises ``requests.RequestException`` on transport failures and
    ``ValueError`` on an unexpected response shape; the skill handler maps
    both onto honest Italian error texts.
    """
    base = (base_url or SEARXNG_URL).rstrip("/")
    params = {"q": query, "format": "json", "categories": category}
    if time_range:
        params["time_range"] = time_range
    r = requests.get(f"{base}/search", params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        raise ValueError("unexpected searXNG response (no results list)")
    return results


def format_digest(query: str, results: list,
                  max_results: int = MAX_RESULTS_DEFAULT) -> str:
    """Numbered plain-text digest of the top results — the follow-up prompt
    material.  URLs stay in (the model may cite sources in its summary),
    snippets are truncated so the whole digest fits comfortably in a prompt.
    Returns "" when no usable result survives (caller: honest error text).
    """
    lines = [f"Web search results for: {query}", ""]
    n = 0
    for item in results[:max_results]:
        if not isinstance(item, dict):
            continue
        n += 1
        title = _clean(str(item.get("title") or ""), TITLE_MAX_CHARS) or "(senza titolo)"
        snippet = _clean(str(item.get("content") or ""), SNIPPET_MAX_CHARS)
        url = str(item.get("url") or "").strip()
        when = str(item.get("publishedDate") or "").strip()
        line = f"{n}. {title}"
        if snippet:
            line += f" — {snippet}"
        if url:
            line += f" [{url}]"
        if when:
            line += f" ({when})"
        lines.append(line)
    if n == 0:
        return ""
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Skill: web_search
# --------------------------------------------------------------------------

def _web_search(args: dict) -> skills.SkillResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return skills.SkillResult(text="Nessuna query di ricerca fornita.", ok=False)

    category = str(args.get("category") or "").strip().lower()
    if category not in _VALID_CATEGORIES:
        category = "general"
    time_range = str(args.get("time_range") or "").strip().lower()
    time_range = _TIME_RANGE_ALIASES.get(time_range, time_range)
    if time_range not in _VALID_TIME_RANGES:
        time_range = None  # absent/invalid -> no freshness filter
    try:
        count = int(args.get("max_results") or MAX_RESULTS_DEFAULT)
    except (TypeError, ValueError):
        count = MAX_RESULTS_DEFAULT
    count = max(1, min(count, MAX_RESULTS_CAP))

    try:
        results = fetch_results(query, category=category, time_range=time_range)
    except requests.RequestException:
        return skills.SkillResult(
            text="Il servizio di ricerca non risponde. Riprova più tardi.",
            ok=False,
        )
    except ValueError as exc:
        return skills.SkillResult(
            text=f"Risposta di ricerca non valida: {exc}.", ok=False
        )

    digest = format_digest(query, results, max_results=count)
    if not digest:
        return skills.SkillResult(
            text=f"Nessun risultato per '{query}'.", ok=False
        )
    return skills.SkillResult(
        text=digest,
        ok=True,
        data={"query": query, "results": results[:count]},
        followup=True,  # assistant: summarise via a follow-up LLM call
    )


skills.register(skills.Skill(
    name="web_search",
    description=(
        "Search the web through the local searXNG instance. Use it for "
        "news ('ultime notizie su ...', 'cerca le ultime notizie'), "
        "current events, or any research/factual question whose answer "
        "may have changed since your training data. The results are "
        "summarised for the user automatically."
    ),
    args={
        "query": {
            "type": "str",
            "required": True,
            "description": "Search terms — Italian when the user speaks "
                           "Italian ('ultime notizie meteo Italia').",
        },
        "category": {
            "type": "str",
            "required": False,
            "description": "'news' for news queries; omit for a general "
                           "web search.",
        },
        "time_range": {
            "type": "str",
            "required": False,
            "description": "Recency filter: 'day', 'week', 'month' or "
                           "'year' — for news, 'oggi' -> day.",
        },
        "max_results": {
            "type": "int",
            "required": False,
            "description": "How many results to consider (1-10, "
                           "default 5).",
        },
    },
    handler=_web_search,
))