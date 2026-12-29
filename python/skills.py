#!/usr/bin/env python3
"""Skills harness — executable actions the voice assistant's LLM can invoke.

The standard (v1)
-----------------
Every capability the assistant has is a ``Skill``:

- ``name``        — unique id, lower snake_case (``timer_set``)
- ``description`` — one line: what it does and when the model should use it
- ``args``        — ``{arg_name: {"type": "int"|"float"|"str"|"bool",
                    "required": bool, "description": str}}``
- ``handler``     — ``fn(args: dict) -> SkillResult``; ``text`` is what the
                    user hears/reads, ``ok`` says whether it worked

The whole registry is rendered into the system prompt automatically
(``render_prompt()``), so the model always knows what it can do without any
manual prompt editing.  Adding a skill = write a module, ``skills.register()``
it, import it from ``main.py`` (see ``timers.py`` for a complete example).

Invocation protocol (model -> assistant)
----------------------------------------
The model acts by emitting exactly one invocation in its reply, on its own
line::

    SKILL: {"name": "timer_set", "args": {"seconds": 600, "label": "pasta"}}

``TOOL:`` is accepted as an alias, and a fenced ```json block, a bare
``{"skill": ...}`` object, or a leaked native tool-call block
(``<function=name>...</function>``, with JSON or ``<parameter=>`` tag args)
are parsed as fallbacks — single quotes and trailing commas are tolerated
(all observed live from Qwen-family templates).  ``parse_skill_call()``
returns ``(name, args, rest)`` where ``rest`` is the reply with the
invocation removed (the model's optional accompanying sentence).  Only the
first invocation per turn is used.

Execution protocol (assistant -> model/user)
--------------------------------------------
``execute()`` validates/coerces the args, runs the handler, and turns any
failure (unknown skill, bad args, exception) into an honest ``SkillResult``
that gets spoken to the user — the assistant never pretends an action ran.
The result text is also what goes into conversation history, so follow-ups
("e quel timer?") keep working.  A skill whose result is *material* rather
than a spoken answer (web search hits) sets ``SkillResult.followup=True``:
the assistant then asks the model for a one-shot summary of ``text`` and
speaks that summary instead.

Design notes
------------
- The skills prompt section is STATIC (rendered once per request from the
  registry, which never changes at runtime): live state like "active timers"
  is intentionally NOT embedded, to keep the prompt prefix stable for the
  llama.cpp KV cache.  The model queries state through skills (``timer_list``).
- One skill call per turn.  Chained actions ("set X then list") cost two
  utterances — acceptable for a voice interface, and keeps the protocol
  unambiguous.
"""

from __future__ import annotations

import ast
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable


# --------------------------------------------------------------------------
# Data model + registry
# --------------------------------------------------------------------------

@dataclass
class SkillResult:
    """Outcome of one skill invocation; ``text`` is what the user hears.

    ``followup=True`` marks ``text`` as *material* (e.g. search results)
    instead of a spoken answer: the assistant feeds it back to the model
    for a one-shot summarisation and speaks that summary, so raw result
    lists never reach TTS.  The summary is what goes into history.
    """

    text: str
    ok: bool = True
    data: dict = field(default_factory=dict)
    followup: bool = False


@dataclass
class Skill:
    name: str
    description: str  # one line: what it does + when the model should use it
    args: dict        # arg name -> {"type", "required", "description"}
    handler: Callable[[dict], SkillResult]

    def signature(self) -> str:
        parts = [
            arg if spec.get("required", False) else f"{arg}?"
            for arg, spec in self.args.items()
        ]
        return f"{self.name}({', '.join(parts)})"


_REGISTRY: dict[str, Skill] = {}
_registry_lock = threading.Lock()


def register(skill: Skill) -> None:
    """Add a skill to the registry (raises on duplicate name)."""
    with _registry_lock:
        if skill.name in _REGISTRY:
            raise ValueError(f"duplicate skill name: {skill.name}")
        _REGISTRY[skill.name] = skill


def get(name: str) -> Skill | None:
    return _REGISTRY.get(name)


def all_skills() -> list[Skill]:
    return sorted(_REGISTRY.values(), key=lambda s: s.name)


# --------------------------------------------------------------------------
# Prompt rendering — the "standard" the model sees
# --------------------------------------------------------------------------

def render_prompt() -> str:
    """System-prompt section describing the protocol + every registered skill.

    Returns "" when no skills are registered (the section is then omitted).
    """
    skills_list = all_skills()
    if not skills_list:
        return ""
    example = (
        'SKILL: {"name": "' + skills_list[0].name
        + '", "args": {...}}'
    )
    lines = [
        "## Skills — actions you can perform",
        "",
        "When the user asks you to DO something in this list, invoke the skill",
        "by replying with a line of exactly this form (valid JSON inside):",
        "",
        example,
        "",
        "Rules:",
        "- The SKILL line goes on its own line. You may write one short sentence",
        "  before it, but the skill's result is what the user will hear.",
        "- Reply in the language the user speaks (Italian by default) — including",
        "  any sentence you write around a SKILL line.",
        "- Never write, predict, or simulate the result of a skill call — the",
        "  system executes the skill and speaks the real result for you.",
        "- Never claim an action succeeded unless a skill call actually returned",
        "  success in this conversation.",
        '- Convert spoken durations to numbers yourself ("dieci minuti" -> 600',
        '  seconds; "un\'ora e mezza" -> 5400).',
        "- Never invent skill names or arguments. If a skill call fails, tell the",
        "  user honestly.",
        "- For questions or chat, answer normally — do not invoke a skill.",
        "- Never answer from memory about live state (active timers, their",
        "  remaining time, the current clock time, …): call the relevant",
        "  skill to check first.",
        "",
        "Available skills:",
    ]
    for s in skills_list:
        lines.append(f"- {s.signature()} — {s.description}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Invocation parsing
# --------------------------------------------------------------------------

# SKILL: {...} / TOOL: {...}, optionally with a bare name instead of the
# JSON "name" key:  SKILL: timer_set {"seconds": 600}
_SKILL_LINE_RE = re.compile(
    r"(?im)^\s*(?:SKILL|TOOL)\s*:\s*(?:(\w+)\s*)?(\{.*\})?\s*$"
)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)```", re.DOTALL)
# Objects with at most one level of nested braces (skill invocations wrap a
# flat arg map); deeper nesting would need a real parser — not worth it here.
_OBJECT_RE = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}")
# Fallback for models whose chat template leaks native tool-call syntax
# instead of the SKILL line (observed live: Qwen-style blocks). The name is
# the skill name; args come from JSON inside, or from Qwen3
# <parameter=key>value</parameter> tags, or are empty.
_TOOL_CALL_RE = re.compile(
    r"<function\s*=\s*(\w+)\s*>?(.*?)</function>", re.DOTALL
)
# Qwen3-family native tool-call leak in double braces:
# {{function_call=name({"k": "v"})}} — observed live from the deployed
# Qwen4-35B template when it ignores the SKILL: protocol.  The JSON body
# (if any) is the argument map, exactly like the bare-name form.
_FUNC_CALL_RE = re.compile(
    r"\{\{\s*(?:function_call|function)\s*=\s*(\w+)\s*\((.*?)\)\s*\}\}",
    re.DOTALL,
)
# Same family, colon form: {{name: {"k": "v"}}} (also observed live).
# Only accepted for registered skill names, so template artefacts like
# {{agent_response: ...}} stay ignored.
_NAMED_BRACE_RE = re.compile(
    r"\{\{\s*(\w+)\s*:\s*(\{.*\})\s*\}\}", re.DOTALL
)
_PARAM_RE = re.compile(r"<parameter\s*=\s*(\w+)\s*>(.*?)</parameter>", re.DOTALL)


def _loads_lenient(candidate: str) -> Any:
    """json.loads, tolerating trailing commas and single-quoted strings."""
    text = candidate.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", text))
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(text)  # single quotes, True/False/None
    except Exception:  # noqa: BLE001
        return None


def parse_skill_call(text: str) -> tuple[str, dict, str] | None:
    """Find one skill invocation in *text*; return (name, args, rest) or None.

    Accepted forms, in priority order:
      1. ``SKILL: {"name": "x", "args": {...}}`` (``TOOL:`` also works)
      2. ``SKILL: x`` or ``SKILL: x {...}`` (bare name, optional JSON args)
      3. a fenced ```json block whose object has ``name``/``skill`` (+``args``)
      4. a bare ``{"skill": "x", ...}`` object anywhere in the text
      5. a leaked ``{{function_call=name({...})}}`` / ``{{name: {...}}}``
         native tool-call block (Qwen3/4-family template; the JSON body is
         the argument map — the colon form only for registered skill names)

    ``rest`` is the reply with the invocation removed.  Only the first
    invocation found is returned (one skill per turn).
    """
    if not text or not text.strip():
        return None
    candidates: list[tuple[str, str | None, tuple[int, int]]] = []
    for m in _SKILL_LINE_RE.finditer(text):
        candidates.append((m.group(2) or "", m.group(1), m.span()))
    for m in _JSON_BLOCK_RE.finditer(text):
        candidates.append((m.group(1), None, m.span()))
    for m in _TOOL_CALL_RE.finditer(text):
        candidates.append((m.group(2) or "", m.group(1), m.span()))
    for m in _FUNC_CALL_RE.finditer(text):
        candidates.append((m.group(2) or "", m.group(1), m.span()))
    for m in _NAMED_BRACE_RE.finditer(text):
        if get(m.group(1)):  # registered names only (template artefacts out)
            candidates.append((m.group(2), m.group(1), m.span()))
    for m in _OBJECT_RE.finditer(text):
        candidates.append((m.group(0), None, m.span()))

    for raw, bare_name, span in candidates:
        obj = _loads_lenient(raw) if raw.strip() else None
        if obj is None and bare_name:
            # Bare name with no usable JSON body: either the bare-name SKILL
            # form ("SKILL: timer_list") or a native tool-call block whose
            # body carries Qwen3 <parameter=key>value</parameter> tags. Accept
            # only for skills that actually exist (validate via the registry).
            if not get(bare_name.strip()):
                continue
            tag_args = {k: v.strip() for k, v in _PARAM_RE.findall(raw)}
            rest = (text[: span[0]] + text[span[1]:]).strip()
            return bare_name.strip(), tag_args, rest
        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or obj.get("skill") or bare_name
        if not isinstance(name, str) or not name.strip():
            continue
        args = obj.get("args") or obj.get("arguments")
        if args is None and bare_name and "name" not in obj and "skill" not in obj:
            # bare-name form: SKILL: timer_set {"seconds": 60} — the JSON
            # object IS the argument map (no "args" wrapper)
            args = obj
        if not isinstance(args, dict):
            args = {}
        rest = (text[: span[0]] + text[span[1]:]).strip()
        return name.strip(), args, rest
    return None


# --------------------------------------------------------------------------
# Argument validation + dispatch
# --------------------------------------------------------------------------

def _coerce(value: Any, typ: str) -> Any | None:
    if typ == "int":
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            return None
    if typ == "float":
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    if typ == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on", "si", "sì")
        return bool(value)
    # "str" (and any unknown type): stringify non-null scalars
    if value is None:
        return None
    return str(value)


def validate_args(skill: Skill, args: dict) -> tuple[dict, list[str]]:
    """Coerce model-supplied args to the skill's declared types.

    Returns (clean_args, errors).  Unknown keys are dropped silently; a wrong
    type or a missing required argument produces a human-readable error (the
    model can retry with corrected values on the next turn).
    """
    clean: dict = {}
    errors: list[str] = []
    for arg, spec in skill.args.items():
        if arg not in args or args[arg] is None:
            if spec.get("required", False):
                errors.append(f"missing required argument '{arg}'")
            continue
        value = _coerce(args[arg], spec.get("type", "str"))
        if value is None:
            errors.append(
                f"argument '{arg}' must be a {spec.get('type', 'str')}, "
                f"got {args[arg]!r}"
            )
            continue
        clean[arg] = value
    return clean, errors


def execute(name: str, args: dict) -> SkillResult:
    """Run one skill by name; never raises — failures become honest results."""
    skill = get(name)
    if skill is None:
        known = ", ".join(s.name for s in all_skills()) or "(none)"
        return SkillResult(
            text=f"Skill sconosciuta: {name}. Skill disponibili: {known}.",
            ok=False,
        )
    clean, errors = validate_args(skill, args or {})
    if errors:
        return SkillResult(
            text="Argomenti non validi: " + "; ".join(errors) + ".", ok=False
        )
    try:
        result = skill.handler(clean)
    except Exception as exc:  # noqa: BLE001
        return SkillResult(text=f"Errore nell'esecuzione di {name}: {exc}", ok=False)
    if not isinstance(result, SkillResult):
        result = SkillResult(text=str(result))
    return result