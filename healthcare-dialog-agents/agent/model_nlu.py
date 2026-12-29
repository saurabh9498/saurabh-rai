"""
Model-based understanding: an LLM fills the same Frame the rule-based reader fills.

The model gets redacted text only and must answer with JSON. Every field is validated
against a fixed set of allowed values before the dialog manager sees it, so a model that
returns an unexpected department, a malformed date or extra fields cannot steer the
agent - the output is dropped and the agent asks again. A "yes", which triggers a booking
or cancellation, also has to pass a local negation check.

`complete` is any callable prompt -> text. In production it points at an on-prem
endpoint (NVIDIA NIM or a TensorRT-LLM server, OpenAI-compatible). The tests drive it with
a stand-in that records prompts, which is how "no identifiers reach the model" is checked.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Callable

from .clinic import DEPARTMENTS
from .nlu import Frame, is_urgent, understand

PROMPT = """You read one message from a patient talking to a clinic's scheduling assistant
and extract scheduling details. Identifiers have been replaced with placeholders like
[NAME_1]; never try to guess them. Today is {weekday} {today}.
What the assistant just did: {context}

Reply with JSON only, with exactly these keys. Use null or false for anything the message
does not clearly say - most messages set only one or two keys.
  "intent":     "book" if they want a new appointment, "cancel" if they want to cancel one, else null
  "department": one of {departments}, or null
  "date":       the requested day as YYYY-MM-DD (a weekday name means its next occurrence after today), or null
  "part":       "morning" or "afternoon" if they say so, else null
  "choice":     1, 2 or 3 if they pick one of the options offered to them, else null
  "yes":        true only if they clearly agree to go ahead with what was proposed
  "no":         true if they decline, reject or correct what was proposed
  "human":      true only if they ask to speak to a person or staff member

Message: {text}"""


# The dialog stage tells the model what the patient is answering. It carries no PHI.
CONTEXT = {
    "verify": "asked for their full name and date of birth",
    "collect": "asked what appointment they need",
    "offer": "offered numbered appointment options (1, 2, 3) for them to pick from",
    "confirm": "asked them to confirm the proposed appointment with yes or no",
}


def model_understand(complete: Callable[[str], str]) -> Callable[..., Frame]:
    def nlu(text: str, today: dt.date, stage: str | None = None) -> Frame:
        f = Frame()
        # Safety is never delegated to the model: urgent wording is matched directly.
        f.urgent = is_urgent(text)
        raw = complete(PROMPT.format(weekday=today.strftime("%A"), today=today.isoformat(),
                                     context=CONTEXT.get(stage, "started the conversation"),
                                     departments=sorted(DEPARTMENTS), text=text))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return f
        if not isinstance(data, dict) or set(data) - {"intent", "department", "date", "part", "choice", "yes", "no", "human"}:
            return f
        if data.get("intent") in ("book", "cancel"):
            f.intent = data["intent"]
        if data.get("department") in DEPARTMENTS:
            f.department = data["department"]
        if data.get("part") in ("morning", "afternoon"):
            f.part = data["part"]
        if data.get("choice") in (1, 2, 3):
            f.choice = data["choice"] - 1
        try:
            d = dt.date.fromisoformat(data["date"]) if data.get("date") else None
            f.day = d if d and today < d <= today + dt.timedelta(days=90) else None
        except (TypeError, ValueError):
            pass
        # Dates and option numbers are parsed, not generated: when the deterministic parser
        # finds one ("Tuesday", "3/24", "the first one"), it wins; the model fills in only
        # what the parser cannot read ("the 24th"). Models are unreliable at date arithmetic
        # and missed "the first one" in the evaluation.
        rules = understand(text, today)
        f.day = rules.day or f.day
        f.choice = rules.choice if rules.choice is not None else f.choice
        f.yes, f.no, f.human = (data.get(k) is True for k in ("yes", "no", "human"))
        # A yes books or cancels, so the model cannot give one alone: it must not also say
        # no, and the rule-based reader must not find a no or a negation in the message
        # ("no", "other one", "don't", "wait"). Errs towards asking again.
        if f.yes and (f.no or rules.no):
            f.yes, f.no = False, True
        return f
    return nlu
