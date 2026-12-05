"""Lookup-table router: tag a job's type, pick the cheapest model that is accurate enough for it."""
import re
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from rightsize.config import LARGE
from rightsize.energy import EnergyMeter
from rightsize.questions import TYPES, build_prompt, extract_answer

_MC = [re.compile(rf"(?:^|\s){l}[).]") for l in "ABCD"]
_EXTRACT = re.compile(r"according to the (?:passage|text)|from the (?:text|passage)|in the passage|^passage:",
                      re.I | re.M)
_CLASSIFY = re.compile(r"\bsentiment\b|\bclassify\b|\bcategor|\bone of:|positive or negative", re.I)
_MATH_CUE = re.compile(r"how many|how much|\btotal\b|\bcost|\beach\b|\bper\b|[+×÷*/]|\d\s*-\s*\d", re.I)


def tag(text: str) -> str:
    """Guess a job's type with simple rules. Anything unrecognised is 'other'."""
    if all(p.search(text) for p in _MC):
        return "mc"
    if _EXTRACT.search(text):
        return "extract"
    if _CLASSIFY.search(text):
        return "classify"
    if re.search(r"\d", text) and _MATH_CUE.search(text):
        return "math"
    return "other"


def choose_model(table: pd.DataFrame, q_type: str, bar: float = 0.9) -> str:
    """Among models at or above the accuracy bar for this type, the lowest energy per correct
    answer. No qualifying model, an unknown type, or 'other' -> the large model."""
    rows = table[(table["type"] == q_type) & (table["accuracy"] >= bar)]
    if q_type == "other" or rows.empty:
        return LARGE
    return rows.sort_values("joules_per_correct").iloc[0]["model"]


@dataclass
class JobResult:
    text: str
    q_type: str
    model: str
    answer: str
    output: str
    joules: float
    seconds: float
    baseline_joules: float | None  # the large model's measured average for this type; None for 'other'
    saved_joules: float | None
    load_seconds: float = 0.0


def _baseline(table: pd.DataFrame, q_type: str) -> float | None:
    rows = table[(table["type"] == q_type) & (table["model"] == LARGE)]
    if q_type == "other" or rows.empty:
        return None
    return float(rows.iloc[0]["joules_per_job"])


def run_job(text: str, q_type: str | None, table: pd.DataFrame, bar: float,
            gen: Callable[[str, str], str], meter: EnergyMeter,
            ensure_loaded: Callable[[str], float] = lambda m: 0.0) -> JobResult:
    q_type = q_type or tag(text)
    model = choose_model(table, q_type, bar)
    load_s = ensure_loaded(model)  # model switch time is reported, not counted as job energy
    with meter.measure() as m:
        out = gen(model, build_prompt(q_type, text))
    answer = extract_answer(q_type, out) if q_type in TYPES else out.strip()
    base = _baseline(table, q_type)
    saved = base - m.joules if base is not None else None
    return JobResult(text, q_type, model, answer, out, m.joules, m.seconds, base, saved, load_s)
