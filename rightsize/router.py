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


def meets_bar(table: pd.DataFrame, q_type: str, bar: float) -> bool:
    """Whether any measured model reaches the accuracy bar for this type."""
    return bool(((table["type"] == q_type) & (table["accuracy"] >= bar)).any())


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
    bar: float = 0.9  # the accuracy bar the job was routed with


def _baseline(table: pd.DataFrame, q_type: str) -> float | None:
    rows = table[(table["type"] == q_type) & (table["model"] == LARGE)]
    if q_type == "other" or rows.empty:
        return None
    return float(rows.iloc[0]["joules_per_job"])


def run_job(text: str, q_type: str | None, table: pd.DataFrame, bar: float,
            gen: Callable[[str, str], str], meter: EnergyMeter,
            ensure_loaded: Callable[[str], float] = lambda m: 0.0,
            check_gpu: Callable[[str], None] = lambda m: None) -> JobResult:
    q_type = q_type or tag(text)
    model = choose_model(table, q_type, bar)
    load_s = ensure_loaded(model)  # model switch time is reported, not counted as job energy
    check_gpu(model)  # refuse to measure a model partly offloaded to the CPU (it would under-read)
    with meter.measure() as m:
        out = gen(model, build_prompt(q_type, text))
    answer = extract_answer(q_type, out) if q_type in TYPES else out.strip()
    base = _baseline(table, q_type)
    if base is None:
        saved = None
    else:
        saved = 0.0 if model == LARGE else base - m.joules  # on the large model, routing saved nothing
    return JobResult(text, q_type, model, answer, out, m.joules, m.seconds, base, saved, load_s, bar)


PRECISE_MIN_S = 1.0  # the GPU energy counter ticks ~0.1 s; single jobs shorter than this read 2-3x high or low


@dataclass
class Headline:
    joules: float
    baseline_joules: float | None  # what the large model would have used for this job; itself if it ran there
    saved_joules: float | None
    from_table: bool  # True: the routed model's measured average for this type stands in for a too-short reading


def headline(r: JobResult, table: pd.DataFrame, min_seconds: float = PRECISE_MIN_S) -> Headline:
    """The energy figures to show and total for one job. Jobs shorter than min_seconds use the routed
    model's table average for the type (block-measured, reliable); longer jobs keep their live reading.
    A job that ran on the large model is its own baseline, so it claims no saving."""
    rows = table[(table["model"] == r.model) & (table["type"] == r.q_type)]
    from_table = r.seconds < min_seconds and not rows.empty
    j = float(rows.iloc[0]["joules_per_job"]) if from_table else r.joules
    if r.baseline_joules is None:
        return Headline(j, None, None, from_table)
    base = j if r.model == LARGE else r.baseline_joules
    return Headline(j, base, base - j, from_table)
