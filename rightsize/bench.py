"""Benchmark: run every question on every model, measure GPU energy, build the lookup table.

Usage: python -m rightsize.bench --set {trial,final} [--repeats 3]
"""
import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Callable

import pandas as pd

from rightsize.energy import EnergyMeter
from rightsize.questions import Question, build_prompt, is_correct


@dataclass
class Result:
    qid: str
    q_type: str
    model: str
    output: str
    correct: bool
    joules: float
    seconds: float


def run_model(model: str, questions: list[Question], gen: Callable[[str, str], str],
              meter: EnergyMeter, progress: Callable[[str], None] = lambda s: None,
              repeats: int = 1) -> list[Result]:
    """Energy is measured per type block: all questions of one type run back to back, `repeats`
    times, inside one meter window. The GPU energy counter ticks every ~0.1 s and the card stays
    in a high-power state for seconds after work, so sub-second per-job windows are unreliable.
    Each job is credited block energy / (n * repeats). Outputs are deterministic (temperature 0,
    fixed seed); grading uses the first pass."""
    blocks: dict[str, list[Question]] = {}
    for q in questions:
        blocks.setdefault(q.type, []).append(q)
    by_id: dict[str, Result] = {}
    for q_type, qs in blocks.items():
        outputs: dict[str, str] = {}
        with meter.measure() as m:
            for _ in range(repeats):
                for q in qs:
                    out = gen(model, build_prompt(q.type, q.prompt))
                    outputs.setdefault(q.id, out)
        jobs = len(qs) * repeats
        for q in qs:
            out = outputs[q.id]
            by_id[q.id] = Result(q.id, q.type, model, out, is_correct(q, out), m.joules / jobs, m.seconds / jobs)
        ok = sum(by_id[q.id].correct for q in qs)
        progress(f"{model} {q_type}: {ok}/{len(qs)} correct, {m.joules:.1f} J over {jobs} jobs in {m.seconds:.1f} s")
    return [by_id[q.id] for q in questions]


def summarize(results: list[Result]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    g = df.groupby(["model", "q_type"], sort=False)
    t = g.agg(n=("qid", "size"), correct=("correct", "sum"), joules_total=("joules", "sum"),
              seconds_total=("seconds", "sum")).reset_index().rename(columns={"q_type": "type"})
    t["correct"] = t["correct"].astype(int)
    t["accuracy"] = t["correct"] / t["n"]
    t["joules_per_job"] = t["joules_total"] / t["n"]
    t["joules_per_correct"] = [jt / c if c else math.inf for jt, c in zip(t["joules_total"], t["correct"])]
    t["seconds_per_job"] = t["seconds_total"] / t["n"]
    return t[["model", "type", "n", "correct", "accuracy", "joules_total",
              "joules_per_job", "joules_per_correct", "seconds_per_job"]]


def _unload_all() -> None:
    from rightsize.config import MODELS
    from rightsize.llm import unload
    for m in MODELS:
        unload(m)


def main(argv: list[str] | None = None) -> None:
    from rightsize.llm import NotFullyOnGPU, OllamaUnavailable
    try:
        _main(argv)
    except (OllamaUnavailable, NotFullyOnGPU) as e:
        sys.exit(str(e))  # one line, not a stack trace


def _main(argv: list[str] | None) -> None:
    from rightsize.config import MODELS
    from rightsize.energy import gpu_meter
    from rightsize.llm import assert_full_gpu, generate, warm
    from rightsize.questions import load_questions

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["trial", "final"], required=True)
    ap.add_argument("--repeats", type=int, default=3, help="passes per type block (energy window length)")
    args = ap.parse_args(argv)
    questions = load_questions(f"data/questions_{args.set}.jsonl")
    meter = gpu_meter()
    results: list[Result] = []
    for model in MODELS:
        _unload_all()
        warm(model)
        assert_full_gpu(model)
        idle = meter.measure_idle(3.0, settle_s=12.0)
        print(f"{model}: idle {idle:.2f} W, {len(questions)} questions")
        results += run_model(model, questions, generate, meter, progress=print, repeats=args.repeats)
    os.makedirs("results", exist_ok=True)
    with open(f"results/raw_{args.set}.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")
    table = summarize(results)
    table.to_csv(f"results/table_{args.set}.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
