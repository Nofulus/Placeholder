"""Benchmark: run every question on every model, measure GPU energy, build the lookup table.

Usage: python -m rightsize.bench --set {trial,final}
"""
import argparse
import json
import math
import os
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
              meter: EnergyMeter, progress: Callable[[str], None] = lambda s: None) -> list[Result]:
    results = []
    for i, q in enumerate(questions, 1):
        prompt = build_prompt(q.type, q.prompt)
        with meter.measure() as m:
            out = gen(model, prompt)
        r = Result(q.id, q.type, model, out, is_correct(q, out), m.joules, m.seconds)
        results.append(r)
        progress(f"{model} {i}/{len(questions)} {q.id} {'OK ' if r.correct else 'BAD'} {r.joules:.1f} J")
    return results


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
    import requests
    from rightsize.config import MODELS, OLLAMA_URL
    for m in MODELS:
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": m, "keep_alive": 0}, timeout=60)


def main() -> None:
    from rightsize.config import MODELS
    from rightsize.energy import nvml_reader
    from rightsize.llm import assert_full_gpu, generate, warm
    from rightsize.questions import load_questions

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["trial", "final"], required=True)
    args = ap.parse_args()
    questions = load_questions(f"data/questions_{args.set}.jsonl")
    meter = EnergyMeter(nvml_reader())
    results: list[Result] = []
    for model in MODELS:
        _unload_all()
        warm(model)
        assert_full_gpu(model)
        idle = meter.measure_idle(3.0)
        print(f"{model}: idle {idle:.2f} W, {len(questions)} questions")
        results += run_model(model, questions, generate, meter, progress=print)
    os.makedirs("results", exist_ok=True)
    with open(f"results/raw_{args.set}.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")
    table = summarize(results)
    table.to_csv(f"results/table_{args.set}.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
