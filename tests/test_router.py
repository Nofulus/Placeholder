import pandas as pd
import pytest

from rightsize.router import choose_model, run_job, tag
from tests.conftest import make_fake_meter as fake_meter

TABLE = pd.DataFrame([
    dict(model="qwen2.5:3b", type="mc", accuracy=0.93, joules_per_correct=40, joules_per_job=37),
    dict(model="qwen2.5:7b", type="mc", accuracy=1.0, joules_per_correct=90, joules_per_job=90),
    dict(model="qwen2.5:3b", type="math", accuracy=0.6, joules_per_correct=200, joules_per_job=120),
    dict(model="qwen2.5:7b", type="math", accuracy=0.93, joules_per_correct=300, joules_per_job=280)])


def test_small_when_good_enough(): assert choose_model(TABLE, "mc", 0.9) == "qwen2.5:3b"
def test_large_when_small_fails(): assert choose_model(TABLE, "math", 0.9) == "qwen2.5:7b"
def test_large_when_bar_too_high(): assert choose_model(TABLE, "mc", 0.99) == "qwen2.5:7b"
def test_other_goes_large(): assert choose_model(TABLE, "other", 0.9) == "qwen2.5:7b"
def test_type_missing_from_table_goes_large(): assert choose_model(TABLE, "extract", 0.9) == "qwen2.5:7b"


def test_cheapest_qualifying_model_wins_even_if_larger():
    t = pd.DataFrame([dict(model="qwen2.5:3b", type="mc", accuracy=1.0, joules_per_correct=40, joules_per_job=40),
                      dict(model="qwen2.5:7b", type="mc", accuracy=1.0, joules_per_correct=20, joules_per_job=20)])
    assert choose_model(t, "mc", 0.9) == "qwen2.5:7b"


@pytest.mark.parametrize("text,t", [
    ("Which is a planet? A) Sun B) Mars C) Moon D) Comet", "mc"),
    ("A shop sells pens at $3 each. How much do 12 pens cost?", "math"),
    ("Is this review positive or negative? 'Loved it'", "classify"),
    ("Passage: Ada built the bridge in 1890.\n\nQuestion: According to the passage, who built the bridge?", "extract"),
    ("Write me a poem about snow", "other")])
def test_tag(text, t): assert tag(text) == t


def test_other_job_claims_no_savings():
    r = run_job("Write a poem", None, TABLE, 0.9, lambda m, p: "snow...", fake_meter(50))
    assert r.model == "qwen2.5:7b" and r.baseline_joules is None and r.saved_joules is None


def test_routed_job_savings():
    r = run_job("Q? A) x B) y C) z D) w", "mc", TABLE, 0.9, lambda m, p: "ANSWER: B", fake_meter(30))
    assert r.model == "qwen2.5:3b" and r.answer == "B" and r.saved_joules == pytest.approx(60)


def test_model_load_happens_outside_the_energy_window():
    events = []
    class Meter:
        idle_w = 0.0
        def measure(self):
            from contextlib import contextmanager
            from types import SimpleNamespace
            @contextmanager
            def cm():
                events.append("measure")
                yield SimpleNamespace(joules=1.0, seconds=0.1)
            return cm()
    r = run_job("Q? A) x B) y C) z D) w", "mc", TABLE, 0.9, lambda m, p: "ANSWER: B", Meter(),
                ensure_loaded=lambda m: events.append("load") or 2.5)
    assert events == ["load", "measure"] and r.load_seconds == 2.5
