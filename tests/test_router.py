import pandas as pd
import pytest

from rightsize.router import JobResult, choose_model, headline, meets_bar, run_job, tag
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


def _job(model, q_type, joules, seconds, base):
    return JobResult("t", q_type, model, "a", "a", joules, seconds, base, None if base is None else base - joules)


def test_headline_long_job_keeps_the_live_reading():
    h = headline(_job("qwen2.5:3b", "math", 150.0, 4.0, 280.0), TABLE)
    assert (h.joules, h.baseline_joules, h.saved_joules, h.from_table) == (150.0, 280.0, 130.0, False)


def test_headline_large_model_job_is_its_own_baseline():
    h = headline(_job("qwen2.5:7b", "math", 250.0, 4.0, 280.0), TABLE)
    assert (h.joules, h.baseline_joules, h.saved_joules) == (250.0, 250.0, 0.0)


def test_large_routed_job_claims_zero_savings():
    r = run_job("6 chargers each deliver 50 kWh. How many in total?", "math", TABLE, 0.9,
                lambda m, p: "ANSWER: 300", fake_meter(250))
    assert r.model == "qwen2.5:7b" and r.saved_joules == 0.0


def test_headline_short_job_uses_the_routed_models_table_average():
    h = headline(_job("qwen2.5:3b", "mc", 45.0, 0.4, 90.0), TABLE)
    assert (h.joules, h.baseline_joules, h.saved_joules, h.from_table) == (37.0, 90.0, 53.0, True)


def test_headline_short_job_without_a_table_row_keeps_the_reading():
    h = headline(_job("qwen2.5:7b", "other", 40.0, 0.9, None), TABLE)
    assert (h.joules, h.baseline_joules, h.saved_joules, h.from_table) == (40.0, None, None, False)


def test_gpu_check_runs_after_load_and_before_measuring():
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
    run_job("Q? A) x B) y C) z D) w", "mc", TABLE, 0.9, lambda m, p: "ANSWER: B", Meter(),
            ensure_loaded=lambda m: events.append("load") or 0.0, check_gpu=lambda m: events.append("gpu:" + m))
    assert events == ["load", "gpu:qwen2.5:3b", "measure"]


def test_job_remembers_its_bar():
    assert run_job("Write a poem", None, TABLE, 0.95, lambda m, p: "snow", fake_meter(5)).bar == 0.95


def test_meets_bar():
    assert meets_bar(TABLE, "math", 0.9) and not meets_bar(TABLE, "math", 0.95) and not meets_bar(TABLE, "other", 0.5)
