import math

from rightsize.bench import Result, run_model, summarize
from rightsize.questions import Question


def test_run_model_grades_and_measures_per_type_block(fake_meter):
    # energy is read once per type block (the GPU counter ticks every ~0.1 s, too coarse per job)
    qs = [Question("1", "math", "2+2", "4"), Question("2", "math", "3+3", "6")]
    res = run_model("m", qs, lambda model, p: "ANSWER: 4", fake_meter(5.0))
    assert [r.correct for r in res] == [True, False] and all(r.joules == 2.5 for r in res)


def test_run_model_repeats_divide_block_energy(fake_meter):
    calls = []
    qs = [Question("1", "mc", "q", "A"), Question("2", "mc", "q", "B"), Question("3", "math", "q", "1")]
    gen = lambda model, p: calls.append(p) or "ANSWER: A"
    res = run_model("m", qs, gen, fake_meter(12.0), repeats=3)
    assert len(calls) == 9 and len(res) == 3
    assert [r.joules for r in res] == [2.0, 2.0, 4.0]


def test_summarize_per_correct():
    rs = [Result("1", "math", "m", "", True, 4.0, 1.0), Result("2", "math", "m", "", False, 6.0, 1.0)]
    row = summarize(rs).iloc[0]
    assert row.accuracy == 0.5 and row.joules_total == 10.0 and row.joules_per_correct == 10.0


def test_summarize_zero_correct_is_inf():
    row = summarize([Result("1", "mc", "m", "", False, 3.0, 1.0)]).iloc[0]
    assert math.isinf(row.joules_per_correct)


def test_bench_with_ollama_down_exits_with_one_line(monkeypatch):
    from unittest.mock import Mock
    import pytest, requests
    from rightsize import bench
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.ConnectionError()))
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.ConnectionError()))
    monkeypatch.setattr("rightsize.energy.gpu_meter", lambda: None)
    with pytest.raises(SystemExit) as e:
        bench.main(["--set", "final"])
    assert e.value.code == "Start Ollama (ollama serve)"
