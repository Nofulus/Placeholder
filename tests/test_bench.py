import math

from rightsize.bench import Result, run_model, summarize
from rightsize.questions import Question


def test_run_model_grades_and_measures(fake_meter):
    qs = [Question("1", "math", "2+2", "4"), Question("2", "math", "3+3", "6")]
    res = run_model("m", qs, lambda model, p: "ANSWER: 4", fake_meter(5.0))
    assert [r.correct for r in res] == [True, False] and all(r.joules == 5.0 for r in res)


def test_summarize_per_correct():
    rs = [Result("1", "math", "m", "", True, 4.0, 1.0), Result("2", "math", "m", "", False, 6.0, 1.0)]
    row = summarize(rs).iloc[0]
    assert row.accuracy == 0.5 and row.joules_total == 10.0 and row.joules_per_correct == 10.0


def test_summarize_zero_correct_is_inf():
    row = summarize([Result("1", "mc", "m", "", False, 3.0, 1.0)]).iloc[0]
    assert math.isinf(row.joules_per_correct)
