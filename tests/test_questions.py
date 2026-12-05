import pytest
from rightsize.questions import Question, build_prompt, is_correct, load_questions


@pytest.mark.parametrize("out,ans", [
    ("Step... ANSWER: 1,200", "1200"), ("ANSWER: $1200.00", "1200"),
    ("so it is 42.0", "42"), ("ANSWER: 7\nANSWER: 8", "8")])
def test_math_grading(out, ans):
    assert is_correct(Question("q", "math", "p", ans), out)


@pytest.mark.parametrize("out", ["ANSWER: b)", "ANSWER: (B)", "I think B is right"])
def test_mc_grading(out):
    assert is_correct(Question("q", "mc", "p", "B"), out)


def test_extract_case_and_punct():
    assert is_correct(Question("q", "extract", "p", "Marie Curie"), "ANSWER: marie curie.")


def test_classify_label():
    assert is_correct(Question("q", "classify", "p", "negative"), "The tone is bad.\nANSWER: Negative")


def test_wrong_answer():
    assert not is_correct(Question("q", "math", "p", "12"), "ANSWER: 13")


def test_other_prompt_unchanged():
    assert build_prompt("other", "Write a haiku") == "Write a haiku"


def test_typed_prompt_asks_for_answer_line():
    assert "ANSWER:" in build_prompt("math", "What is 3 times 4?")


def test_unknown_type_rejected(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"id":"1","type":"poem","prompt":"x","answer":"y"}\n')
    with pytest.raises(ValueError, match="line 1"):
        load_questions(str(p))


def test_mc_and_classify_ask_for_the_answer_line_only():
    # trial run 3: the 3B wrote paragraphs of reasoning on these types, costing more energy than the 7B
    for t in ("mc", "classify"):
        assert "Reply with only one line" in build_prompt(t, "q")
    assert "Reply with only one line" not in build_prompt("math", "q")
