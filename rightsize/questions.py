"""Question sets, per-type prompts, and exact-match grading (no AI grader)."""
import json
import re
from dataclasses import dataclass

TYPES = ("math", "mc", "extract", "classify")

_INSTRUCTIONS = {
    "math": "Solve the problem. Think step by step briefly, then end your reply with a final line "
            "`ANSWER: <x>` where x is just the number.",
    "mc": "Choose the correct option. Reply with only one line, `ANSWER: <x>`, "
          "where x is a single letter A, B, C or D. Do not explain.",
    "extract": "Answer from the passage. End your reply with a final line `ANSWER: <x>` where x is "
               "only the answer itself: the shortest exact words copied from the passage (for example "
               "just the name, or just the number), with no other words.",
    "classify": "Pick exactly one label from the list given in the question. Reply with only one "
                "line, `ANSWER: <x>`, where x is that label. Do not explain.",
}

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass
class Question:
    id: str
    type: str
    prompt: str
    answer: str
    source: str = "handwritten"


def load_questions(path: str) -> list[Question]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("type") not in TYPES:
                raise ValueError(f"{path} line {n}: unknown type {d.get('type')!r}")
            out.append(Question(**d))
    return out


def build_prompt(q_type: str, text: str) -> str:
    if q_type not in _INSTRUCTIONS:
        return text
    return f"{text}\n\n{_INSTRUCTIONS[q_type]}"


def extract_answer(q_type: str, output: str) -> str:
    if "ANSWER:" in output:
        tail = output.rsplit("ANSWER:", 1)[1].strip()
        return tail.splitlines()[0] if tail else ""
    if q_type == "math":
        nums = _NUM.findall(output.replace("$", ""))
        return nums[-1] if nums else ""
    if q_type == "mc":
        letters = re.findall(r"\b([A-D])\b", output)
        return letters[-1] if letters else ""
    return output.strip().splitlines()[-1] if output.strip() else ""


def normalize(q_type: str, s: str) -> str:
    if q_type == "math":
        m = _NUM.search(s.replace("$", "").replace(" ", ""))
        if not m:
            return ""
        v = float(m.group().replace(",", ""))
        return str(int(v)) if v == int(v) else str(round(v, 6))
    if q_type == "mc":
        m = re.search(r"\b([A-Da-d])\b", s)
        return m.group(1).upper() if m else ""
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def is_correct(q: Question, output: str) -> bool:
    got = normalize(q.type, extract_answer(q.type, output))
    return got != "" and got == normalize(q.type, q.answer)
