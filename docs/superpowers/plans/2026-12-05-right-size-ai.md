# Right-Size AI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure the graphics-card energy per correct answer of a small and a large local model, route each job to the smallest model that meets an accuracy bar, schedule "can wait" jobs into the lowest-carbon grid slot, and show it all on one dashboard.

**Architecture:** A small Python package `rightsize/` with one file per concern: power meter, Ollama client, questions and grading, benchmark, router, grid forecast. The benchmark writes `results/table.csv`, and the router reads only that table. A Streamlit `app.py` ties them together. Hardware and network sit behind injectable functions, so every unit test runs without a GPU or internet.

**Tech Stack:** Python 3 (venv at `.venv`), Ollama 0.40 HTTP API on `http://localhost:11434`, `nvidia-ml-py` (pynvml), `requests`, `pandas`, `streamlit`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-05-right-size-ai-design.md`

## Global Constraints

- Models: `SMALL = "qwen2.5:3b"`, `LARGE = "qwen2.5:7b"`, ordered small → large in `rightsize/config.py`.
- Generation options on every call: `temperature 0`, `seed 42`, `num_ctx 2048`, `num_predict 384`.
- Each model must be 100% on the GPU before it is measured (Ollama `/api/ps`: `size_vram == size`). Otherwise raise `NotFullyOnGPU`.
- Energy = graphics card only, with idle subtracted. Warm-up and model load are never counted.
- Power sample interval is 0.1 s or less.
- Default accuracy bar 0.90, adjustable in the dashboard.
- Question types are exactly `math`, `mc`, `extract`, `classify`. Anything else is `other`, which goes to `LARGE` with no savings claimed.
- Answers are graded by exact match after normalising. No AI grader.
- CO₂ is always labelled "estimate"; energy is labelled "measured".
- Grid data comes from `https://api.carbonintensity.org.uk/intensity/{from}/fw48h` with no key, cached to `results/forecast_cache.json`.
- Every code task must be finished within the 3.5-hour build today. If a task runs long, apply the spec's cut lines: the 4th type, then the live table rebuild, then the Streamlit polish.

## Review Focus

1. **Ollama not running or model missing.** The dashboard and bench show a one-line message ("Start Ollama" / "Run `ollama pull qwen2.5:7b`"), not a stack trace. Tested in Task 2.
2. **Chatty model output** ("The answer is $1,200.00.", "ANSWER: b)"). The grader still extracts and normalises it. Tested in Task 3.
3. **Grid API offline.** Falls back to the cache and shows its timestamp. With no cache, the lane is shown as unavailable instead of crashing. Tested in Task 7.
4. **Deadline shorter than one slot, or beyond the forecast.** `best_slot` returns the current slot, or only considers forecast slots. Tested in Task 7.
5. **Job shorter than one sample, or power below idle.** Energy is still measured (samples are taken at start and end), and excess power is clamped to 0, never negative. Tested in Task 1.

---

### Task 1: Project setup and energy meter

**Files:**
- Create: `.gitignore` (`.venv/`, `__pycache__/`, `results/raw*.jsonl`), `requirements.txt`, `rightsize/__init__.py`, `rightsize/config.py`, `rightsize/energy.py`
- Test: `tests/test_energy.py`

**Interfaces:**
- Produces:
  - `config.SMALL`, `config.LARGE`, `config.MODELS: list[str]` (small → large), `config.OLLAMA_URL`, `config.GEN_OPTIONS: dict`
  - `integrate_joules(samples: list[tuple[float, float]], idle_w: float) -> float`. Samples are `(t_seconds, watts)`. Trapezoid rule on `max(0, watts - idle_w)`.
  - `class EnergyMeter(read_watts: Callable[[], float], interval_s: float = 0.1)`. Has `measure_idle(seconds: float = 3.0) -> float`, which stores and returns the mean watts. Has `measure()`, a context manager that yields an object whose `.joules` and `.seconds` are set on exit. A background thread samples; one sample is taken on enter and one on exit.
  - `nvml_reader() -> Callable[[], float]`. Wraps pynvml `nvmlDeviceGetPowerUsage(handle) / 1000` for GPU 0.

- [ ] **Step 1:** Create branch `right-size-ai`. Create `.venv`, install `requirements.txt` (`requests pandas streamlit nvidia-ml-py pytest`), and add the `.gitignore` and `config.py`.
- [ ] **Step 2: Write the failing tests**

```python
def test_integrate_flat_power():
    assert integrate_joules([(0, 11.0), (1, 11.0), (2, 11.0)], idle_w=1.0) == pytest.approx(20.0)

def test_integrate_clamps_below_idle():
    assert integrate_joules([(0, 0.5), (1, 0.5)], idle_w=1.0) == 0.0

def test_meter_short_job_still_measured():
    m = EnergyMeter(lambda: 21.0, interval_s=0.1); m.idle_w = 1.0
    with m.measure() as r:
        time.sleep(0.02)          # shorter than one interval
    assert r.joules > 0 and r.seconds > 0

def test_measure_idle_mean():
    vals = iter([2.0, 4.0] * 100)
    m = EnergyMeter(lambda: next(vals), interval_s=0.01)
    assert m.measure_idle(seconds=0.1) == pytest.approx(3.0, abs=0.5)
```

- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest tests/test_energy.py -v`. Expected: FAIL (import error).
- [ ] **Step 4:** Implement `rightsize/energy.py` with the signatures above.
- [ ] **Step 5:** Run the tests. Expected: 4 passed.
- [ ] **Step 6: Real GPU check.** Run `.venv/Scripts/python -c "from rightsize.energy import *; m=EnergyMeter(nvml_reader()); print(m.measure_idle())"`. Expected: a value between 1 and 15 W.
- [ ] **Step 7:** Commit with message `feat: GPU energy meter`.

### Task 2: Ollama client

**Files:**
- Create: `rightsize/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `config.OLLAMA_URL`, `config.GEN_OPTIONS`
- Produces:
  - `generate(model: str, prompt: str) -> str`. `POST /api/generate`, `stream: false`, `options = GEN_OPTIONS`, `keep_alive: "10m"`. Returns `response`.
  - `warm(model: str) -> None`. Sends one throwaway prompt ("Say OK.").
  - `ensure_loaded(model: str) -> float`. If `/api/ps` doesn't list the model, `warm` it and return the seconds taken; otherwise return `0.0`. This keeps model-switch load time out of every measured job.
  - `fully_on_gpu(ps_payload: dict, model: str) -> bool`. True if the model is in `models` with `size_vram == size`.
  - `assert_full_gpu(model: str) -> None`. Calls `/api/ps` and raises `NotFullyOnGPU(model, pct)` if the check fails.
  - `class OllamaUnavailable(Exception)`. Raised with the message "Start Ollama (ollama serve)" on connection error, or "Run `ollama pull <model>`" on a 404.

- [ ] **Step 1: Write the failing tests**

```python
def test_fully_on_gpu_true():
    ps = {"models": [{"name": "qwen2.5:7b", "size": 5_000, "size_vram": 5_000}]}
    assert fully_on_gpu(ps, "qwen2.5:7b")

def test_fully_on_gpu_partial_cpu():
    ps = {"models": [{"name": "qwen2.5:7b", "size": 5_000, "size_vram": 4_000}]}
    assert not fully_on_gpu(ps, "qwen2.5:7b")

def test_fully_on_gpu_not_loaded():
    assert not fully_on_gpu({"models": []}, "qwen2.5:7b")

def test_generate_connection_error_is_friendly(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.ConnectionError()))
    with pytest.raises(OllamaUnavailable, match="Start Ollama"):
        generate("qwen2.5:3b", "hi")
```

- [ ] **Step 2:** Run `pytest tests/test_llm.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `rightsize/llm.py`.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5: Real smoke test (needs both models downloaded).** For each model: `warm(m); assert_full_gpu(m); print(generate(m, "What is 2+2? End with ANSWER: <number>"))`. Expected: output ends with `ANSWER: 4`, and there is no `NotFullyOnGPU`. If 7B is not fully on the GPU, lower `num_ctx` to 1024 and retry. If it still fails, stop and report.
- [ ] **Step 6:** Commit with message `feat: Ollama client with GPU check`.

### Task 3: Questions, prompts and grading

**Files:**
- Create: `rightsize/questions.py`, `data/questions_trial.jsonl` (4 per type, 16 total)
- Test: `tests/test_questions.py`

**Interfaces:**
- Produces:
  - `@dataclass Question(id: str, type: str, prompt: str, answer: str, source: str = "handwritten")`
  - `TYPES = ("math", "mc", "extract", "classify")`
  - `load_questions(path: str) -> list[Question]`. Raises `ValueError` naming the line if a type is unknown.
  - `build_prompt(q_type: str, text: str) -> str`. For the 4 types: the text plus a per-type instruction that ends with "End your reply with a final line `ANSWER: <x>`", where x is a number, a letter A–D, the exact span, or one label from the list given in the question. For `other`: the text unchanged.
  - `extract_answer(q_type: str, output: str) -> str`. Takes the text after the last `ANSWER:`. If there is none, falls back to the last number (math) or the last standalone A–D (mc).
  - `normalize(q_type: str, s: str) -> str`. Lowercases and strips punctuation and spaces. For math: removes `$` and `,`, and turns `42.0` into `42`. For mc: keeps only the letter.
  - `is_correct(q: Question, output: str) -> bool`

- [ ] **Step 1: Write the failing tests**

```python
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

def test_wrong_answer():
    assert not is_correct(Question("q", "math", "p", "12"), "ANSWER: 13")

def test_other_prompt_unchanged():
    assert build_prompt("other", "Write a haiku") == "Write a haiku"

def test_unknown_type_rejected(tmp_path):
    p = tmp_path / "q.jsonl"; p.write_text('{"id":"1","type":"poem","prompt":"x","answer":"y"}\n')
    with pytest.raises(ValueError, match="line 1"):
        load_questions(str(p))
```

- [ ] **Step 2:** Run `pytest tests/test_questions.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `rightsize/questions.py`.
- [ ] **Step 4:** Run the tests. Expected: all pass.
- [ ] **Step 5:** Write `data/questions_trial.jsonl`: 4 questions per type, with handwritten answers. Make `math` multi-step word problems (3 or more operations), which is the type most likely to separate the models. Run `python -c "from rightsize.questions import *; print(len(load_questions('data/questions_trial.jsonl')))"`. Expected: `16`.
- [ ] **Step 6:** Commit with message `feat: question set format and grading`.

### Task 4: Benchmark

**Files:**
- Create: `rightsize/bench.py`
- Test: `tests/test_bench.py`

**Interfaces:**
- Consumes: `EnergyMeter`, `generate`, `warm`, `assert_full_gpu`, `Question`, `build_prompt`, `is_correct`
- Produces:
  - `@dataclass Result(qid: str, q_type: str, model: str, output: str, correct: bool, joules: float, seconds: float)`
  - `run_model(model: str, questions: list[Question], gen: Callable[[str, str], str], meter: EnergyMeter) -> list[Result]`. Measures each question inside `meter.measure()`.
  - `summarize(results: list[Result]) -> pandas.DataFrame`. Columns: `model, type, n, correct, accuracy, joules_total, joules_per_job, joules_per_correct, seconds_per_job`. `joules_per_correct` is `inf` when `correct == 0`.
  - CLI: `python -m rightsize.bench --set {trial,final}`. For each model in `config.MODELS`: `warm`, `assert_full_gpu`, `measure_idle(3)`, then `run_model`. Writes `results/raw_<set>.jsonl` and `results/table_<set>.csv`, and prints the table.

- [ ] **Step 1: Write the failing tests**

```python
def fake_meter(j=5.0):
    m = EnergyMeter(lambda: 1.0); m.idle_w = 1.0
    m.measure = contextlib.contextmanager(lambda: (yield SimpleNamespace(joules=j, seconds=0.5)))
    return m

def test_run_model_grades_and_measures():
    qs = [Question("1", "math", "2+2", "4"), Question("2", "math", "3+3", "6")]
    res = run_model("m", qs, lambda model, p: "ANSWER: 4", fake_meter(5.0))
    assert [r.correct for r in res] == [True, False] and all(r.joules == 5.0 for r in res)

def test_summarize_per_correct():
    rs = [Result("1","math","m","",True,4.0,1.0), Result("2","math","m","",False,6.0,1.0)]
    row = summarize(rs).iloc[0]
    assert row.accuracy == 0.5 and row.joules_total == 10.0 and row.joules_per_correct == 10.0

def test_summarize_zero_correct_is_inf():
    row = summarize([Result("1","mc","m","",False,3.0,1.0)]).iloc[0]
    assert math.isinf(row.joules_per_correct)
```

- [ ] **Step 2:** Run `pytest tests/test_bench.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `rightsize/bench.py`.
- [ ] **Step 4:** Run the tests. Expected: 3 passed.
- [ ] **Step 5:** Commit with message `feat: benchmark harness`.

### Task 5: Trial run, lock the final set, measure

**Files:**
- Create: `data/questions_final.jsonl` (15 per type, 60 total, no overlap with trial), `data/CHANGES.md`, `results/table_final.csv`

- [ ] **Step 1:** Run `python -m rightsize.bench --set trial`. Expected: a table with 8 rows (2 models × 4 types) and no `NotFullyOnGPU`.
- [ ] **Step 2:** Check the spread. At least one type should have the small model at accuracy ≥ 0.9, and at least one type should have the small model below 0.9. If not, change how hard a *type* is (e.g. more steps in math, longer passages in extract). Never edit individual questions to flip their results. Record each change and the reason in `data/CHANGES.md`.
- [ ] **Step 3:** Write `data/questions_final.jsonl` with 60 new questions following the rules for each type. Check: `load_questions` returns 60, with 15 of each type, and no `prompt` appears in the trial set.
- [ ] **Step 4:** Run `python -m rightsize.bench --set final` once. Do not edit the final set after this. Expected: `results/table_final.csv` exists with 8 rows.
- [ ] **Step 5:** Commit the final set, `CHANGES.md` and `table_final.csv` with message `data: locked final set and measured table`.

### Task 6: Router

**Files:**
- Create: `rightsize/router.py`
- Test: `tests/test_router.py`

**Interfaces:**
- Consumes: the `summarize` DataFrame (or `pd.read_csv("results/table_final.csv")`), `build_prompt`, `extract_answer`, `EnergyMeter`, `generate`
- Produces:
  - `tag(text: str) -> str`. Regex and keyword rules: `mc` if options `A)`/`A.` through `D` appear; `classify` if it asks for sentiment, category or "one of"; `extract` if it contains a passage plus "according to", "from the text", "in the passage"; `math` if it contains a number and an arithmetic cue ("how many", "how much", "total", "cost", "each", "per", `+ - × ÷`). Otherwise `other`.
  - `choose_model(table: DataFrame, q_type: str, bar: float = 0.9) -> str`. Among rows for `q_type` with `accuracy >= bar`, picks the lowest `joules_per_correct`. If none qualify, or the type is `other`, or the type is missing from the table, returns `config.LARGE`.
  - `@dataclass JobResult(text, q_type, model, answer, output, joules, seconds, baseline_joules: float | None, saved_joules: float | None, load_seconds: float = 0.0)`. `baseline_joules` is LARGE's `joules_per_job` for that type, or `None` for `other`. `saved_joules = baseline_joules - joules`.
  - `run_job(text: str, q_type: str | None, table, bar, gen, meter, ensure_loaded: Callable[[str], float] = lambda m: 0.0) -> JobResult`. Uses `q_type or tag(text)`. Calls `ensure_loaded(model)` *before* `meter.measure()` and stores the result in `load_seconds`.

- [ ] **Step 1: Write the failing tests**

```python
TABLE = pd.DataFrame([
    dict(model="qwen2.5:3b", type="mc", accuracy=0.93, joules_per_correct=40, joules_per_job=37),
    dict(model="qwen2.5:7b", type="mc", accuracy=1.0, joules_per_correct=90, joules_per_job=90),
    dict(model="qwen2.5:3b", type="math", accuracy=0.6, joules_per_correct=200, joules_per_job=120),
    dict(model="qwen2.5:7b", type="math", accuracy=0.93, joules_per_correct=300, joules_per_job=280)])

def test_small_when_good_enough(): assert choose_model(TABLE, "mc", 0.9) == "qwen2.5:3b"
def test_large_when_small_fails(): assert choose_model(TABLE, "math", 0.9) == "qwen2.5:7b"
def test_large_when_bar_too_high(): assert choose_model(TABLE, "mc", 0.99) == "qwen2.5:7b"
def test_other_goes_large(): assert choose_model(TABLE, "other", 0.9) == "qwen2.5:7b"

@pytest.mark.parametrize("text,t", [
    ("Which is a planet? A) Sun B) Mars C) Moon D) Comet", "mc"),
    ("A shop sells pens at $3 each. How much do 12 pens cost?", "math"),
    ("Is this review positive or negative? 'Loved it'", "classify"),
    ("Write me a poem about snow", "other")])
def test_tag(text, t): assert tag(text) == t

def test_other_job_claims_no_savings():
    r = run_job("Write a poem", None, TABLE, 0.9, lambda m, p: "snow...", fake_meter(50))
    assert r.model == "qwen2.5:7b" and r.baseline_joules is None and r.saved_joules is None

def test_routed_job_savings():
    r = run_job("Q? A) x B) y C) z D) w", "mc", TABLE, 0.9, lambda m, p: "ANSWER: B", fake_meter(30))
    assert r.model == "qwen2.5:3b" and r.saved_joules == pytest.approx(60)
```

(`fake_meter` moves to `tests/conftest.py`, shared with Task 4.)

- [ ] **Step 2:** Run `pytest tests/test_router.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `rightsize/router.py`.
- [ ] **Step 4:** Run the tests. Expected: all pass. Then check the tagger against the real data: `tag(q.prompt) == q.type` for at least 90% of `questions_final.jsonl`. Print the misses. Tune the rules if needed, but do not touch the questions.
- [ ] **Step 5:** Commit with message `feat: lookup-table router`.

### Task 7: Can-wait lane (grid forecast)

**Files:**
- Create: `rightsize/grid.py`, `tests/fixtures/uk_fw48h.json` (a real response saved once with `curl`)
- Test: `tests/test_grid.py`

**Interfaces:**
- Produces:
  - `@dataclass Slot(start: datetime, end: datetime, g_per_kwh: int)`. UTC-aware.
  - `parse_forecast(payload: dict) -> list[Slot]`. Reads `data[].from/to/intensity.forecast` (format `2026-12-05T18:00Z`).
  - `get_forecast(now: datetime, cache_path: str = "results/forecast_cache.json", fetch: Callable[[str], dict] = <requests get json>) -> tuple[list[Slot], datetime, bool]`. Returns `(slots, fetched_at, from_cache)`. On success it writes the cache. On any exception it reads the cache. With no cache, it raises `GridUnavailable`.
  - `best_slot(slots: list[Slot], now: datetime, deadline: datetime) -> Slot`. Candidates are slots with `end > now` and `start < deadline`. Picks the lowest `g_per_kwh`, earliest on ties. If there are no candidates, returns the slot containing `now`.
  - `co2_avoided_g(joules: float, now_g: int, slot_g: int) -> float`. Returns `joules / 3.6e6 * (now_g - slot_g)`.

- [ ] **Step 1:** Save the fixture: `curl -s https://api.carbonintensity.org.uk/intensity/2026-12-05T12:00Z/fw48h > tests/fixtures/uk_fw48h.json`. Expected: about 96 entries.
- [ ] **Step 2: Write the failing tests**

```python
def S(h, g): return Slot(T0 + timedelta(minutes=30*h), T0 + timedelta(minutes=30*(h+1)), g)
SLOTS = [S(0, 200), S(1, 150), S(2, 90), S(3, 90), S(4, 300)]

def test_parse_fixture():
    slots = parse_forecast(json.load(open("tests/fixtures/uk_fw48h.json")))
    assert len(slots) >= 90 and slots[0].start.tzinfo is not None

def test_best_slot_lowest_earliest(): assert best_slot(SLOTS, T0, T0 + timedelta(hours=3)) == S(2, 90)
def test_deadline_inside_current_slot(): assert best_slot(SLOTS, T0, T0 + timedelta(minutes=10)) == S(0, 200)
def test_deadline_past_forecast(): assert best_slot(SLOTS, T0, T0 + timedelta(days=5)) == S(2, 90)
def test_co2(): assert co2_avoided_g(3.6e6, 200, 90) == pytest.approx(110)

def test_offline_uses_cache(tmp_path):
    good = json.load(open("tests/fixtures/uk_fw48h.json")); c = str(tmp_path / "c.json")
    get_forecast(T0, c, fetch=lambda url: good)
    slots, _, from_cache = get_forecast(T0, c, fetch=Mock(side_effect=requests.ConnectionError()))
    assert from_cache and len(slots) >= 90

def test_offline_no_cache(tmp_path):
    with pytest.raises(GridUnavailable):
        get_forecast(T0, str(tmp_path / "none.json"), fetch=Mock(side_effect=requests.ConnectionError()))
```

- [ ] **Step 3:** Run `pytest tests/test_grid.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement `rightsize/grid.py`.
- [ ] **Step 5:** Run the tests. Expected: all pass. Then run one live call: `get_forecast(datetime.now(timezone.utc))`. Expected: `from_cache == False`, and the cache file is written.
- [ ] **Step 6:** Commit with message `feat: can-wait lane on UK grid forecast`.

### Task 8: Dashboard and demo script

**Files:**
- Create: `app.py`, `data/demo_jobs.txt` (6 jobs: at least 3 that go to the small model, 2 that go to the large model, and 1 `other`)

**Interfaces:**
- Consumes: everything above. The table comes from `results/table_final.csv`. The chart comes from `docs/evidence/solar_nowcast_test.png`.

Streamlit page, sections in this order (copy and labels are fixed by the spec):
1. **Measured table:** the table, plus a bar chart of `joules_per_correct` by type and model. Caption: "Measured: graphics card energy, idle subtracted, model loading excluded."
2. **Ask:** a text box, a type selector (`auto` + 4 types), an accuracy bar slider (0.5–1.0, default 0.9), and a "Load demo job" button that cycles through `demo_jobs.txt`. Shows the answer, the model, the measured joules, and the comparison. For `other`, shows "No measured row for this type, no savings claimed". If Ollama is unavailable, shows its message. Shows the model-switch load time separately, labelled.
3. **Savings:** session totals of measured J against the LARGE baseline, as a %. "Per 1,000 jobs" is labelled "projection".
4. **Can wait:** a deadline slider (1–24 h). A line chart of the forecast with the chosen slot highlighted. Shows "Estimated CO₂ avoided" in g, using `joules_per_job` from the table. The "Run now (demo)" button runs the job immediately and still shows the chosen slot. If from cache, shows "Forecast cached at <time>". If `GridUnavailable`, shows "Grid forecast unavailable".
5. **Why not satellites:** the chart plus "Satellite nowcast 13.1% error vs grid-only 7.8%, 89 daytime hours, California, Nov 24 – Dec 4 2026. Limits: one sunny month, next-hour only, simple model."

- [ ] **Step 1:** Implement `app.py`. Keep the logic in `rightsize/`; the app only displays.
- [ ] **Step 2:** Run `.venv/Scripts/streamlit run app.py`. Run all 6 demo jobs. Expected: the 3 small-model jobs show the small model with positive savings, the 2 large-model jobs show LARGE, and the `other` job shows "no savings claimed". Then stop Ollama and submit once. Expected: a friendly message, not a traceback.
- [ ] **Step 3:** Run the full test suite: `pytest -q`. Expected: all pass.
- [ ] **Step 4:** Commit with message `feat: dashboard and demo script`.

### Task 9: README and final check

**Files:**
- Modify: `README.md`

- [ ] **Step 1:** Write `README.md`. Include: what it is (one paragraph), setup (`winget install Ollama.Ollama`, `ollama pull qwen2.5:3b qwen2.5:7b`, venv, requirements), how to run it (`python -m rightsize.bench --set final`, `streamlit run app.py`), what is measured and what isn't, and the satellite evidence pointer.
- [ ] **Step 2:** Do a fresh-terminal run-through following the README exactly. Expected: the dashboard loads with the locked table.
- [ ] **Step 3:** Commit with message `docs: README`.
