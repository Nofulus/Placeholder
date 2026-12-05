# Right-Size AI

Most AI jobs don't need the biggest model. Right-Size AI runs a small model (Qwen2.5 3B) and a large model (Qwen2.5 7B) on a laptop's own graphics card, **measures the real energy each one uses per correct answer** on a locked set of 60 checkable questions, and then sends every new job to the cheapest model that has proven it gets that kind of job right. Jobs that can wait are scheduled into the lowest-carbon half hour before their deadline, using the published UK grid-carbon forecast.

Built for Hack the Ridge 2026 (theme: a greener future).

## Results (locked final set, measured once)

| Model | Type | Accuracy | J per job | J per correct answer |
|---|---|---|---|---|
| qwen2.5:3b | math | 80% | 184.2 | 230.3 |
| qwen2.5:3b | multiple choice | 100% | 6.0 | 6.0 |
| qwen2.5:3b | extract | 93% | 9.5 | 10.2 |
| qwen2.5:3b | classify | 100% | 5.4 | 5.4 |
| qwen2.5:7b | math | 93% | 371.4 | 397.9 |
| qwen2.5:7b | multiple choice | 100% | 11.3 | 11.3 |
| qwen2.5:7b | extract | 93% | 19.9 | 21.4 |
| qwen2.5:7b | classify | 100% | 10.2 | 10.2 |

At the default 90% accuracy bar the router sends math to the 7B (the 3B gets only 80% right) and multiple choice, extract and classify to the 3B, which uses about half the energy for those types (47–52% less per correct answer). The rule-based tagger labels 59 of the 60 final questions correctly; the one miss goes to the 7B as "other".

Every number above is measured on an RTX 4050 Laptop GPU (6 GB). See [What is measured](#what-is-measured-and-what-isnt).

## Setup (Windows)

```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Needs an NVIDIA graphics card (energy is read through NVIDIA's management library) with about 5 GB of free video memory. Both models must run fully on the graphics card; the tools refuse to measure otherwise.

## Run

```powershell
.venv\Scripts\python -m pytest -q                              # tests
.venv\Scripts\python -m rightsize.bench --set final            # re-measure the table (about 10 min)
.venv\Scripts\streamlit run app.py                             # the dashboard
```

The dashboard has five parts: the measured table, an Ask box (with "Load demo job" for the six jobs in `data/demo_jobs.txt`), a savings counter, the can-wait lane, and the satellite evidence.

## How it works

- **Benchmark** (`rightsize/bench.py`): 60 questions, 15 each of math word problems, multiple choice, extract-from-a-passage, and classify. Graded by exact match after normalising (no AI grader). Each model runs in its own pass, warmed first, with only that model on the graphics card.
- **Router** (`rightsize/router.py`): rules tag a job's type. Among models at or above the accuracy bar (default 90%) for that type, it picks the lowest energy per correct answer. Anything it can't tag goes to the large model, and no savings are claimed for it.
- **Can-wait lane** (`rightsize/grid.py`): the 48-hour forecast from the National Energy System Operator (`api.carbonintensity.org.uk`, free, no key). It picks the cleanest half hour before the deadline. CO₂ avoided = measured energy × the difference in forecast intensity. If the internet is down, it uses the last saved forecast and says so. Once that saved forecast no longer covers the current time, the lane says it is unavailable rather than showing old numbers, so open the dashboard online shortly before a demo.

## What is measured and what isn't

- **Measured:** graphics-card energy from the card's hardware energy counter, minus its idle draw (taken after a 12 s settle). Model loading is excluded and shown separately.
- **Per type, not per job:** the card's counter ticks about every 0.1 s and jobs take 0.1 to 5 s, so the benchmark measures each type as one block (all 15 questions, 3 passes) and divides evenly. A single live job in the dashboard that is shorter than 1 s is too short to measure on its own, so the dashboard shows its model's measured average for that type and prints the live reading beside it, marked rough.
- **Not measured:** CPU, screen, or whole-laptop power.
- **Estimated, and labelled so:** CO₂ (measured energy × published grid intensity), and anything "per 1,000 jobs".
- **The comparison:** savings compare each job's energy with the large model's benchmark average for that type. A job that ran on the large model claims no saving.
- **Honest changes:** every change made after the trial run is in [`data/CHANGES.md`](data/CHANGES.md). The final set was committed to git before it was run.

## Why not satellites

We first tried predicting solar output from satellite imagery. In a test over 89 daytime hours (California, Nov 24 – Dec 4 2026), the satellite nowcast had 13.1% error against 7.8% for simply using the grid's own numbers. So the can-wait lane uses the published grid forecast instead. Evidence: [`docs/evidence/`](docs/evidence/) (chart, fetch and analysis scripts). Limits: one sunny month, next-hour only, simple model.
