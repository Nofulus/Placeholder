# Right-Size AI: design

Status: draft for approval. Date: 2026-12-05. Event: Hack the Ridge 2026, Mississauga, December 12, 2026.

## Intent and why

AI uses a lot of electricity, and much of it goes to large models doing jobs a small model could do. This project shows that with **measured numbers from a real machine**, not estimates:

1. Run a small and a large AI model locally on the team's laptop.
2. Measure how much energy each one uses per **correct** answer, on question types whose answers can be checked automatically.
3. Route each new job to the smallest model that gets that kind of job right.
4. Jobs that can wait go into a second lane, which is scheduled into the cleanest hours of the power grid using real published grid-carbon forecasts.

The hackathon judges "only award points for objective evidence of merit." Every claim in the pitch should come with a number the demo produces live, or a chart from a run done on this laptop.

An earlier throwaway test (2026-12-05) tried forecasting grid solar output from satellite data. Satellites did not beat the grid's own last-hour data: 13.1% average error against 7.8% for grid-only data, over 89 daytime test hours in California, Nov 24 to Dec 4, 2026. The idea was dropped. The pitch uses that result as proof that the team tested the more complicated route honestly before choosing this one. Its limits: one sunny month, next-hour forecasts only, a simple model. Chart: `solar_nowcast_test.png` from that test. Copy it into `docs/evidence/` (see Build notes).

### Judging rubric this serves (100 points)

| Criterion | Pts | How this design earns it |
|---|---|---|
| Completeness | 20 | One working demo flow end to end: question in, model chosen, answer, joules, savings |
| Innovation | 15 | Energy per *correct* answer, measured on real hardware; routing table built from those measurements |
| Theme adjacency | 15 | Measured energy saved per job; the can-wait lane shifts jobs onto cleaner power |
| Impact | 10 | Savings per 1,000 jobs, scaled up honestly |
| Practical viability | 10 | Runs on a student laptop, uses free keyless data, and works without internet except the grid forecast |
| Complexity | 10 | Live power sampling, a benchmark harness, a router and a scheduler |
| Pitch | 10 | 3.5 minutes plus 1.5 minutes of Q&A, every number traceable |
| Workshops | 10 | Attend two workshops; use something from one in the build (unknown until the day) |

## Goals

- Measured table: for each model and each question type, give accuracy, average energy per job, **energy per correct answer** and average response time.
- A router that uses that table to pick the smallest model that meets an accuracy bar (default 90%) for the job's type.
- A savings number for every routed job, and in total: measured energy used versus what the large model alone would have used on the same jobs.
- A can-wait lane: the user marks a job "can wait until X". The scheduler picks the lowest-carbon half-hour slot before X from a published forecast, and reports the estimated grams of CO₂ avoided.
- A one-page dashboard that shows all of the above live.

## Non-goals

- Large or hosted models (e.g. 70B, cloud APIs). They don't fit a 6 GB card, and "local and measured" is the point.
- A trained or learned router. That was considered and rejected; see Approaches.
- Measuring CPU, screen or whole-laptop power. Only the graphics card is measured, and the pitch says so.
- Actually waiting hours for the can-wait lane during the demo. The demo shows the chosen slot and runs the job immediately in a clearly labelled demo mode.
- A grader that uses an AI to judge another AI's answers.

## Anti-goals (fail even if it "works")

- Any number in the pitch that is estimated but presented as measured. Energy is measured. CO₂ is an estimate (measured energy × published grid intensity) and must be labelled as one.
- Energy figures that include model loading or idle draw. They would inflate everything and won't survive a judge's question.
- A demo that depends on fragile live internet. Only the grid forecast needs internet, and it needs a cached fallback.

## Constraints

- **Hardware:** NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM. AMD Ryzen 7 7735HS. 15 GB RAM. Windows 11. `nvidia-smi` reads live power draw (about 1.4 W at idle).
- **Software on hand:** Python works. Ollama is **not installed yet**. Installing it and downloading the models is a prep step done before the build, with the user's OK.
- **Time:** code written before the event is allowed. The build happens **today, 2026-12-05, within 3.5 hours**, and that includes setup (installing Ollama and downloading models). Start the model downloads first and build the energy meter and question set while they download. The event day (December 12) is for rehearsing, re-running the benchmark on the day's laptop state, and adding something from a workshop.
- **Data:** no paid services and no API keys.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | **Lookup table.** Benchmark both models on about 60 checkable questions grouped by type. A new job is tagged with a type, and the table picks the smallest model at or above the accuracy bar. | Simplest. Every number is measured. Risk: the type tagger mislabels a job. | **Picked by the user** |
| B | **Try small first.** Every job goes to the small model. Escalate to the large model if a check fails. | No tagger. But failed small attempts cost energy, so savings are smaller, and the answer checker is fiddly. | Rejected |
| C | **Trained router.** A classifier, trained on benchmark results, predicts which model will be right. | Most "complex". But about 60 examples is too little data, and it's the riskiest to build in 3.5 hours. | Rejected |

## Design (decided)

### 1. Models (runtime: Ollama)

- Small model: Qwen 2.5 at 1.5B or 3B. Large model: Qwen 2.5 7B or Llama 3.1 8B, 4-bit quantised (about 5 GB). Pick the exact pair after a quick test that the large one fits and runs on this card.
- Settings: temperature 0 and a fixed seed, so runs repeat. A fixed answer-format instruction in every prompt.
- **The large model must run 100% on the graphics card** (my call). Only card power is measured. If Ollama quietly moves some layers to the CPU, the large model's energy reads too low and the core table is wrong. Check `ollama ps` shows "100% GPU" before every benchmark pass, and stop with an error if it doesn't. Keep the context window small (e.g. 2048 tokens) to save memory. If Llama 3.1 8B doesn't fit fully at that setting, use Qwen 2.5 7B.
- Both models probably won't fit in 6 GB at once. Benchmark each model in its own pass. In the live router, switching models costs load time and energy. That cost is **not** charged to the job, but the dashboard shows it separately, honestly labelled. A judge may ask about it.

### 2. Energy meter

- A background sampler reads the graphics card's power about 10 times a second while a job runs.
- **Idle baseline:** measure the card's idle draw just before each benchmark pass, and subtract it.
- Energy per job = sum of (power − idle) × sample interval, in joules. Also report Wh.
- Energy per correct answer = total energy for a (model, type) group ÷ number of correct answers in that group.
- Warm the model with one throwaway prompt before measuring, so loading is never counted.

### 3. Benchmark set

- About 60 questions, 3 or 4 types, 15 to 20 each. Every answer can be checked by exact match after normalising (case, spaces, number formats):
  - **math:** short word problems with a number answer.
  - **multiple choice:** general knowledge, answer is a letter.
  - **extract:** pull a name, date or number from a short passage.
  - **classify** (optional fourth): sentiment or topic label from a fixed list.
- Stored as a JSONL file. Each line has `id`, `type`, `prompt`, `answer`.
- **Trial set, then a locked final set** (my call). The two sets have different questions. Write a small trial set first and run it to check the types give a spread. Adjust the *types* (not individual answers) if needed, and record what changed and why in a note. Then write the final set, lock it, and measure on it once. The table and the pitch use only the final set. This avoids the charge of cherry-picking questions after seeing results.
- The types should give a real spread. At least one type should be one the small model handles well (where routing saves energy), and at least one should be one it fails (where routing sends the job to the large model). Otherwise the router has nothing to show.

### 4. Lookup table

- Built by a `bench` command that runs every question on both models. It saves a table (CSV or JSON) with one row per (model, type): `n`, `correct`, `accuracy`, `joules_total`, `joules_per_job`, `joules_per_correct`, `seconds_per_job`. It also saves per-question raw results, for inspection.
- Pre-built before the demo, and rebuildable live if there's time.

### 5. Router

- **Tagger:** assigns a type to an incoming job using keyword and regex rules. The dashboard also lets the user pick the type by hand, as an override and a safety net.
- **Rule:** among the models whose accuracy on that type is at or above the bar (default 90%, adjustable on the dashboard), choose the one with the lowest energy per correct answer. If none meets the bar, use the large model.
- **Questions that fit no type** (my call). A judge will likely type their own question. If the tagger finds no type, it tags the job "other". The job goes to the large model with a free-form prompt (no answer-format instruction). The dashboard shows the measured joules but says "no measured row for this type, no savings claimed". The answer-format instruction is set per type, never applied globally.
- **Per job:** the job runs on the chosen model. Its energy is measured. The record shows the answer, the model, the joules, and the large model's average joules for that type (the comparison).
- **Savings counter:** total measured joules used, against the large model's average for the same jobs. Shown as a percentage and in joules or Wh. This comparison uses the benchmark averages for the large model, and the dashboard says so.

### 6. Can-wait lane

- Data: the UK Carbon Intensity API (`api.carbonintensity.org.uk`). It's free, needs no key, and gives a 48-hour forecast in half-hour slots. This is the only free, keyless source found that publishes a **forecast**, and you can't schedule without a forecast.
- The user submits a job with "can wait until" (e.g. 8 hours). The scheduler picks the lowest-forecast slot before that deadline.
- Estimated CO₂ avoided = the job's expected energy (from the table) × (intensity now − intensity in the chosen slot). Shown as an estimate.
- Demo mode: a button labelled "Run now (demo)" runs the job immediately but still reports the slot that was chosen.
- Offline fallback: cache the last forecast to a file. If the API call fails, use the cache and show the cache's timestamp.
- Pitch honesty point: Ontario's grid is about 90% clean, so this lane saves less in Ontario than in the UK, where intensity swings a lot. Say that before a judge asks.

### 7. Dashboard

- One page, made with Streamlit (my call: fastest to build in Python). Sections:
  1. **Measured table:** the lookup table, with a chart of joules per correct answer by model and type.
  2. **Ask:** a text box and a type selector (auto or manual). Shows the answer, model chosen, joules measured and the comparison.
  3. **Savings:** a running total, and a "per 1,000 jobs" projection labelled as a projection.
  4. **Can wait:** the forecast chart with the chosen slot highlighted, and the CO₂ estimate.
  5. **Why not satellites:** the spike chart and its two numbers.
- A short demo script of about 6 queued questions that shows both outcomes: small model chosen, and large model needed.

### 8. Pitch points to prepare (not code)

- **Rebound effect** ("won't cheaper AI just mean more AI?"): yes, possibly. The tool measures and reports energy per job, which is what you need to manage that. It doesn't claim to reduce total demand.
- **What the measurement covers:** graphics card only, with idle subtracted. Total laptop energy is higher.
- **Why only 60 questions:** a small, checkable set chosen for time. The method scales; the numbers are for this laptop.

## Build order for the 3.5 hours (with cut lines)

Setup is inside the 3.5 hours: start the Ollama install and model downloads first, and build steps 1 and 2 while they download. Benchmark runs (step 2) can only start once both models are in and pass the "100% GPU" check.

1. Energy meter, plus one measured job printed to the console (about 30 min).
2. Benchmark set and `bench` command, producing the table (about 60 min, including run time).
3. Router and per-job savings, run from the command line (about 30 min).
4. Can-wait lane with the forecast and cache (about 30 min).
5. Dashboard (about 45 min).
6. Rehearse the demo script (whatever time is left).

**Cut lines if behind:** drop the fourth question type. Drop the live table rebuild. Then make the dashboard a static page with a command-line demo. Never cut the measured table. It is the core evidence.

## Left to the builder

- Reading power through `nvidia-smi` polling or through the NVIDIA management library (`nvidia-ml-py`). Either is fine, as long as the sampling is about 10 per second or faster and the idle baseline is subtracted.
- The exact question content and sources. If questions come from public datasets, keep the source and licence noted in the JSONL.
- Tagger rules, file layout, and whether results are CSV or JSON.
- How many repeats per question. One is acceptable. Three gives steadier energy numbers if time allows.
- How workshop content gets used. That's unknown until the day; keep the dashboard easy to extend.

## Build notes

- Copy the satellite-test chart and its numbers into `docs/evidence/` in this repo, so they're kept beyond the temporary folder.
