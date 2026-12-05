"""Right-Size AI dashboard. Run: .venv/Scripts/streamlit run app.py
All logic lives in rightsize/; this page only displays it."""
import math
import os
from datetime import datetime, timedelta, timezone

import altair as alt
import pandas as pd
import streamlit as st

from rightsize.config import DEFAULT_BAR, LARGE
from rightsize.grid import GridUnavailable, best_slot, co2_avoided_g, covers, get_forecast
from rightsize.questions import TYPES
from rightsize.router import PRECISE_MIN_S, choose_model, headline, meets_bar, run_job

TABLE_PATH = "results/table_final.csv"
DEMO_PATH = "data/demo_jobs.txt"

st.set_page_config(page_title="Right-Size AI", layout="wide")
st.title("Right-Size AI")
st.write("Each job goes to the smallest local model that has proven it gets that kind of job right, "
         "measured in real graphics-card energy. Jobs that can wait run when the grid is cleanest.")

if not os.path.exists(TABLE_PATH):
    st.error("No measured table yet. Run `python -m rightsize.bench --set final` first.")
    st.stop()
table = pd.read_csv(TABLE_PATH)


@st.cache_resource(show_spinner="Measuring the graphics card's idle power (15 s, once)...")
def get_meter():
    from rightsize.energy import gpu_meter
    meter = gpu_meter()
    meter.measure_idle(3.0, settle_s=12.0)
    return meter


@st.cache_data(ttl=600, show_spinner=False)
def forecast(now_minute: str):
    return get_forecast(datetime.fromisoformat(now_minute))


def demo_jobs() -> list[str]:
    with open(DEMO_PATH, encoding="utf-8") as f:
        return [line.strip().replace("\\n", "\n") for line in f if line.strip() and not line.startswith("#")]


ss = st.session_state
ss.setdefault("jobs", [])
ss.setdefault("demo_i", 0)
ss.setdefault("job_text", "")


def load_demo():
    jobs = demo_jobs()
    ss.job_text = jobs[ss.demo_i % len(jobs)]
    ss.demo_i += 1


def submit(q_type_choice: str, bar: float):
    from rightsize.llm import NotFullyOnGPU, OllamaUnavailable, assert_full_gpu, ensure_loaded, generate
    text = ss.job_text.strip()
    if not text:
        ss.last_error = "Type a job first."
        return
    try:
        r = run_job(text, None if q_type_choice == "auto" else q_type_choice, table, bar,
                    generate, get_meter(), ensure_loaded=ensure_loaded, check_gpu=assert_full_gpu)
    except OllamaUnavailable as e:
        ss.last_error = str(e)
        return
    except NotFullyOnGPU as e:
        ss.last_error = f"{e} Close other GPU apps and try again."
        return
    ss.last_error = None
    ss.jobs.append(r)


# 1. Measured table ---------------------------------------------------------------------------
st.header("1. Measured table")
shown = table.copy()
shown["joules_per_correct"] = shown["joules_per_correct"].replace(math.inf, float("nan"))
st.dataframe(shown.style.format({"accuracy": "{:.0%}", "joules_total": "{:.0f}", "joules_per_job": "{:.1f}",
                                 "joules_per_correct": "{:.1f}", "seconds_per_job": "{:.2f}"}),
             hide_index=True, use_container_width=True)
st.altair_chart(alt.Chart(shown).mark_bar().encode(
    x=alt.X("model:N", title=None), y=alt.Y("joules_per_correct:Q", title="Joules per correct answer"),
    color=alt.Color("model:N", legend=None), column=alt.Column("type:N", title=None)).properties(width=120))
st.caption("Measured: graphics card energy, idle subtracted, model loading excluded.")

# 2. Ask -------------------------------------------------------------------------------------
st.header("2. Ask")
c1, c2 = st.columns([3, 1])
with c1:
    st.text_area("Job", key="job_text", height=120)
with c2:
    q_type_choice = st.selectbox("Type", ["auto", *TYPES])
    bar = st.slider("Accuracy bar", 0.5, 1.0, DEFAULT_BAR, 0.05)
    st.button("Load demo job", on_click=load_demo)
    st.button("Run", type="primary", on_click=submit, args=(q_type_choice, bar))

if ss.get("last_error"):
    st.error(ss.last_error)
elif ss.jobs:
    r = ss.jobs[-1]
    h = headline(r, table)
    st.markdown(f"**Answer:** {r.answer}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Type", r.q_type)
    m2.metric("Model", r.model)
    if h.from_table:
        m3.metric("Energy (measured average)", f"{h.joules:.1f} J",
                  help=f"{r.model}'s measured average per {r.q_type} job, from the table.")
        st.caption(f"Job took {r.seconds:.2f} s: too short for the energy counter to measure precisely, so the "
                   f"table's measured average is shown. This job's own reading was {r.joules:.1f} J (rough).")
    else:
        m3.metric("Measured energy", f"{h.joules:.1f} J", help="Graphics-card energy above idle, this job only.")
        if r.seconds < PRECISE_MIN_S:
            st.caption(f"Job took {r.seconds:.2f} s: too short for the energy counter to measure precisely, "
                       "so this single reading is rough. The table's per-type averages are the reliable numbers.")
    if h.saved_joules is None:
        st.info("No measured row for this type, no savings claimed.")
    elif r.model == LARGE:
        why = (f"the cheapest model that meets the {r.bar:.0%} accuracy bar for {r.q_type}"
               if meets_bar(table, r.q_type, r.bar) else
               f"the fallback, because no model meets the {r.bar:.0%} accuracy bar for {r.q_type}")
        st.write(f"Ran on the large model, {why}: no saving claimed. "
                 f"Its measured average for {r.q_type} is **{r.baseline_joules:.1f} J**.")
    else:
        verdict = f"saved **{h.saved_joules:.1f} J**" if h.saved_joules >= 0 else f"used **{-h.saved_joules:.1f} J** more"
        st.write(f"Large model's measured average for {r.q_type}: **{r.baseline_joules:.1f} J** "
                 f"→ {verdict} on this job.")
    if r.load_seconds > 0.05:
        st.caption(f"Model switch: {r.load_seconds:.1f} s to load {r.model} (not counted as job energy).")
    with st.expander("Full model output"):
        st.text(r.output)

# 3. Savings ---------------------------------------------------------------------------------
st.header("3. Savings")
counted = [j for j in ss.jobs if j.baseline_joules is not None]
if not counted:
    st.write("Run a job to start the counter.")
else:
    heads = [headline(j, table) for j in counted]
    used = sum(h.joules for h in heads)
    base = sum(h.baseline_joules for h in heads)
    s1, s2, s3 = st.columns(3)
    s1.metric("Energy used", f"{used:.0f} J",
              help=f"{used / 3600:.3f} Wh. Measured; jobs under {PRECISE_MIN_S:.0f} s at their model's measured average.")
    s2.metric("Large model for the same jobs", f"{base:.0f} J", help="The large model's benchmark averages; jobs that ran on the large model count as themselves.")
    s3.metric("Saved", f"{(1 - used / base) * 100:.0f}%" if base else "n/a")
    per_k_wh = (base - used) / len(counted) * 1000 / 3600
    n_other = len(ss.jobs) - len(counted)
    st.caption(f"{len(counted)} job{'s' * (len(counted) != 1)} counted "
               f"({n_other} 'other' job{'s' * (n_other != 1)} excluded; jobs under {PRECISE_MIN_S:.0f} s "
               "count at their model's measured average). "
               f"Projection: {per_k_wh:.1f} Wh saved per 1,000 jobs like these. "
               "The large-model figure uses its benchmark averages, not a live re-run.")

# 4. Can wait --------------------------------------------------------------------------------
st.header("4. Can wait")
now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
w1, w2 = st.columns([1, 3])
with w1:
    hours = st.slider("Can wait up to (hours)", 1, 24, 8)
    wait_type = st.selectbox("Job type", TYPES, key="wait_type")
try:
    slots, fetched_at, from_cache = forecast(now.isoformat())
except GridUnavailable:
    slots = None
    st.warning("Grid forecast unavailable")
if slots is not None and not covers(slots, now):
    st.warning(f"Grid forecast unavailable: the saved forecast (cached {fetched_at:%Y-%m-%d %H:%M} UTC) "
               "ends before now. Connect to the internet and reload the page to refresh it.")
    slots = None
if slots is not None:
    deadline = now + timedelta(hours=hours)
    chosen = best_slot(slots, now, deadline)
    current = best_slot(slots, now, now)
    model = choose_model(table, wait_type, bar)
    row = table[(table["model"] == model) & (table["type"] == wait_type)]
    job_j = float(row["joules_per_job"].iloc[0]) if not row.empty else 0.0
    grams = co2_avoided_g(job_j, current.g_per_kwh, chosen.g_per_kwh)
    with w1:
        st.metric("Grid now", f"{current.g_per_kwh} g/kWh")
        st.metric("Best slot", f"{chosen.start:%H:%M} UTC", f"{chosen.g_per_kwh - current.g_per_kwh} g/kWh",
                  delta_color="inverse")
        st.metric("Estimated CO₂ avoided", f"{grams:.4f} g",
                  help=f"Estimate: {job_j:.0f} J measured ({model}, {wait_type}) × grid intensity difference.")
        st.caption(f"Projection: {grams * 1000:.1f} g per 1,000 such jobs.")
        if st.button("Run now (demo)", on_click=submit, args=(wait_type, bar),
                     help="Runs the job in section 2's box now, as this type."):
            st.info(f"Demo mode: ran now. Scheduled, it would start at {chosen.start:%H:%M} UTC "
                    f"({chosen.g_per_kwh} g/kWh). Result is in section 2.")
    df = pd.DataFrame({"time": [s.start for s in slots], "g_per_kwh": [s.g_per_kwh for s in slots]})
    df = df[(df["time"] >= now - timedelta(minutes=30)) & (df["time"] <= now + timedelta(hours=24))]
    line = alt.Chart(df).mark_line(interpolate="step-after").encode(
        x=alt.X("time:T", title="UTC", scale=alt.Scale(type="utc"), axis=alt.Axis(format="%H:%M")), y=alt.Y("g_per_kwh:Q", title="Forecast g CO₂ per kWh", scale=alt.Scale(zero=False)))
    window = alt.Chart(pd.DataFrame({"a": [now], "b": [deadline]})).mark_rect(opacity=0.08).encode(x=alt.X("a:T", scale=alt.Scale(type="utc")), x2="b:T")
    pick = alt.Chart(pd.DataFrame({"a": [chosen.start], "b": [chosen.end]})).mark_rect(color="green", opacity=0.4).encode(
        x=alt.X("a:T", scale=alt.Scale(type="utc")), x2="b:T")
    with w2:
        st.altair_chart(window + pick + line, use_container_width=True)
        src = "UK grid forecast, National Energy System Operator (api.carbonintensity.org.uk)."
        st.caption(src + (f" Forecast cached at {fetched_at:%Y-%m-%d %H:%M} UTC." if from_cache else ""))

# 5. Why not satellites ----------------------------------------------------------------------
st.header("5. Why not satellites")
st.image("docs/evidence/solar_nowcast_test.png")
st.write("Satellite nowcast 13.1% error vs grid-only 7.8%, 89 daytime hours, California, Nov 24 – Dec 4 2026. "
         "Limits: one sunny month, next-hour only, simple model.")
