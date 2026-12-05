"""THROWAWAY SPIKE: does a satellite signal beat simple baselines at predicting next-hour CAISO solar?"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, CHART = sys.argv[1], sys.argv[2]
SITES = {
    "Kern/Mojave": (35.05, -118.15), "Antelope Valley": (34.75, -118.35),
    "Westlands (Central Valley)": (36.30, -120.10), "Carrizo Plain": (35.38, -120.07),
    "Desert Center (Riverside)": (33.83, -115.40), "Imperial Valley": (32.80, -115.50),
    "Ivanpah": (35.55, -115.45),
}
df = pd.read_csv(DATA, index_col=0, parse_dates=True).asfreq("h")
y = df["caiso_solar_mw"]

def clear_sky(times, lat, lon):
    """Haurwitz clear-sky GHI (W/m2) at the middle of each hour-ending interval."""
    t = times - pd.Timedelta(minutes=30)
    doy = t.day_of_year.values
    hr = t.hour.values + t.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g)
            + 0.000907*np.sin(2*g) - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    eqt = 229.18*(0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g)
                  - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    solar_time = hr*60 + eqt + 4*lon
    ha = np.radians(solar_time/4 - 180)
    la = np.radians(lat)
    cosz = np.sin(la)*np.sin(decl) + np.cos(la)*np.cos(decl)*np.cos(ha)
    cosz = np.clip(cosz, 0, None)
    with np.errstate(divide="ignore", over="ignore"):
        ghi = np.where(cosz > 0.01, 1098*cosz*np.exp(-0.057/np.maximum(cosz, 0.01)), 0.0)
    return pd.Series(ghi, index=times)

cs = pd.DataFrame({s: clear_sky(df.index, *SITES[s]) for s in SITES})
sat = df[list(SITES)]
cs_avg = cs.mean(axis=1)

# Satellite clearness index per site (how much of the clear-sky sun is getting through)
kt = (sat / cs.where(cs > 30)).clip(0, 1.2)


# "Clear-day output curve" for each hour: best output at that hour over the previous 7 days (past data only).
# Captures tracking panels, inverter caps and curtailment that a raw sunlight curve misses.
P = pd.concat([y.shift(24*k) for k in range(1, 8)], axis=1).max(axis=1)
P = P.where(P > 300)
ratio = (y / P)

day = (cs_avg > 80) & (cs_avg.shift(1) > 80) & y.notna() & y.shift(1).notna() & y.shift(24).notna() \
      & P.notna() & P.shift(1).notna()
split = pd.Timestamp("2026-11-24")
train, test = day & (df.index < split), day & (df.index >= split)

def fit(X, target, mask):
    A = np.column_stack([X[mask].values, np.ones(mask.sum())])
    w, *_ = np.linalg.lstsq(A, target[mask].values, rcond=None)
    return lambda Xn: pd.Series(np.column_stack([Xn.fillna(0).values, np.ones(len(Xn))]) @ w, index=Xn.index)

# learn: fraction-of-clear-day output ~ satellite clearness at the 7 areas (same hour, training days only)
kt_f = kt.fillna(0)
sat_to_ratio = fit(kt_f, ratio, train)

preds = {}
preds["Same hour yesterday"] = y.shift(24)
preds["Last hour, adjusted\n(grid data only)"] = ratio.shift(1) * P
preds["Satellite nowcast"] = (sat_to_ratio(kt_f.shift(1)).clip(0, 1.1) * P)
both = pd.DataFrame({"g": preds["Last hour, adjusted\n(grid data only)"], "s": preds["Satellite nowcast"]})
preds["Satellite + grid blend"] = fit(both, y, train & both.notna().all(axis=1))(both).clip(lower=0)
same_hour = sat_to_ratio(kt_f).clip(0, 1.1) * P

mean_test = y[test].mean()
changing = test & ((ratio - ratio.shift(1)).abs() > 0.10)
def nmae(p, mask=test):
    m = mask & p.notna()
    return 100 * (p[m] - y[m]).abs().mean() / mean_test

scores = {k: nmae(v) for k, v in preds.items()}
scores_chg = {k: nmae(v, changing) for k, v in preds.items()}
see_now = nmae(same_hour)
for k in preds:
    print(f"{k.replace(chr(10), ' '):42s} all hours: {scores[k]:6.2f}%   weather-change hours: {scores_chg[k]:6.2f}%")
print(f"{'Satellite view of same hour (not forecast)':42s} all hours: {see_now:6.2f}%")
print("train daytime hours:", int(train.sum()), " test daytime hours:", int(test.sum()), " weather-change hours:", int(changing.sum()))
print("mean daytime MW (test):", round(mean_test))
# ---------- chart ----------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), gridspec_kw={"height_ratios": [1.5, 1]})
win = (df.index >= split) & (df.index < split + pd.Timedelta(days=6))
ax1.plot(df.index[win], y[win], color="black", lw=2.2, label="Actual CAISO solar (MW)")
ax1.plot(df.index[win], preds["Same hour yesterday"][win], color="#bbbbbb", lw=1.3, ls="--", label="Same hour yesterday")
ax1.plot(df.index[win], preds["Satellite nowcast"][win].where(day[win]), color="#e8833a", lw=1.6, label="Satellite nowcast (next hour)")
ax1.set_title("California solar output vs next-hour predictions, Nov 24 - 29, 2026 (UTC)", loc="left")
ax1.set_ylabel("MW"); ax1.legend(loc="upper left", frameon=False); ax1.grid(alpha=.25)

names = list(scores) + ["Satellite view of the\nsame hour (not a forecast)"]
vals = list(scores.values()) + [see_now]
colors = ["#bbbbbb", "#8a8a8a", "#e8833a", "#c0571b", "#6aa0d8"]
bars = ax2.barh(names[::-1], vals[::-1], color=colors[::-1])
for b, v in zip(bars, vals[::-1]):
    ax2.text(v + 0.3, b.get_y() + b.get_height()/2, f"{v:.1f}%", va="center")
ax2.set_xlabel(f"Average error, % of mean daytime output (test days Nov 24 - Dec 4, {int(test.sum())} daytime hours)")
ax2.set_title("Lower is better", loc="left"); ax2.grid(axis="x", alpha=.25)
fig.text(0.01, 0.005, "Data: CAISO 'Today's Outlook' fuel mix (actual output); Open-Meteo satellite radiation API at 7 solar areas. "
         "Model fit on Nov 3 - 23 only. Throwaway spike.", fontsize=8, color="#666")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(CHART, dpi=130)
print("chart:", CHART)
