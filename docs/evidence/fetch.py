"""THROWAWAY SPIKE: pull CAISO solar output + satellite irradiance for California solar regions."""
import io, sys, datetime as dt
import pandas as pd, requests

OUT = sys.argv[1]
START, END = dt.date(2026, 11, 3), dt.date(2026, 12, 4)  # after DST ended (Nov 1) -> Pacific = UTC-8

# Big CAISO solar clusters (approximate centres)
SITES = {
    "Kern/Mojave": (35.05, -118.15),
    "Antelope Valley": (34.75, -118.35),
    "Westlands (Central Valley)": (36.30, -120.10),
    "Carrizo Plain": (35.38, -120.07),
    "Desert Center (Riverside)": (33.83, -115.40),
    "Imperial Valley": (32.80, -115.50),
    "Ivanpah": (35.55, -115.45),
}

# --- CAISO 5-minute fuel mix, one file per day (Pacific standard time) ---
frames = []
d = START
while d <= END:
    url = f"https://www.caiso.com/outlook/history/{d:%Y%m%d}/fuelsource.csv"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df[df["Time"].str.match(r"^\d\d:\d\d$")]
    df["ts_local"] = pd.to_datetime(d.isoformat() + " " + df["Time"])
    frames.append(df[["ts_local", "Solar"]])
    d += dt.timedelta(days=1)
caiso = pd.concat(frames)
caiso["ts_utc"] = caiso["ts_local"] + pd.Timedelta(hours=8)
caiso["Solar"] = pd.to_numeric(caiso["Solar"], errors="coerce").clip(lower=0)
# hour-ending label: 5-min samples in (T-1h, T] -> T  (matches Open-Meteo 'preceding hour mean')
caiso["hour"] = caiso["ts_utc"].dt.ceil("h")
hourly = caiso.groupby("hour")["Solar"].mean().rename("caiso_solar_mw")

# --- Satellite-derived irradiance (Open-Meteo satellite radiation API) ---
lats = ",".join(str(v[0]) for v in SITES.values())
lons = ",".join(str(v[1]) for v in SITES.values())
r = requests.get(
    "https://satellite-api.open-meteo.com/v1/archive",
    params=dict(latitude=lats, longitude=lons, hourly="shortwave_radiation",
                start_date=(START - dt.timedelta(days=1)).isoformat(),
                end_date=(END + dt.timedelta(days=1)).isoformat()),
    timeout=60,
)
r.raise_for_status()
sat = {}
for name, loc in zip(SITES, r.json()):
    s = pd.Series(loc["hourly"]["shortwave_radiation"],
                  index=pd.to_datetime(loc["hourly"]["time"]), dtype=float)
    sat[name] = s
sat = pd.DataFrame(sat)

data = sat.join(hourly, how="inner")
data.to_csv(OUT)
print(data.shape, "rows; CAISO hours:", hourly.notna().sum(), "; sat nulls:", int(sat.isna().sum().sum()))
print(data.describe().T[["mean", "max"]])
