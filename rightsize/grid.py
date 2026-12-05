"""Can-wait lane: pick the lowest-carbon half hour before a deadline from the published UK grid
forecast (National Energy System Operator, api.carbonintensity.org.uk). No key needed."""
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

API = "https://api.carbonintensity.org.uk/intensity/{start}/fw48h"


class GridUnavailable(Exception):
    pass


@dataclass(frozen=True)
class Slot:
    start: datetime
    end: datetime
    g_per_kwh: int


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)


def parse_forecast(payload: dict) -> list[Slot]:
    slots = [Slot(_t(d["from"]), _t(d["to"]), int(d["intensity"]["forecast"]))
             for d in payload["data"] if d.get("intensity", {}).get("forecast") is not None]
    if not slots:
        raise ValueError("forecast has no slots")
    return slots


def _http_get_json(url: str) -> dict:
    import requests
    r = requests.get(url, headers={"Accept": "application/json"}, timeout=10)
    r.raise_for_status()
    return r.json()


def get_forecast(now: datetime, cache_path: str = "results/forecast_cache.json",
                 fetch: Callable[[str], dict] = _http_get_json) -> tuple[list[Slot], datetime, bool]:
    """Returns (slots, fetched_at, from_cache). Live fetch first; on any failure, the last good
    forecast saved on disk; with no saved forecast, GridUnavailable."""
    half_hour = now.replace(minute=0 if now.minute < 30 else 30, second=0, microsecond=0)
    try:
        payload = fetch(API.format(start=half_hour.strftime("%Y-%m-%dT%H:%MZ")))
        slots = parse_forecast(payload)
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({"fetched_at": now.isoformat(), "payload": payload}, f)
        return slots, now, False
    except Exception as live_error:
        try:
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            return parse_forecast(cached["payload"]), datetime.fromisoformat(cached["fetched_at"]), True
        except Exception:
            raise GridUnavailable(f"Grid forecast unavailable ({live_error}) and no saved forecast") from live_error


def best_slot(slots: list[Slot], now: datetime, deadline: datetime) -> Slot:
    """Lowest-carbon slot that overlaps [now, deadline), earliest on ties. No candidate (deadline
    already passed, or forecast ends before now): the slot containing now, else the latest slot."""
    candidates = [s for s in slots if s.end > now and s.start < deadline]
    if candidates:
        return min(candidates, key=lambda s: (s.g_per_kwh, s.start))
    return next((s for s in slots if s.start <= now < s.end), max(slots, key=lambda s: s.start))


def covers(slots: list[Slot], now: datetime) -> bool:
    """True if some forecast slot contains now (False for a cached forecast that has run out)."""
    return any(s.start <= now < s.end for s in slots)


def co2_avoided_g(joules: float, now_g: int, slot_g: int) -> float:
    """Grams of CO2 avoided by running `joules` of work in a slot at slot_g instead of now_g."""
    return joules / 3.6e6 * (now_g - slot_g)
