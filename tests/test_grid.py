import json
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
import requests

from rightsize.grid import GridUnavailable, Slot, best_slot, co2_avoided_g, covers, get_forecast, parse_forecast

T0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
FIXTURE = "tests/fixtures/uk_fw48h.json"


def S(h, g): return Slot(T0 + timedelta(minutes=30 * h), T0 + timedelta(minutes=30 * (h + 1)), g)


SLOTS = [S(0, 200), S(1, 150), S(2, 90), S(3, 90), S(4, 300)]


def load_fixture():
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def test_parse_fixture():
    slots = parse_forecast(load_fixture())
    assert len(slots) >= 90 and slots[0].start.tzinfo is not None
    assert slots[0].start == datetime(2026, 12, 5, 11, 30, tzinfo=timezone.utc) and slots[0].g_per_kwh == 221


def test_best_slot_lowest_earliest(): assert best_slot(SLOTS, T0, T0 + timedelta(hours=3)) == S(2, 90)
def test_deadline_inside_current_slot(): assert best_slot(SLOTS, T0, T0 + timedelta(minutes=10)) == S(0, 200)
def test_deadline_past_forecast(): assert best_slot(SLOTS, T0, T0 + timedelta(days=5)) == S(2, 90)
def test_now_mid_slot_counts_current_slot(): assert best_slot(SLOTS, T0 + timedelta(minutes=50), T0 + timedelta(minutes=55)) == S(1, 150)
def test_co2(): assert co2_avoided_g(3.6e6, 200, 90) == pytest.approx(110)


def test_offline_uses_cache(tmp_path):
    good = load_fixture()
    c = str(tmp_path / "c.json")
    _, _, first_from_cache = get_forecast(T0, c, fetch=lambda url: good)
    slots, _, from_cache = get_forecast(T0, c, fetch=Mock(side_effect=requests.ConnectionError()))
    assert not first_from_cache and from_cache and len(slots) >= 90


def test_bad_payload_falls_back_to_cache(tmp_path):
    c = str(tmp_path / "c.json")
    get_forecast(T0, c, fetch=lambda url: load_fixture())
    slots, _, from_cache = get_forecast(T0, c, fetch=lambda url: {"error": "rate limited"})
    assert from_cache and len(slots) >= 90


def test_offline_no_cache(tmp_path):
    with pytest.raises(GridUnavailable):
        get_forecast(T0, str(tmp_path / "none.json"), fetch=Mock(side_effect=requests.ConnectionError()))


def test_covers_now_inside_forecast(): assert covers(SLOTS, T0 + timedelta(minutes=45))
def test_stale_forecast_does_not_cover_now(): assert not covers(SLOTS, T0 + timedelta(days=7))
