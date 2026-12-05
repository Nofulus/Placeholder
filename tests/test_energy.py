import time
import pytest
from rightsize.energy import EnergyMeter, integrate_joules


def test_integrate_flat_power():
    assert integrate_joules([(0, 11.0), (1, 11.0), (2, 11.0)], idle_w=1.0) == pytest.approx(20.0)


def test_integrate_clamps_below_idle():
    assert integrate_joules([(0, 0.5), (1, 0.5)], idle_w=1.0) == 0.0


def test_meter_short_job_still_measured():
    m = EnergyMeter(lambda: 21.0, interval_s=0.1)
    m.idle_w = 1.0
    with m.measure() as r:
        time.sleep(0.02)  # shorter than one interval
    assert r.joules > 0 and r.seconds > 0


def test_measure_idle_mean():
    vals = iter([2.0, 4.0] * 100)
    m = EnergyMeter(lambda: next(vals), interval_s=0.01)
    assert m.measure_idle(seconds=0.1) == pytest.approx(3.0, abs=0.5)


def test_counter_meter_uses_energy_delta():
    counter = iter([100.0, 130.0])
    m = EnergyMeter(lambda: 50.0, interval_s=0.01, read_energy_j=lambda: next(counter))
    m.idle_w = 2.0
    with m.measure() as r:
        time.sleep(0.05)
    assert r.joules == pytest.approx(30.0 - 2.0 * r.seconds)


def test_counter_meter_never_negative():
    counter = iter([100.0, 100.1])
    m = EnergyMeter(lambda: 0.0, interval_s=0.01, read_energy_j=lambda: next(counter))
    m.idle_w = 50.0
    with m.measure() as r:
        time.sleep(0.02)
    assert r.joules == 0.0


def test_measure_idle_waits_to_settle():
    m = EnergyMeter(lambda: 1.0, interval_s=0.01)
    t = time.perf_counter()
    m.measure_idle(seconds=0.05, settle_s=0.2)
    assert time.perf_counter() - t >= 0.25
