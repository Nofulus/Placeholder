import contextlib
from types import SimpleNamespace

import pytest

from rightsize.energy import EnergyMeter


def make_fake_meter(j: float = 5.0) -> EnergyMeter:
    m = EnergyMeter(lambda: 1.0)
    m.idle_w = 1.0
    m.measure = contextlib.contextmanager(lambda: (yield SimpleNamespace(joules=j, seconds=0.5)))
    return m


@pytest.fixture
def fake_meter():
    return make_fake_meter
