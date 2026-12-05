"""Graphics-card energy meter: samples power in a background thread, subtracts idle."""
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Callable


def integrate_joules(samples: list[tuple[float, float]], idle_w: float) -> float:
    """Trapezoid rule over (t_seconds, watts) samples, counting only power above idle."""
    total = 0.0
    for (t0, w0), (t1, w1) in zip(samples, samples[1:]):
        e0, e1 = max(0.0, w0 - idle_w), max(0.0, w1 - idle_w)
        total += (e0 + e1) / 2 * (t1 - t0)
    return total


class EnergyMeter:
    def __init__(self, read_watts: Callable[[], float], interval_s: float = 0.1,
                 read_energy_j: Callable[[], float] | None = None):
        """read_energy_j: optional cumulative hardware energy counter (joules). When given, job
        energy is the counter delta minus idle; otherwise power samples are integrated."""
        self.read_watts = read_watts
        self.interval_s = interval_s
        self.read_energy_j = read_energy_j
        self.idle_w = 0.0

    def _sample_until(self, stop: threading.Event, samples: list) -> None:
        while not stop.wait(self.interval_s):
            samples.append((time.perf_counter(), self.read_watts()))

    def measure_idle(self, seconds: float = 3.0, settle_s: float = 0.0) -> float:
        """Mean power at rest. settle_s: wait first, so the GPU leaves its post-job high-power state."""
        time.sleep(settle_s)
        readings = []
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            readings.append(self.read_watts())
            time.sleep(self.interval_s)
        self.idle_w = sum(readings) / len(readings)
        return self.idle_w

    @contextmanager
    def measure(self):
        result = SimpleNamespace(joules=0.0, seconds=0.0)
        e_start = self.read_energy_j() if self.read_energy_j else 0.0
        samples = [(time.perf_counter(), self.read_watts())]
        stop = threading.Event()
        thread = threading.Thread(target=self._sample_until, args=(stop, samples), daemon=True)
        thread.start()
        try:
            yield result
        finally:
            stop.set()
            thread.join()
            samples.append((time.perf_counter(), self.read_watts()))
            result.seconds = samples[-1][0] - samples[0][0]
            if self.read_energy_j:
                spent = self.read_energy_j() - e_start
                result.joules = max(0.0, spent - self.idle_w * result.seconds)
            else:
                result.joules = integrate_joules(samples, self.idle_w)


def nvml_reader() -> Callable[[], float]:
    """Power reader for GPU 0 via NVIDIA's management library (watts)."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    return lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0


def nvml_energy_reader() -> Callable[[], float]:
    """Cumulative GPU 0 energy counter in joules (NVML total energy consumption, mJ)."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    return lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000.0


def gpu_meter() -> EnergyMeter:
    """The real meter: power samples for display, hardware energy counter for joules."""
    return EnergyMeter(nvml_reader(), read_energy_j=nvml_energy_reader())
