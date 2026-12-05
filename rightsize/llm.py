"""Thin client for the local Ollama server."""
import time

import requests

from rightsize.config import GEN_OPTIONS, OLLAMA_URL


class OllamaUnavailable(Exception):
    pass


class NotFullyOnGPU(Exception):
    def __init__(self, model: str, pct: float):
        super().__init__(f"{model} is only {pct:.0f}% on the graphics card; energy would be under-measured")
        self.model, self.pct = model, pct


def _post(path: str, payload: dict, model: str) -> dict:
    try:
        r = requests.post(f"{OLLAMA_URL}{path}", json=payload, timeout=300)
    except requests.ConnectionError as e:
        raise OllamaUnavailable("Start Ollama (ollama serve)") from e
    except requests.RequestException as e:
        raise OllamaUnavailable(f"Ollama did not answer ({type(e).__name__}); try again") from e
    if r.status_code == 404:
        raise OllamaUnavailable(f"Run `ollama pull {model}`")
    if not r.ok:
        try:
            detail = r.json().get("error", "")
        except Exception:
            detail = ""
        raise OllamaUnavailable(f"Ollama error {r.status_code}: {detail or 'no details'}")
    return r.json()


def generate(model: str, prompt: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": GEN_OPTIONS, "keep_alive": "10m"}
    return _post("/api/generate", payload, model)["response"]


def warm(model: str) -> None:
    generate(model, "Say OK.")


def unload(model: str) -> None:
    """Free the model's video memory now (keep_alive 0)."""
    _post("/api/generate", {"model": model, "keep_alive": 0}, model)


def _ps() -> dict:
    try:
        return requests.get(f"{OLLAMA_URL}/api/ps", timeout=10).json()
    except requests.ConnectionError as e:
        raise OllamaUnavailable("Start Ollama (ollama serve)") from e
    except (requests.RequestException, ValueError) as e:
        raise OllamaUnavailable(f"Ollama did not answer ({type(e).__name__}); try again") from e


def _find(ps_payload: dict, model: str) -> dict | None:
    return next((m for m in ps_payload.get("models", []) if m.get("name") == model), None)


def fully_on_gpu(ps_payload: dict, model: str) -> bool:
    m = _find(ps_payload, model)
    return bool(m) and m["size_vram"] == m["size"]


def assert_full_gpu(model: str) -> None:
    ps = _ps()
    if not fully_on_gpu(ps, model):
        m = _find(ps, model)
        pct = 100 * m["size_vram"] / m["size"] if m else 0.0
        raise NotFullyOnGPU(model, pct)


def ensure_loaded(model: str) -> float:
    """Load the model if it isn't resident; return seconds spent loading (0.0 if already loaded)."""
    if _find(_ps(), model):
        return 0.0
    t = time.perf_counter()
    warm(model)
    return time.perf_counter() - t
