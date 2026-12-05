from unittest.mock import Mock
import pytest
import requests
from rightsize.llm import OllamaUnavailable, fully_on_gpu, generate


def test_fully_on_gpu_true():
    ps = {"models": [{"name": "qwen2.5:7b", "size": 5_000, "size_vram": 5_000}]}
    assert fully_on_gpu(ps, "qwen2.5:7b")


def test_fully_on_gpu_partial_cpu():
    ps = {"models": [{"name": "qwen2.5:7b", "size": 5_000, "size_vram": 4_000}]}
    assert not fully_on_gpu(ps, "qwen2.5:7b")


def test_fully_on_gpu_not_loaded():
    assert not fully_on_gpu({"models": []}, "qwen2.5:7b")


def test_generate_connection_error_is_friendly(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.ConnectionError()))
    with pytest.raises(OllamaUnavailable, match="Start Ollama"):
        generate("qwen2.5:3b", "hi")


def test_generate_missing_model_is_friendly(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(return_value=Mock(status_code=404)))
    with pytest.raises(OllamaUnavailable, match="ollama pull qwen2.5:3b"):
        generate("qwen2.5:3b", "hi")


def test_generate_server_error_is_friendly(monkeypatch):
    resp = Mock(status_code=500, ok=False)
    resp.json.return_value = {"error": "model requires more system memory"}
    monkeypatch.setattr(requests, "post", Mock(return_value=resp))
    with pytest.raises(OllamaUnavailable, match="more system memory"):
        generate("qwen2.5:7b", "hi")


def test_generate_timeout_is_friendly(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.ReadTimeout()))
    with pytest.raises(OllamaUnavailable, match="did not answer"):
        generate("qwen2.5:7b", "hi")
