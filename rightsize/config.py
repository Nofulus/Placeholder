"""Project-wide settings (values fixed by the spec)."""
SMALL = "qwen2.5:3b"
LARGE = "qwen2.5:7b"
MODELS = [SMALL, LARGE]  # small -> large
OLLAMA_URL = "http://localhost:11434"
GEN_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 384,
               "num_gpu": 99}  # force all layers onto the GPU (Ollama under-estimates free VRAM here)
DEFAULT_BAR = 0.9
