"""Tests for the Model Registry (models.model_registry)."""

from models.model_registry import register_llm_model
from models.vram_manager import VRAMManager


class FakeLocalLLM:
    def __init__(self, model=None):
        self.model = model

    def is_available(self):
        return True

    def list_models(self):
        return ["qwen3:8b"]


def test_register_llm_model(monkeypatch):
    monkeypatch.setattr("llm.local_llm.LocalLLM", FakeLocalLLM)
    manager = VRAMManager()
    assert register_llm_model(manager, "qwen3:8b") is True
    models = manager.list_models()
    assert models[0]["name"] == "qwen3:8b"


def test_register_llm_model_loads_reserved_model(monkeypatch):
    monkeypatch.setattr("llm.local_llm.LocalLLM", FakeLocalLLM)
    manager = VRAMManager()
    register_llm_model(manager, "qwen3:8b")
    instance = manager.get_model("qwen3:8b")
    assert instance is not None
    assert instance.model == "qwen3:8b"
