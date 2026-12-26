"""Tests for the LLMManager facade (core.llm_manager)."""

from core.llm_manager import LLMManager


class FakeLocalLLM:
    def __init__(self, model=None, host=None):
        self.model = model

    def check_connection(self):
        return True

    def list_models(self):
        return ["qwen3:8b"]

    def generate(self, prompt):
        return f"reply to: {prompt}"


def test_list_models_and_generate(monkeypatch):
    monkeypatch.setattr("llm.local_llm.LocalLLM", FakeLocalLLM)
    mgr = LLMManager({"ollama_url": "http://localhost:11434", "default_model": "qwen3:8b"})
    assert "qwen3:8b" in mgr.list_models()
    result = mgr.generate("سلام")
    assert result == {"response": "reply to: سلام", "model": "qwen3:8b"}


def test_generate_unknown_model(monkeypatch):
    class NoModels(FakeLocalLLM):
        def list_models(self):
            return []

    monkeypatch.setattr("llm.local_llm.LocalLLM", NoModels)
    mgr = LLMManager({"ollama_url": "http://localhost:11434", "default_model": "qwen3:8b"})
    assert mgr.generate("سلام") == {"error": "Model qwen3:8b not found"}


def test_check_connection(monkeypatch):
    class FakeLocalLLM2:
        def check_connection(self):
            return True

    monkeypatch.setattr("llm.local_llm.LocalLLM", FakeLocalLLM2)
    mgr = LLMManager({"ollama_url": "http://localhost:11434", "default_model": "qwen3:8b"})
    assert mgr.check_connection() is True
