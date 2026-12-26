"""Tests for the Model Router (models.model_router)."""

from models.model_router import get_router, MODEL_PROFILES


def test_model_profiles_available():
    assert "qwen3:8b" in MODEL_PROFILES
    assert "gemma4:12b-it-qat" in MODEL_PROFILES


def test_router_status():
    router = get_router()
    status = router.status()
    assert "active" in status
    assert isinstance(status["profiles"], dict)
    assert "qwen3:8b" in status["profiles"]


def test_get_best_for_tasks():
    router = get_router()
    fast = [m for m in MODEL_PROFILES if "qwen3" in m]
    heavy = [m for m in MODEL_PROFILES if "gemma" in m]
    assert router.get_best_for("voice") in fast
    assert router.get_best_for("daily") in fast
    assert router.get_best_for("heavy") in heavy


def test_get_client(monkeypatch):
    import llm.local_llm

    class FakeLocalLLM:
        def __init__(self, model=None, host=None):
            self.model = model

    monkeypatch.setattr(llm.local_llm, "LocalLLM", FakeLocalLLM)

    router = get_router()
    router.set_active_model("qwen3:8b")
    client = router.get_client()
    assert client.model == "qwen3:8b"
