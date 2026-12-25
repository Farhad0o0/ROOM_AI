"""
Model Router - مدیریت چند مدل محلی با سوییچ آسان
"""

from dataclasses import dataclass
from typing import Literal

from llm.local_llm import LocalLLM


@dataclass
class ModelProfile:
    """پروفایل یک مدل"""
    name: str
    vram_mb: int
    speed_class: Literal["fast", "medium", "slow"]
    use_for: str  # "daily", "heavy", "voice"


# پروفایل مدل‌های ROOM_AI
MODEL_PROFILES = {
    "gemma4:12b-it-qat": ModelProfile(
        name="gemma4:12b-it-qat",
        vram_mb=8100,
        speed_class="slow",
        use_for="heavy",
    ),
        "gemma4-8k:latest": ModelProfile(
        name="gemma4-8k:latest",
        vram_mb=5200,
        speed_class="slow",
        use_for="daily",
    ),
    "qwen3:8b": ModelProfile(
        name="qwen3:8b",
        vram_mb=5200,
        speed_class="fast",
        use_for="daily",
    ),
    "qwen3-8b-local": ModelProfile(
        name="qwen3-8b-local",
        vram_mb=5200,
        speed_class="fast",
        use_for="voice",
    ),
}

# پیش‌فرض موقت تا qwen3 آماده شود
ACTIVE_MODEL = "gemma4-8k:latest"


class ModelRouter:
    """مسیریابی بین مدل‌ها بر اساس نوع درخواست"""

    def __init__(self, active_model: str = ACTIVE_MODEL):
        self.active_model = active_model
        self._client = LocalLLM(model=active_model)

    def get_client(self) -> LocalLLM:
        """کلاینت مدل فعال"""
        return self._client

    def switch_to(self, model_name: str) -> bool:
        """
        سوییچ به مدل دیگر
        برمی‌گرداند: True اگر موفق
        """
        if model_name not in MODEL_PROFILES:
            raise ValueError(f"Model '{model_name}' not in registry")

        self.active_model = model_name
        self._client = LocalLLM(model=model_name)
        return True

    def get_best_for(self, task: str) -> str:
        """
        بهترین مدل برای یک task
        task: "voice" | "daily" | "heavy"
        """
        for profile in MODEL_PROFILES.values():
            if profile.use_for == task:
                return profile.name
        return self.active_model

    def status(self) -> dict:
        """گزارش وضعیت"""
        return {
            "active": self.active_model,
            "available": self._client.list_models(),
            "profiles": {
                name: {
                    "vram_mb": p.vram_mb,
                    "speed": p.speed_class,
                    "use_for": p.use_for,
                }
                for name, p in MODEL_PROFILES.items()
            },
        }


# نمونه singleton
_router: ModelRouter | None = None


def get_router() -> ModelRouter:
    """دریافت router singleton"""
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router