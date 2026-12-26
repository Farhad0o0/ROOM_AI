"""Compatibility shim for the Ollama client.

The single Ollama client implementation is `llm.local_llm.LocalLLM`.
This module keeps the historical names (`OllamaClient`,
`GenerationResult`, `OllamaNotRunning`, `ModelNotLoaded`,
`OllamaClient._strip_thinking`) working by delegating to it.
"""

from dataclasses import dataclass
from typing import Any, Optional

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3-8b-local"
DEFAULT_TIMEOUT = 120


class OllamaError(Exception):
    """خطای پایه اتصال به Ollama"""
    pass


class OllamaNotRunning(OllamaError):
    """Ollama اجرا نیست"""
    pass


class ModelNotLoaded(OllamaError):
    """مدل در Ollama موجود نیست"""
    pass


@dataclass
class GenerationResult:
    """نتیجه یک تولید متن با آمار کامل"""
    text: str
    thinking: str = ""
    eval_count: int = 0
    eval_rate: float = 0.0
    total_duration: float = 0.0
    vram_used_mb: float = 0.0
    prompt_eval_count: int = 0

    @property
    def is_fast_enough(self) -> bool:
        return self.eval_rate >= 10.0


def _strip_thinking(raw: str) -> tuple:
    """از پاسخ JSON استخراج متن و thinking.

    فرمت پشتیبانی‌شده: <thinking>\\n\\n<text>
    اگر بلوک thinking وجود نداشته باشد، پاسخ به‌صورت یکجزئی برمی‌گردد.
    """
    if "\n\n" not in raw:
        return raw.strip(), ""
    thinking, _, text = raw.partition("\n\n")
    return text.strip(), thinking.strip()


class OllamaClient:
    """توابع تجمیعی (compatibility) برای LocalLLM"""

    def __init__(self, host: Optional[str] = None, model: Optional[str] = None):
        from llm.local_llm import LocalLLM

        self.host = host or OLLAMA_HOST
        self.model = model or DEFAULT_MODEL
        self.llm = LocalLLM(model=self.model, host=self.host)

    def is_running(self) -> bool:
        return self.llm.check_connection()

    def status_report(self) -> dict:
        return {
            "ollama_running": self.is_running(),
            "model": self.model,
            "host": self.host,
            "vram_used_mb": self._vram_used_mb(),
        }

    def _vram_used_mb(self) -> float:
        # VRAM reporting is owned by the VRAMManager; keep this shim dependency-free.
        return 0.0

    def list_models(self) -> list:
        if not self.is_running():
            raise OllamaNotRunning(
                f"Ollama is not reachable at {self.host}"
            )
        return self.llm.list_models()

    def generate(self, prompt: str, system: Optional[str] = None) -> GenerationResult:
        response = self.llm.generate(prompt, system=system)
        return GenerationResult(text=response)

    def chat(self, messages: list, system: Optional[str] = None) -> GenerationResult:
        response = self.llm.chat(messages)
        return GenerationResult(text=response)

    @staticmethod
    def _strip_thinking(raw: str) -> tuple:
        return _strip_thinking(raw)
