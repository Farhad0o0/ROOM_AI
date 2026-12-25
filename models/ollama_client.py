"""
ROOM_AI - Ollama Client
اتصال به مدل محلی از طریق Ollama API
"""

import json
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field

from vram_manager import used_vram_mb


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
    thinking: str = ""          # بخش " in text:
            start = text.index("")
            thinking = text[start + 7 : end - 8].strip()
            clean = (text[:start] + text[end:]).strip()
            return clean, thinking
        return text.strip(), ""

    def generate(
        self,
        prompt: str,
        no_think: bool = False,
        system: str | None = None,
        temperature: float | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> GenerationResult:
        """
        تولید متن. برای فرمان‌های صوتی no_think=True بدهید
        تا Qwen3 بدون thinking مستقیم جواب بدهد.
        """
        self.ensure_model()
        if no_think and "/no_think" not in prompt:
            prompt = prompt + " /no_think"

        options = {}
        if temperature is not None:
            options["temperature"] = temperature

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system
        if options:
            payload["options"] = options

        start = time.perf_counter()
        data = self._post("/api/generate", payload, timeout=timeout)
        self._request_count += 1

        text, thinking = self._strip_thinking(data.get("response", ""))
        eval_count = data.get("eval_count", 0) or 0
        eval_duration = data.get("eval_duration", 0) or 0
        eval_rate = (eval_count / (eval_duration / 1e9)) if eval_duration else 0.0

        return GenerationResult(
            text=text,
            thinking=thinking,
            eval_count=eval_count,
            eval_rate=round(eval_rate, 2),
            prompt_eval_count=data.get("prompt_eval_count", 0) or 0,
            total_duration=round(time.perf_counter() - start, 2),
            vram_used_mb=used_vram_mb(),
        )

    def chat(
        self,
        messages: list[dict],
        no_think: bool = False,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> GenerationResult:
        """
        مکالمه چندنوبتی. messages مثل:
        [{"role": "user", "content": "..."}]
        """
        self.ensure_model()
        if no_think and messages:
            last = messages[-1]
            if "/no_think" not in last.get("content", ""):
                last["content"] = last["content"] + " /no_think"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }

        start = time.perf_counter()
        data = self._post("/api/chat", payload, timeout=timeout)
        self._request_count += 1

        raw = data.get("message", {}).get("content", "")
        text, thinking = self._strip_thinking(raw)
        eval_count = data.get("eval_count", 0) or 0
        eval_duration = data.get("eval_duration", 0) or 0
        eval_rate = (eval_count / (eval_duration / 1e9)) if eval_duration else 0.0

        return GenerationResult(
            text=text,
            thinking=thinking,
            eval_count=eval_count,
            eval_rate=round(eval_rate, 2),
            total_duration=round(time.perf_counter() - start, 2),
            vram_used_mb=used_vram_mb(),
        )


# ---------- تست سریع ----------

if __name__ == "__main__":
    client = OllamaClient()
    print("=== ROOM_AI Ollama Client ===")
    print(json.dumps(client.status_report(), ensure_ascii=False, indent=2))

    if client.is_running():
        try:
            result = client.generate(
                "سلام. در یک جمله خودت را معرفی کن.",
                no_think=True,
            )
            print(f"\nپاسخ: {result.text}")
            print(f"سرعت: {result.eval_rate} tok/s | توکن: {result.eval_count}")
            print(f"VRAM: {result.vram_used_mb} MB")
        except OllamaError as e:
            print(f"\nخطا: {e}")