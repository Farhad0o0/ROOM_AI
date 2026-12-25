"""
LocalLLM - ارتباط با مدل محلی از طریق Ollama API
"""

import json
import time
import logging
import requests

logger = logging.getLogger(__name__)


class LocalLLM:
    """کلاینت مدل زبانی محلی (Ollama)"""

    def __init__(
        self,
        model: str = "gemma4-8k:latest",
        host: str = "http://localhost:11434",
        temperature: float = 0.7,
        timeout: float = 120.0,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self._session = requests.Session()

    def is_available(self) -> bool:
        """آیا Ollama در دسترس است؟"""
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """لیست مدل‌های نصب‌شده"""
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except requests.RequestException as exc:
            logger.error(f"Cannot list Ollama models: {exc}")
            return []

    def chat(
        self,
        messages: list[dict],
        stream: bool = False,
        temperature: float | None = None,
        no_think: bool = False,
    ):
        """
        ارسال گفتگو

        Args:
            no_think: برای Qwen3 - غیرفعال کردن thinking (فقط در مدل‌های Qwen3)
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
                "num_ctx": 8192,  # محدود به 8K context
            },
        }

        # اضافه کردن /no_think به آخرین پیام کاربر (فقط Qwen3)
        if no_think and "qwen3" in self.model.lower():
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    msg["content"] += " /no_think"
                    break

        url = f"{self.host}/api/chat"

        if stream:
            return self._stream_response(url, payload)

        start = time.time()
        r = self._session.post(url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        duration = time.time() - start

        content = data.get("message", {}).get("content", "")
        eval_count = data.get("eval_count", 0)
        eval_duration = data.get("eval_duration", 0)

        if eval_duration > 0:
            tps = eval_count / (eval_duration / 1e9)
            logger.info(
                f"LLM reply in {duration:.2f}s | {eval_count} tokens | {tps:.1f} tok/s"
            )

        return content

    def _stream_response(self, url: str, payload: dict):
        """پاسخ استریمی"""
        with self._session.post(url, json=payload, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line.decode("utf-8"))
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break

    def generate(self, prompt: str, system: str | None = None) -> str:
        """میانبر ساده"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages)