"""
LocalLLM - ارتباط با مدل زبانی محلی از طریق Ollama API

مسئولیت‌ها:
- ارسال درخواست به Ollama (localhost:11434)
- پشتیبانی از Chat و Stream
- گزارش زمان و سرعت پاسخ
- بررسی در دسترس بودن سرویس
- مدیریت پروفایل مدل‌ها
"""

import json
import time
import logging
import requests

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
# مدل‌های قابل انتخاب (برای منوی main.py)
# ─────────────────────────────────────────

AVAILABLE_LLM_MODELS = {
    "gemma4:12b-it-qat": {
        "vram_mb": 8100,
        "speed": "7-8 tok/s",
        "task": "تحلیل سنگین، متن طولانی",
        "description": "Gemma 4 12B QAT - باکیفیت‌ترین اما کند روی 8GB VRAM",
    },
    "gemma4-8k:latest": {
        "vram_mb": 8100,
        "speed": "13 tok/s",
        "task": "کارهای عمومی",
        "description": "Gemma 4 نسخه 8K context",
    },
    "qwen3:8b": {
        "vram_mb": 5200,
        "speed": "46 tok/s",
        "task": "مکالمه روزمره، دستیار صوتی",
        "description": "Qwen 3 8B - سریع‌ترین، عالی برای real-time",
    },
    "qwen3-8b-local": {
        "vram_mb": 5200,
        "speed": "46 tok/s",
        "task": "مکالمه روزمره، دستیار صوتی",
        "description": "Qwen 3 8B نسخه محلی (GGUF)",
    },
}

# نگه‌داشتن سازگاری با کد قبلی
MODEL_PROFILES = AVAILABLE_LLM_MODELS


class LocalLLM:
    """کلاینت مدل زبانی محلی (Ollama)"""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        temperature: float = 0.6,
        timeout: float = 120.0,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self._session = requests.Session()

        # اطلاعات پروفایل
        profile = MODEL_PROFILES.get(model, {})
        self.vram_mb = profile.get("vram_mb", 0)
        self.expected_speed = profile.get("speed", "نامعلوم")
        self.description = profile.get("description", "")

    # ─────────────────────────────────────────
    # سلامت سرویس
    # ─────────────────────────────────────────

    def is_available(self) -> bool:
        """آیا Ollama در دسترس است؟"""
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def check_connection(self) -> bool:
        """بررسی در دسترس بودن Ollama (نسخه API)"""
        try:
            r = self._session.get(f"{self.host}/api/version", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """لیست مدل‌های نصب‌شده در Ollama"""
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except requests.RequestException as exc:
            logger.error(f"Cannot list Ollama models: {exc}")
            return []

    def get_model_info(self) -> dict:
        """اطلاعات مدل فعلی از Ollama"""
        for m_data in self._list_models_raw():
            if m_data["name"] == self.model:
                return {
                    "name": m_data["name"],
                    "size_bytes": m_data.get("size", 0),
                    "modified": m_data.get("modified_at", ""),
                }
        return {}

    def _list_models_raw(self) -> list[dict]:
        """لیست خام مدل‌ها"""
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            return r.json().get("models", [])
        except requests.RequestException:
            return []

    # ─────────────────────────────────────────
    # گفتگو
    # ─────────────────────────────────────────

    def chat(
        self,
        messages: list[dict],
        stream: bool = False,
        temperature: float | None = None,
    ):
        """
        ارسال گفتگو به مدل

        Args:
            messages: لیست پیام‌ها
            stream: اگر True، پاسخ token به token (generator)

        Returns:
            str یا generator
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
            },
        }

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
                f"LLM [{self.model}] reply in {duration:.2f}s | "
                f"{eval_count} tokens | {tps:.1f} tok/s"
            )

        return content

    def _stream_response(self, url: str, payload: dict):
        """پاسخ استریمی - token به token"""
        start = time.time()
        token_count = 0

        with self._session.post(url, json=payload, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line.decode("utf-8"))
                token = data.get("message", {}).get("content", "")
                if token:
                    token_count += 1
                    yield token
                if data.get("done"):
                    break

        elapsed = time.time() - start
        if elapsed > 0 and token_count > 0:
            logger.info(
                f"LLM [{self.model}] stream done | "
                f"{elapsed:.2f}s | ~{token_count} chunks"
            )

    def generate(self, prompt: str, system: str | None = None) -> str:
        """میانبر: یک prompt، یک پاسخ"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages)

    def stream(self, prompt: str, system: str | None = None):
        """جریان استریمی یک prompt: token به token"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, stream=True)