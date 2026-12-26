"""
Model Registry - ثبت مدل‌های ROOM_AI در VRAM Manager

نکته معماری:
مدل‌های Ollama حافظه GPU را خودشان مدیریت می‌کنند (پروسه جداگانه).
بنابراین اینجا مدل Ollama را به‌عنوان یک «رزرو» در VRAM Manager ثبت می‌کنیم
تا بارگذاری مدل‌های سنگین دیگر (Vision و غیره) با آن هم‌زمان نشود.
"""

import logging

from .vram_manager import VRAMManager, ModelInfo, ModelSize, ModelPriority

logger = logging.getLogger(__name__)

# تخمین VRAM مصرفی مدل‌ها (مگابایت) - بر اساس Q4_K_M
MODEL_VRAM_ESTIMATES = {
    "gemma4:12b-it-qat": 8100,
    "gemma4-8k:latest": 5200,
    "qwen3:8b": 5200,
    "qwen3:4b": 2600,
}


def register_llm_model(manager: VRAMManager, model_name: str = "gemma4-8k:latest") -> bool:
    """
    ثبت مدل LLM در VRAM Manager

    loader فقط بررسی می‌کند Ollama در دسترس است؛
    حافظه واقعی را Ollama مدیریت می‌کند و ما فقط رزرو ثبت می‌کنیم.
    """
    from llm.local_llm import LocalLLM

    llm_client = LocalLLM(model=model_name)

    def loader():
        if not llm_client.is_available():
            raise RuntimeError(
                "Ollama is not reachable on localhost:11434. "
                "Is 'ollama serve' running?"
            )
        models = llm_client.list_models()
        if not any(model_name in m for m in models):
            raise RuntimeError(
                f"Model '{model_name}' not found in Ollama. Run: ollama pull {model_name}"
            )
        logger.info(f"Ollama model '{model_name}' verified")
        return llm_client

    estimated = MODEL_VRAM_ESTIMATES.get(model_name, 6000)

    info = ModelInfo(
        name=model_name,
        model_id=model_name,
        size=ModelSize.LARGE if estimated > 4000 else ModelSize.MEDIUM,
        priority=ModelPriority.HIGH,
        estimated_vram_mb=estimated,
        loader=loader,
        metadata={"backend": "ollama"},
    )

    return manager.register_model(info)
