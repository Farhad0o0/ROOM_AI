"""
Model Router - انتخاب و مدیریت مدل‌های LLM

مسئولیت‌ها:
- تعریف پروفایل مدل‌ها
- انتخاب تعاملی مدل توسط کاربر
- کش کردن انتخاب مدل
- گزارش وضعیت مدل
"""

import requests
import logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
# پروفایل مدل‌ها
# ─────────────────────────────────────────

MODEL_PROFILES = {
    "gemma4:12b-it-qat": {
        "vram_mb": 8100,
        "speed": "7-8 tok/s",
        "task": "تحلیل سنگین، متن طولانی",
        "description": "باکیفیت‌ترین اما کند روی 8GB VRAM",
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
        "description": "سریع‌ترین، عالی برای real-time",
    },
    "qwen3-8b-local": {
        "vram_mb": 5200,
        "speed": "46 tok/s",
        "task": "مکالمه روزمره، دستیار صوتی",
        "description": "Qwen 3 8B نسخه محلی (GGUF)",
    },
}

# ─────────────────────────────────────────
# کش انتخاب مدل
# ─────────────────────────────────────────

_active_model: str | None = None


def get_installed_models() -> list[str]:
    """مدل‌های نصب‌شده در Ollama را برگردان"""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException as exc:
        logger.error(f"Cannot reach Ollama: {exc}")
        return []


def select_model_interactive() -> str:
    """
    نمایش لیست مدل‌ها و انتخاب توسط کاربر

    Returns:
        نام مدل انتخاب‌شده
    """
    installed = get_installed_models()

    if not installed:
        print("هیچ مدلی در Ollama نصب نیست!")
        print("دستور: ollama pull qwen3:8b")
        return "qwen3:8b"

    # فیلتر مدل‌های شناخته‌شده
    known = [m for m in installed if m in MODEL_PROFILES]
    unknown = [m for m in installed if m not in MODEL_PROFILES]

    # نمایش مدل‌ها
    print()
    print("  مدل‌های نصب‌شده:")
    print("  " + "-" * 56)

    all_selectable = known + unknown

    for i, name in enumerate(all_selectable, 1):
        profile = MODEL_PROFILES.get(name, {})
        vram = profile.get("vram_mb", 0)
        speed = profile.get("speed", "؟")
        task = profile.get("task", "")
        desc = profile.get("description", "")

        print(f"  [{i}] {name}")
        print(f"      VRAM: ~{vram}MB | سرعت: {speed} | {task}")
        if desc:
            print(f"      {desc}")
        print()

    # انتخاب
    while True:
        try:
            choice = input(f"  انتخاب مدل [1-{len(all_selectable)}] (پیش‌فرض: 1): ").strip()
        except (KeyboardInterrupt, EOFError):
            choice = "1"

        if not choice:
            choice = "1"

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(all_selectable):
                selected = all_selectable[idx]
                print(f"\n  >> مدل انتخاب‌شده: {selected}")
                return selected
            else:
                print(f"  عدد بین 1 تا {len(all_selectable)} وارد کنید")
        except ValueError:
            print("  لطفاً یک عدد وارد کنید")


def get_active_model() -> str:
    """
    مدل فعال را برگردان (بار اول تعاملی انتخاب می‌شود)

    اگر قبلاً انتخاب شده، همان را برمی‌گرداند.
    """
    global _active_model

    if _active_model is not None:
        return _active_model

    _active_model = select_model_interactive()
    return _active_model


def set_active_model(model_name: str):
    """تنظیم مستقیم مدل (بدون پرسش)"""
    global _active_model
    _active_model = model_name


def print_model_status(model_name: str):
    """چاپ اطلاعات مدل"""
    profile = MODEL_PROFILES.get(model_name, {})
    print()
    print(f"  مدل فعال: {model_name}")
    print(f"  VRAM تقریبی: ~{profile.get('vram_mb', '?')}MB")
    print(f"  سرعت مورد انتظار: {profile.get('speed', '?')}")
    print(f"  کاربرد: {profile.get('task', 'عمومی')}")
    print()