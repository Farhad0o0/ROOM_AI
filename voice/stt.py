import os
from faster_whisper import WhisperModel

# لیست مدل‌های موجود
AVAILABLE_MODELS = {
    "tiny": {"size": "75MB", "speed": "خیلی سریع", "accuracy": "ضعیف"},
    "base": {"size": "145MB", "speed": "سریع", "accuracy": "متوسط-ضعیف"},
    "small": {"size": "480MB", "speed": "خوب", "accuracy": "متوسط"},
    "medium": {"size": "1.5GB", "speed": "متوسط", "accuracy": "خوب"},
    "large-v3": {"size": "3GB", "speed": "کند", "accuracy": "عالی"},
}

def select_model_interactive():
    """پرسیدن از کاربر برای انتخاب مدل"""
    print("\n" + "="*60)
    print("مدل‌های موجود Whisper:")
    print("="*60)
    
    for i, (name, info) in enumerate(AVAILABLE_MODELS.items(), 1):
        print(f"{i}. {name:12} | حجم: {info['size']:8} | سرعت: {info['speed']:12} | دقت: {info['accuracy']}")
    
    print("\n" + "="*60)
    
    while True:
        choice = input("\nشماره مدل را وارد کنید (1-5) یا نام مدل را بنویسید [پیش‌فرض: tiny]: ").strip()
        
        if not choice:
            return "tiny"
        
        # اگر عدد است
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(AVAILABLE_MODELS):
                return list(AVAILABLE_MODELS.keys())[idx]
        
        # اگر نام مدل است
        if choice in AVAILABLE_MODELS:
            return choice
        
        print(f"❌ انتخاب نامعتبر. دوباره تلاش کنید.")

def download_model(model_name):
    """دانلود مدل با نمایش پیشرفت"""
    print(f"\n📥 در حال دانلود مدل {model_name}...")
    
    # تنظیم پروکسی اگر فعال است
    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY")
    if not proxy:
        # تلاش برای پیدا کردن پروکسی خودکار
        common_proxies = ["http://127.0.0.1:10809", "http://127.0.0.1:7890"]
        for p in common_proxies:
            try:
                import urllib.request
                urllib.request.urlopen(p, timeout=2)
                os.environ["HTTP_PROXY"] = p
                os.environ["HTTPS_PROXY"] = p
                print(f"✓ پروکسی پیدا شد: {p}")
                break
            except:
                pass
    
    # دانلود مدل
    model = WhisperModel(f"Systran/faster-whisper-{model_name}", device="cpu")
    print(f"✓ مدل {model_name} دانلود شد!")
    return model

class STT:
    def __init__(self, model_size=None, device="cuda"):
        # اگر مدل مشخص نشده، از کاربر بپرس
        if model_size is None:
            model_size = select_model_interactive()
        
        if model_size not in AVAILABLE_MODELS:
            raise ValueError(f"مدل {model_size} در لیست نیست!")
        
        self.model_size = model_size
        self.device = device
        
        # بررسی وجود مدل
        cache_path = os.path.expanduser(
            f"~/.cache/huggingface/hub/models--Systran--faster-whisper-{model_size}"
        )
        
        if not os.path.exists(cache_path):
            print(f"\n⚠ مدل {model_size} دانلود نشده!")
            response = input("آیا می‌خواهید دانلود شود؟ (y/n): ").strip().lower()
            if response == 'y':
                download_model(model_size)
            else:
                raise FileNotFoundError(f"مدل {model_size} وجود ندارد!")
        
        # بارگذاری مدل
        print(f"\n در حال بارگذاری مدل {model_size} روی {device}...")
        self.model = WhisperModel(
            f"Systran/faster-whisper-{model_size}",
            device=device,
            compute_type="float16" if device == "cuda" else "int8"
        )
        print(f"✓ مدل {model_size} آماده است!\n")
    
    def transcribe(self, audio_path):
        """تبدیل صدا به متن"""
        segments, info = self.model.transcribe(
            audio_path,
            language="fa",  # فارسی
            beam_size=5
        )
        
        text = ""
        for segment in segments:
            text += segment.text
        
        return text.strip()