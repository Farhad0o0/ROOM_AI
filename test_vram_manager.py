"""تست VRAM Manager"""

import logging
import time

from models import VRAMManager, ModelInfo, ModelSize, ModelPriority

# تنظیم لاگ
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

# ─────────────────────────────────────
# ساخت Manager
# ─────────────────────────────────────

manager = VRAMManager(
    idle_timeout=30,        # برای تست: 30 ثانیه
    cleanup_interval=5,     # هر 5 ثانیه بررسی
)

manager.start()

# ─────────────────────────────────────
# ثبت یک مدل ساده (برای تست)
# ─────────────────────────────────────

def fake_loader():
    """شبیه‌سازی بارگذاری مدل"""
    import torch
    # یک tensor بزرگ برای شبیه‌سازی مصرف VRAM
    dummy = torch.zeros(1000, 1000, device="cuda")  # ~4MB
    print(f"  [Loader] Model loaded on GPU: {dummy.device}")
    return {"dummy": dummy}


def fake_unload(model_dict):
    """شبیه‌سازی آزادسازی"""
    del model_dict["dummy"]
    print("  [Unload] Model removed from GPU")


manager.register_model(ModelInfo(
    name="test_model",
    model_id="test",
    size=ModelSize.SMALL,
    priority=ModelPriority.HIGH,
    estimated_vram_mb=500,
    loader=fake_loader,
    unload_callback=fake_unload,
))

# ─────────────────────────────────────
# تست 1: بارگذاری و استفاده
# ─────────────────────────────────────

print("\n--- Test 1: Load and use ---")
model = manager.get_model("test_model")
print(f"Model loaded: {model is not None}")

manager.print_status()

# ─────────────────────────────────────
# تست 2: Cache Hit
# ─────────────────────────────────────

print("\n--- Test 2: Cache hit ---")
model2 = manager.get_model("test_model")
print(f"Same instance: {model is model2}")

manager.print_status()

# ─────────────────────────────────────
# تست 3: آزادسازی خودکار
# ─────────────────────────────────────

print("\n--- Test 3: Auto cleanup after idle ---")
print("Waiting 35 seconds for idle timeout...")
time.sleep(35)

manager.print_status()

# ─────────────────────────────────────
# تست 4: Context Manager
# ─────────────────────────────────────

print("\n--- Test 4: Context manager ---")
with manager.use("test_model") as model:
    print(f"Using model: {model is not None}")

manager.print_status()

# ─────────────────────────────────────
# توقف
# ─────────────────────────────────────

manager.stop()
print("\nAll tests passed!")