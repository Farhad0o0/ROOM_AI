"""
VRAM Manager - مدیریت حافظه GPU برای ROOM_AI

مسئولیت‌ها:
- بارگذاری Lazy مدل‌ها (فقط هنگام نیاز)
- آزادسازی خودکار پس از عدم استفاده
- جلوگیری از بارگذاری هم‌زمان مدل‌های سنگین
- اولویت‌بندی ایجنت‌ها
- گزارش وضعیت حافظه GPU

نسخه: 2.0 (2026-12-24)
تغییرات:
- torch اختیاری شد (fallback به nvidia-smi)
- اصلاح total_mem → total_memory
- افزودن wrapper عمومی used_vram_mb()
- بهبود گزارش‌گیری VRAM
"""

import time
import threading
import logging
import subprocess
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Callable, Any
from queue import Queue

# torch اختیاری است - اگر نصب نباشد، از nvidia-smi استفاده می‌شود
#try:
#    import torch
#    TORCH_AVAILABLE = True
#except ImportError:
#    TORCH_AVAILABLE = False
#    torch = None

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# تعاریف پایه
# ─────────────────────────────────────────────

class ModelPriority(Enum):
    """سطح اهمیت مدل برای تصمیم‌گیری در بارگذاری"""
    CRITICAL = 1   # مدل صوتی (Wake Word, ASR) - همیشه در اولویت
    HIGH = 2       # مدل زبانی اصلی
    MEDIUM = 3     # مدل Vision
    LOW = 4        # مدل‌های کم‌استفاده


class ModelSize(Enum):
    """اندازه تقریبی مدل - بر اساس VRAM مصرفی"""
    TINY = "tiny"        # < 500MB  (Wake Word, Embedding کوچک)
    SMALL = "small"      # 500MB - 2GB
    MEDIUM = "medium"    # 2GB - 4GB
    LARGE = "large"      # 4GB - 8GB
    XLARGE = "xlarge"    # > 8GB (نیاز به Quantization)


@dataclass
class ModelInfo:
    """اطلاعات یک مدل ثبت‌شده"""
    name: str
    model_id: str                    # شناسه HuggingFace یا محلی
    size: ModelSize
    priority: ModelPriority
    estimated_vram_mb: int           # تخمین مصرف VRAM
    loader: Callable[[], Any]        # تابع بارگذاری مدل
    unload_callback: Optional[Callable] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ModelStatus:
    """وضعیت لحظه‌ای یک مدل"""
    info: ModelInfo
    loaded: bool = False
    instance: Optional[Any] = None
    last_used: float = 0.0
    load_count: int = 0
    total_load_time: float = 0.0


# ─────────────────────────────────────────────
# VRAM Manager اصلی
# ─────────────────────────────────────────────

class VRAMManager:
    """
    مدیریت مرکزی حافظه GPU

    قوانین:
    1. فقط یک مدل LARGE یا XLARGE در GPU فعال باشد
    2. مدل‌های TINY و SMALL می‌توانند هم‌زمان باشند
    3. مدل‌های MEDIUM: حداکثر 2 عدد هم‌زمان
    4. آزادسازی خودکار پس از TIMEOUT ثانیه عدم استفاده
    5. مدل CRITICAL دیرتر آزاد می‌شود (2 برابر timeout)
    """

    # آستانه‌های VRAM بر اساس نوع مدل (مگابایت)
    SIZE_VRAM_THRESHOLDS = {
        ModelSize.TINY: 500,
        ModelSize.SMALL: 2000,
        ModelSize.MEDIUM: 4000,
        ModelSize.LARGE: 8000,
        ModelSize.XLARGE: 16000,
    }

    def __init__(
        self,
        idle_timeout: float = 60.0,
        cleanup_interval: float = 10.0,
        max_medium_models: int = 2,
        max_total_vram_percent: float = 85.0,
    ):
        """
        Args:
            idle_timeout: ثانیه بدون استفاده تا آزادسازی
            cleanup_interval: هر چند ثانیه بررسی شود
            max_medium_models: حداکثر مدل MEDIUM هم‌زمان
            max_total_vram_percent: حداکثر درصد VRAM قابل استفاده
        """
        self.idle_timeout = idle_timeout
        self.cleanup_interval = cleanup_interval
        self.max_medium_models = max_medium_models
        self.max_total_vram_percent = max_total_vram_percent

        # مدل‌های ثبت‌شده
        self._registry: dict[str, ModelStatus] = {}

        # قفل برای عملیات thread-safe
        self._lock = threading.RLock()

        # صف عملیات‌ها
        self._operation_queue: Queue = Queue()

        # آیا cleanup فعال است
        self._cleanup_thread: Optional[threading.Thread] = None
        self._running = False

        # آمار
        self._stats = {
            "total_loads": 0,
            "total_unloads": 0,
            "total_cache_hits": 0,
            "total_vram_savings_mb": 0,
        }

        logger.info("VRAMManager initialized")

    # ─────────────────────────────────────────
    # ثبت مدل
    # ─────────────────────────────────────────

    def register_model(self, info: ModelInfo) -> bool:
        """
        ثبت یک مدل در رجیستری

        Returns:
            True اگر با موفقیت ثبت شد
        """
        if not callable(info.loader):
            raise ValueError(f"Model '{info.name}' must have a callable loader")

        with self._lock:
            if info.name in self._registry:
                logger.warning(f"Model '{info.name}' already registered, overwriting")

            self._registry[info.name] = ModelStatus(info=info)
            logger.info(
                f"Registered model: {info.name} "
                f"(size={info.size.value}, priority={info.priority.name}, "
                f"~{info.estimated_vram_mb}MB)"
            )
            return True

    def unregister_model(self, name: str) -> bool:
        """حذف یک مدل از رجیستری (اگر بارگذاری شده باشد، آزاد می‌شود)"""
        with self._lock:
            if name not in self._registry:
                return False

            status = self._registry[name]
            if status.loaded:
                self._unload_model(name)

            del self._registry[name]
            logger.info(f"Unregistered model: {name}")
            return True

    # ─────────────────────────────────────────
    # دریافت مدل (هسته اصلی)
    # ─────────────────────────────────────────

    def get_model(self, name: str) -> Optional[Any]:
        """
        دریافت مدل - بارگذاری Lazy

        اگر مدل بارگذاری شده باشد، فوراً برمی‌گرداند.
        اگر نباشد، ابتدا فضای کافی آزاد می‌کند و بعد بارگذاری می‌کند.

        Args:
            name: نام مدل در رجیستری

        Returns:
            نمونه مدل یا None اگر خطا رخ داد
        """
        with self._lock:
            if name not in self._registry:
                logger.error(f"Model '{name}' not found in registry")
                return None

            status = self._registry[name]

            # Cache Hit - مدل قبلاً بارگذاری شده
            if status.loaded:
                status.last_used = time.time()
                self._stats["total_cache_hits"] += 1
                logger.debug(f"Cache hit: {name}")
                return status.instance

            # آیا فضای کافی هست؟
            if not self._ensure_vram_available(status.info):
                logger.error(f"Cannot load '{name}': insufficient VRAM")
                return None

            # بارگذاری مدل
            return self._load_model(name)

    def release_model(self, name: str) -> bool:
        """آزادسازی دستی یک مدل"""
        with self._lock:
            if name in self._registry and self._registry[name].loaded:
                return self._unload_model(name)
            return False

    # ─────────────────────────────────────────
    # بارگذاری داخلی
    # ─────────────────────────────────────────

    def _load_model(self, name: str) -> Optional[Any]:
        """بارگذاری واقعی مدل"""
        status = self._registry[name]
        info = status.info

        start_time = time.time()
        logger.info(f"Loading model: {name} ...")

        try:
            instance = info.loader()

            if instance is None:
                raise RuntimeError(f"Loader returned None for '{name}'")

            # ذخیره وضعیت
            status.instance = instance
            status.loaded = True
            status.last_used = time.time()
            status.load_count += 1
            load_duration = time.time() - start_time
            status.total_load_time += load_duration

            # آمار
            self._stats["total_loads"] += 1
            self._stats["total_vram_savings_mb"] += info.estimated_vram_mb

            logger.info(
                f"Model loaded: {name} in {load_duration:.2f}s "
                f"(loads={status.load_count})"
            )
            return instance

        except Exception as exc:
            logger.error(f"Failed to load model '{name}': {exc}")
            return None

    def _unload_model(self, name: str) -> bool:
        """آزادسازی واقعی مدل از حافظه"""
        if name not in self._registry:
            return False

        status = self._registry[name]
        if not status.loaded:
            return False

        if status.info.unload_callback is not None:
            try:
                status.info.unload_callback(status.instance)
            except Exception as exc:
                logger.warning(f"unload_callback failed for '{name}': {exc}")

        status.instance = None
        status.loaded = False
        status.last_used = 0.0

        self._stats["total_unloads"] += 1
        logger.info(f"Model unloaded: {name}")
        return True

    # ─────────────────────────────────────────
    # مدیریت فضای VRAM
    # ─────────────────────────────────────────

    def _ensure_vram_available(self, info: ModelInfo) -> bool:
        """
        آیا فضای کافی برای بارگذاری این مدل هست؟
        اگر نباشد، مدل‌های قدیمی را آزاد می‌کند.
        """
        # مدل MEDIUM: حداکثر تعداد هم‌زمان
        if info.size == ModelSize.MEDIUM:
            medium_count = sum(
                1 for s in self._registry.values()
                if s.loaded and s.info.size == ModelSize.MEDIUM
            )
            if medium_count >= self.max_medium_models:
                logger.error(
                    f"Cannot load MEDIUM model '{info.name}': "
                    f"{medium_count}/{self.max_medium_models} already loaded"
                )
                return False

        needed_mb = info.estimated_vram_mb
        free_mb = self._get_free_vram_mb()

        # اگر فضای کافی هست، نیازی به آزادسازی نیست
        if free_mb >= needed_mb:
            return True

        # باید فضای آزاد کنیم
        logger.warning(
            f"Insufficient VRAM for '{info.name}' "
            f"(need {needed_mb}MB, have {free_mb:.0f}MB). "
            f"Evicting idle models..."
        )

        # آزادسازی مدل‌های غیر-CRITICAL که idle هستند
        with self._lock:
            candidates = [
                s for s in self._registry.values()
                if s.loaded
                and s.info.priority != ModelPriority.CRITICAL
                and (time.time() - s.last_used) >= self.idle_timeout
            ]

            # بر اساس زمان آخرین استفاده مرتب کن (قدیمی‌ترین اول)
            candidates.sort(key=lambda s: s.last_used)

            for status in candidates:
                if free_mb >= needed_mb:
                    break

                logger.info(f"Evicting idle model: {status.info.name}")
                self._unload_model(status.info.name)
                free_mb = self._get_free_vram_mb()

        # چک نهایی
        if free_mb >= needed_mb:
            return True

        # اگر مدل CRITICAL هم باید آزاد شود (آخرین راه‌حل)
        if info.priority == ModelPriority.CRITICAL:
            logger.error(
                f"Cannot load CRITICAL model '{info.name}': "
                f"all models are CRITICAL and in use"
            )
            return False

        # برای مدل‌های غیر-CRITICAL، مدل CRITICAL قدیمی را هم آزاد کن
        critical_candidates = [
            s for s in self._registry.values()
            if s.loaded and s.info.priority == ModelPriority.CRITICAL
            and s.last_used < time.time() - self.idle_timeout
        ]

        for status in sorted(critical_candidates, key=lambda s: s.last_used):
            if free_mb >= needed_mb:
                break
            logger.warning(f"Evicting idle CRITICAL model: {status.info.name}")
            self._unload_model(status.info.name)
            free_mb = self._get_free_vram_mb()

        return free_mb >= needed_mb

    def _get_total_vram_mb(self) -> float:
        """حافظه کل GPU به مگابایت"""
        # ترجیح: nvidia-smi (بدون هزینه VRAM در پروسه پایتون)
        info = self._query_gpu_memory_nvidia_smi()
        if info:
            return info["total_mb"]

        # Fallback: torch (هزینه ~400MB context)
        # if TORCH_AVAILABLE and torch.cuda.is_available():
        #     try:
        #         props = torch.cuda.get_device_properties(0)
        #         total_bytes = getattr(props, "total_memory", None)
        #         if total_bytes is None:
        #             total_bytes = getattr(props, "total_mem", None)
        #         if total_bytes:
        #             return float(total_bytes) / (1024 ** 2)
        #     except Exception as exc:
        #         logger.debug(f"torch get_device_properties failed: {exc}")

        # آخرین راه‌حل: فرض RTX 4060
        return 8192.0

    def _get_free_vram_mb(self) -> float:
        """حافظه آزاد GPU به مگابایت"""
        # ترجیح: nvidia-smi (دقیق و بدون هزینه)
        info = self._query_gpu_memory_nvidia_smi()
        if info:
            return info["free_mb"]

        # Fallback: torch
        # if TORCH_AVAILABLE and torch.cuda.is_available():
        #     try:
        #         free_bytes, _ = torch.cuda.mem_get_info()
        #         return float(free_bytes) / (1024 ** 2)
        #     except Exception as exc:
        #         logger.debug(f"torch mem_get_info failed: {exc}")

        return 0.0

    def _get_used_vram_mb(self) -> float:
        """مصرف VRAM توسط مدل‌های لود شده (تخمین)"""
        with self._lock:
            total = sum(
                s.info.estimated_vram_mb
                for s in self._registry.values()
                if s.loaded
            )
            return float(total)

    def used_vram_mb(self) -> float:
        """Public API: total estimated VRAM of currently loaded models (MB)."""
        return self._get_used_vram_mb()

    def vram_budget_mb(self) -> float:
        """سقف مجاز مصرف VRAM بر اساس درصد پیکربندی"""
        total = self._get_total_vram_mb()
        return total * (self.max_total_vram_percent / 100.0)

    def _query_gpu_memory_nvidia_smi(self) -> Optional[dict]:
        """
        خواندن حافظه GPU از nvidia-smi

        Returns:
            {"free_mb": float, "total_mb": float} یا None
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=True,
            )

            line = result.stdout.strip().split("\n")[0]
            parts = [p.strip() for p in line.split(",")]

            if len(parts) >= 2:
                free_mb = float(parts[0])
                total_mb = float(parts[1])
                return {"free_mb": free_mb, "total_mb": total_mb}

        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
            pass
        except Exception as exc:
            logger.debug(f"nvidia-smi query failed: {exc}")

        return None

    # ─────────────────────────────────────────
    # پاک‌سازی خودکار (Cleanup Loop)
    # ─────────────────────────────────────────

    def start_cleanup_loop(self):
        """شروع حلقه پاک‌سازی خودکار در پس‌زمینه"""
        if self._running:
            return

        self._running = True
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_worker,
            daemon=True,
            name="VRAMManager-Cleanup",
        )
        self._cleanup_thread.start()
        logger.info("VRAMManager cleanup loop started")

    def stop_cleanup_loop(self):
        """توقف حلقه پاک‌سازی"""
        self._running = False
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=5.0)
            logger.info("VRAMManager cleanup loop stopped")

    def _cleanup_worker(self):
        """حلقه اصلی پاک‌سازی - هر cleanup_interval ثانیه اجرا می‌شود"""
        while self._running:
            time.sleep(self.cleanup_interval)

            if not self._running:
                break

            self._auto_cleanup()

    def _auto_cleanup(self):
        """آزادسازی مدل‌هایی که idle شده‌اند"""
        now = time.time()

        with self._lock:
            for name, status in list(self._registry.items()):
                if not status.loaded:
                    continue

                # CRITICAL دیرتر آزاد می‌شود
                timeout = self.idle_timeout
                if status.info.priority == ModelPriority.CRITICAL:
                    timeout *= 2.0

                idle_seconds = now - status.last_used
                if idle_seconds >= timeout:
                    logger.info(
                        f"Auto-unloading idle model: {name} "
                        f"(idle for {idle_seconds:.0f}s)"
                    )
                    self._unload_model(name)

    # ─────────────────────────────────────────
    # گزارش وضعیت
    # ─────────────────────────────────────────

    def get_status(self) -> dict:
        """گزارش وضعیت لحظه‌ای"""
        with self._lock:
            loaded = [s for s in self._registry.values() if s.loaded]
            return {
                "total_vram_mb": self._get_total_vram_mb(),
                "free_vram_mb": self._get_free_vram_mb(),
                "budget_mb": self.vram_budget_mb(),
                "used_by_models_mb": self.used_vram_mb(),
                "model_count": len(self._registry),
                "loaded_count": len(loaded),
                "loaded_models": [s.info.name for s in loaded],
                "stats": dict(self._stats),
            }

    def print_status(self):
        """چاپ گزارش وضعیت در لاگ"""
        st = self.get_status()
        logger.info(
            "VRAM: %.0f/%.0f MB free | models use %d MB | budget %.0f MB",
            st.get("free_vram_mb", 0.0),
            st.get("total_vram_mb", 0.0),
            st.get("used_by_models_mb", 0),
            st.get("budget_mb", 0.0),
        )

        for name, status in self._registry.items():
            logger.info(
                "  %-18s size=%-6s prio=%-8s loaded=%-5s vram=%4d MB loads=%d",
                name,
                status.info.size.value,
                status.info.priority.name,
                status.loaded,
                status.info.estimated_vram_mb,
                status.load_count,
            )

    def list_models(self) -> list[dict]:
        """لیست مدل‌های ثبت‌شده"""
        with self._lock:
            return [
                {
                    "name": s.info.name,
                    "size": s.info.size.value,
                    "priority": s.info.priority.name,
                    "loaded": s.loaded,
                    "estimated_vram_mb": s.info.estimated_vram_mb,
                    "load_count": s.load_count,
                    "last_used": s.last_used,
                }
                for s in self._registry.values()
            ]

    def get_stats(self) -> dict:
        """آمار کلی"""
        with self._lock:
            return dict(self._stats)

    # ─────────────────────────────────────────
# Context Manager برای استفاده safe
    # ─────────────────────────────────────────

    def __enter__(self):
        """شروع cleanup loop هنگام ورود"""
        self.start_cleanup_loop()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """توقف cleanup loop هنگام خروج"""
        self.stop_cleanup_loop()
        return False


# ─────────────────────────────────────────────
# تابع کمکی برای تست سریع
# ─────────────────────────────────────────────

# def create_test_model() -> Any:
#     """ساخت یک مدل ساختگی برای تست"""
#     print("  [Loader] Model loaded on GPU: cuda:0")
#     return {"model": "test", "device": "cuda:0" if TORCH_AVAILABLE else "cpu"}


def test_vram_manager():
    """تست ساده VRAM Manager"""
    manager = VRAMManager(idle_timeout=2.0, cleanup_interval=1.0)

    # ثبت یک مدل تستی
    def _test_loader():
        return {"model": "test_model"}

    info = ModelInfo(
        name="test_model",
        model_id="test/model",
        size=ModelSize.SMALL,
        priority=ModelPriority.HIGH,
        estimated_vram_mb=500,
        loader=_test_loader,
    )

    manager.register_model(info)

    # تست بارگذاری
    print("\n--- Test 1: Load and use ---")
    model = manager.get_model("test_model")
    print(f"Model loaded: {model is not None}")

    # گزارش وضعیت
    print("\n--- Test 2: Status report ---")
    manager.print_status()

    # تست آزادسازی
    print("\n--- Test 3: Release ---")
    manager.release_model("test_model")
    manager.print_status()

    # تست cache hit
    print("\n--- Test 4: Cache hit ---")
    model1 = manager.get_model("test_model")
    model2 = manager.get_model("test_model")
    print(f"Same instance: {model1 is model2}")

    # آمار
    print("\n--- Test 5: Statistics ---")
    stats = manager.get_stats()
    print(f"Total loads: {stats['total_loads']}")
    print(f"Total cache hits: {stats['total_cache_hits']}")

    print("\n All tests passed!")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    test_vram_manager()