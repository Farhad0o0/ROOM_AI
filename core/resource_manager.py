from typing import Set, Dict, Any, List

try:
    import pynvml
except ImportError:  # pragma: no cover - depends on environment
    pynvml = None


class ResourceManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.vram_limit_gb = config.get("max_vram", 8)
        self.vram_used_gb = 0.0
        self.loaded_models: Set[str] = set()
        self._model_sizes: Dict[str, float] = {}
        self._init_nvml()

    def _init_nvml(self):
        """Initialize NVIDIA management library"""
        if pynvml is None:
            print("NVIDIA management library not available - VRAM monitoring will be disabled")
            self.vram_limit_gb = float('inf')
            self.vram_used_gb = 0.0
            return
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError:
            print("NVIDIA management library not available - VRAM monitoring will be disabled")
            self.vram_limit_gb = float('inf')
            self.vram_used_gb = 0.0

    def _get_gpu_usage(self) -> Dict[str, Any]:
        """Get current GPU usage statistics"""
        if pynvml is None:
            return {"error": "NVIDIA GPU not available"}
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "utilization": f"{util.gpu}% GPU",
                "memory": f"{mem.used / 1024**3:.1f}/{mem.total / 1024**3:.1f} GB"
            }
        except pynvml.NVMLError:
            return {"error": "NVIDIA GPU not available"}

    def _has_vram_for(self, needed_gb: float) -> bool:
        """Check whether the requested VRAM fits within the limit"""
        if self.vram_limit_gb is None or self.vram_limit_gb == float('inf'):
            return True
        return self.vram_used_gb + needed_gb <= self.vram_limit_gb

    def load_model(self, model_name: str, size_gb: float = 4.0) -> bool:
        """Load a model while respecting VRAM limits"""
        if model_name in self.loaded_models:
            return True

        if not self._has_vram_for(size_gb):
            print(f"VRAM limit exceeded - cannot load {model_name}")
            return False

        self.loaded_models.add(model_name)
        self.vram_used_gb += size_gb
        self._model_sizes[model_name] = size_gb
        return True

    def unload_model(self, model_name: str) -> bool:
        """Unload a model"""
        if model_name in self.loaded_models:
            size_gb = self._model_sizes.pop(model_name, 4.0)
            self.loaded_models.remove(model_name)
            self.vram_used_gb -= size_gb
            return True
        return False

    def get_vram_status(self) -> Dict[str, Any]:
        """Get VRAM usage status"""
        if self.vram_limit_gb is None or self.vram_limit_gb == float('inf'):
            available = None
        else:
            available = self.vram_limit_gb - self.vram_used_gb
        return {
            "limit_gb": self.vram_limit_gb,
            "used_gb": self.vram_used_gb,
            "available_gb": available,
            "gpu_usage": self._get_gpu_usage()
        }

    def get_loaded_models(self) -> List[str]:
        """Get list of loaded models"""
        return list(self.loaded_models)

    def cleanup(self):
        """Cleanup NVIDIA resources"""
        if pynvml is None:
            return
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass
