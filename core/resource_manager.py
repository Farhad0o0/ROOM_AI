import pynvml
from typing import Set, Dict, Any

class ResourceManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.vram_limit_gb = config.get("max_vram", 8)
        self.vram_used_gb = 0
        self.loaded_models: Set[str] = set()
        self._init_nvml()

    def _init_nvml(self):
        """Initialize NVIDIA management library"""
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError:
            print("NVIDIA management library not available - VRAM monitoring will be disabled")
            self.vram_limit_gb = float('inf')
            self.vram_used_gb = 0

    def _get_gpu_usage(self) -> Dict[str, Any]:
        """Get current GPU usage statistics"""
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

    def load_model(self, model_name: str) -> bool:
        """Load a model while respecting VRAM limits"""
        if model_name in self.loaded_models:
            return True

        # Check VRAM if available
        if self.vram_limit_gb < float('inf'):
            if self.vram_used_gb + 4 >= self.vram_limit_gb:
                print(f"VRAM limit exceeded - cannot load {model_name}")
                return False

        self.loaded_models.add(model_name)
        self.vram_used_gb += 4  # Assume 4GB per model
        return True

    def unload_model(self, model_name: str) -> bool:
        """Unload a model"""
        if model_name in self.loaded_models:
            self.loaded_models.remove(model_name)
            self.vram_used_gb -= 4  # Assume 4GB per model
            return True
        return False

    def get_vram_status(self) -> Dict[str, Any]:
        """Get VRAM usage status"""
        return {
            "limit_gb": self.vram_limit_gb,
            "used_gb": self.vram_used_gb,
            "available_gb": self.vram_limit_gb - self.vram_used_gb,
            "gpu_usage": self._get_gpu_usage()
        }

    def get_loaded_models(self) -> List[str]:
        """Get list of loaded models"""
        return list(self.loaded_models)

    def cleanup(self):
        """Cleanup NVIDIA resources"""
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass