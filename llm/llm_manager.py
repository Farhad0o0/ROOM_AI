from typing import Dict, Any, List
from llm.local_llm import LocalLLM
from permissions.permission_manager import PermissionManager


class LLMManager:
    """Facade over the single Ollama client (llm.local_llm.LocalLLM).

    Keeps the interface used by main.py: default_model, get_model,
    generate, set_model, list_models, check_connection.
    """

    def __init__(self, config: Dict[str, Any], permission_manager: PermissionManager):
        self.config = config
        self.ollama_url = config.get("ollama_url", "http://localhost:11434")
        self.default_model = config.get("default_model", "qwen3-8b-local:latest")
        self.current_model = self.default_model
        self.models: Dict[str, Dict[str, Any]] = {}
        self.permission_manager = permission_manager
        self._load_models()

    def _load_models(self):
        """Load available model names from the primary Ollama client"""
        try:
            installed = self.client.list_models()
        except Exception:
            installed = []
        self.models = {name: {"name": name} for name in installed}

    def _refresh_models(self):
        if not self.models:
            self._load_models()
        return self.models

    def get_model(self, model_name: str = None) -> Dict[str, Any]:
        """Get model information"""
        model = model_name or self.current_model
        if model not in self.models:
            self._refresh_models()
            if model not in self.models:
                return {"error": f"Model {model} not found"}
        return self.models[model]

    def generate(self, prompt: str, model_name: str = None) -> Dict[str, Any]:
        """Generate text using the specified model"""
        model = model_name or self.current_model
        if model not in self.models:
            self._refresh_models()
            if model not in self.models:
                return {"error": f"Model {model} not found"}
        # Check model permissions
        if not self.permission_manager.check_permission("use_model", model):
            logger.error(f"Permission denied for model {model}")
            return {"error": "Model access denied"}

        try:
            client = LocalLLM(model=model)
            response = client.generate(prompt)
        except Exception as exc:
            return {"error": str(exc)}
        if not response:
            return {"error": f"Model {model} did not return a response"}
        return {"response": response, "model": model}

    def set_model(self, model_name: str) -> bool:
        """Set the current model"""
        if model_name not in self.models:
            self._refresh_models()
            if model_name not in self.models:
                return False
        self.current_model = model_name
        return True

    def list_models(self) -> List[str]:
        """List available models"""
        self._refresh_models()
        return list(self.models.keys())

    def check_connection(self) -> bool:
        """Check if Ollama API is available"""
        try:
            return self.client.check_connection()
        except Exception:
            return False

    @property
    def client(self) -> LocalLLM:
        """Lazy accessor for the primary Ollama client"""
        if getattr(self, "_client", None) is None:
            self._client = LocalLLM(model=self.current_model)
        return self._client