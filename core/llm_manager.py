import requests
import json
from typing import Dict, Any

class LLMManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ollama_url = config.get("ollama_url", "http://localhost:11434")
        self.default_model = config.get("default_model", "qwen3-8b-local:latest")
        self.current_model = self.default_model
        self.models = {}
        self._load_models()

    def _load_models(self):
        """Load available models from Ollama"""
        try:
            response = requests.get(f"{self.ollama_url}/api/models")
            if response.status_code == 200:
                self.models = response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error loading models: {str(e)}")
            self.models = {}

    def get_model(self, model_name: str = None) -> Dict[str, Any]:
        """Get model information"""
        model = model_name or self.current_model
        if model not in self.models:
            self._load_models()
            if model not in self.models:
                return {"error": f"Model {model} not found"}
        return self.models[model]

    def generate(self, prompt: str, model_name: str = None) -> Dict[str, Any]:
        """Generate text using the specified model"""
        model = model_name or self.current_model
        if model not in self.models:
            self._load_models()
            if model not in self.models:
                return {"error": f"Model {model} not found"}
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": True}
            )
            if response.status_code == 200:
                return {"response": "", "model": model}
            return {"error": f"Generation failed for {model}"}
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def set_model(self, model_name: str) -> bool:
        """Set the current model"""
        if model_name not in self.models:
            self._load_models()
            if model_name not in self.models:
                return False
        self.current_model = model_name
        return True

    def list_models(self) -> List[str]:
        """List available models"""
        return list(self.models.keys())

    def check_connection(self) -> bool:
        """Check if Ollama API is available"""
        try:
            response = requests.get(f"{self.ollama_url}/api/version")
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False