"""Tests for the ROOM_AI CLI (main.py).

All external collaborators (LLMManager, ResourceManager, SystemAgent) are
replaced with fakes so no Ollama, GPU, or network is required.
"""

import main as main_module


class FakeLLMManager:
    def __init__(self, config=None):
        self.default_model = "qwen3-8b-local:latest"
        self.last_prompt = None

    def list_models(self):
        return ["qwen3-8b-local:latest", "gemma4:12b-it-qat"]

    def check_connection(self):
        return True

    def generate(self, prompt):
        self.last_prompt = prompt
        return {"response": "mock reply", "model": self.default_model}


class FakeResourceManager:
    vram_limit_gb = 8
    vram_used_gb = 0.0


class FakeSystemAgent:
    name = "system"
    status = "online"

    def execute(self, task):
        return {"task": task, "result": f"ran {task}"}


def make_room(monkeypatch):
    monkeypatch.setattr(main_module, "LLMManager", FakeLLMManager)
    monkeypatch.setattr(main_module, "ResourceManager", FakeResourceManager)
    monkeypatch.setattr(main_module, "SystemAgent", lambda: FakeSystemAgent())
    return main_module.ROMAI(config={
        "ollama_url": "http://localhost:11434",
        "max_vram": 8,
        "default_model": "qwen3-8b-local:latest",
    })


def run_commands(monkeypatch, commands):
    """Feed commands to the CLI one by one and stop at 'exit'."""
    it = iter(commands)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            return "exit"

    monkeypatch.setattr("builtins.input", fake_input)
    app = make_room(monkeypatch)
    app.run()


def test_help(monkeypatch, capsys):
    run_commands(monkeypatch, ["help"])
    out = capsys.readouterr().out
    assert "Available commands" in out
    assert "exit" in out


def test_unknown_command(monkeypatch, capsys):
    run_commands(monkeypatch, ["bogus"])
    out = capsys.readouterr().out
    assert "[Error] Unknown command" in out


def test_status(monkeypatch, capsys):
    run_commands(monkeypatch, ["status"])
    out = capsys.readouterr().out
    assert "Connection" in out
    assert "Ollama API is available" in out


def test_agents(monkeypatch, capsys):
    run_commands(monkeypatch, ["agents"])
    out = capsys.readouterr().out
    assert "system" in out


def test_model(monkeypatch, capsys):
    run_commands(monkeypatch, ["model"])
    out = capsys.readouterr().out
    assert "Current model" in out
    assert "qwen3-8b-local:latest" in out


def test_exit(monkeypatch, capsys):
    run_commands(monkeypatch, ["exit"])
    out = capsys.readouterr().out
    assert "Goodbye" in out


def test_system_info_command(monkeypatch, capsys):
    run_commands(monkeypatch, ["system info"])
    out = capsys.readouterr().out
    assert "ran system_info" in out


def test_system_unknown_command(monkeypatch, capsys):
    run_commands(monkeypatch, ["system bogus"])
    out = capsys.readouterr().out
    assert "Unknown system command" in out


def test_llm_generate_preserves_prompt_casing(monkeypatch, capsys):
    captured = {}

    class FakeLLMManagerCapture(FakeLLMManager):
        def generate(self, prompt):
            captured["prompt"] = prompt
            return {"response": "mock reply", "model": self.default_model}

    monkeypatch.setattr(main_module, "LLMManager", FakeLLMManagerCapture)
    monkeypatch.setattr(main_module, "ResourceManager", FakeResourceManager)
    monkeypatch.setattr(main_module, "SystemAgent", lambda: FakeSystemAgent())

    it = iter(["llm generate Hello WORLD", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
    app = main_module.ROMAI(config={
        "ollama_url": "http://localhost:11434",
        "max_vram": 8,
        "default_model": "qwen3-8b-local:latest",
    })
    app.run()
    assert captured["prompt"] == "Hello WORLD"
    out = capsys.readouterr().out
    assert "mock reply" in out
