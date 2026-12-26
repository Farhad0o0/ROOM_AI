"""Tests for the OllamaClient compatibility shim (models.ollama_client)."""

import pytest

from models.ollama_client import (
    OllamaClient,
    GenerationResult,
    OllamaNotRunning,
)


def test_strip_thinking_with_block():
    raw = "کاربر سلام گفته، جواب بدهم\n\nسلام! چطور می‌توانم کمک کنم؟"
    text, thinking = OllamaClient._strip_thinking(raw)
    assert thinking == "کاربر سلام گفته، جواب بدهم"
    assert text == "سلام! چطور می‌توانم کمک کنم؟"


def test_strip_no_think_block():
    text, thinking = OllamaClient._strip_thinking("پاسخ ساده")
    assert text == "پاسخ ساده"
    assert thinking == ""


def test_result_dataclass_is_fast_enough():
    r = GenerationResult(text="ok", eval_rate=25.0)
    assert r.is_fast_enough is True
    r2 = GenerationResult(text="ok", eval_rate=5.0)
    assert r2.is_fast_enough is False


def test_status_report_without_ollama(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(client.llm, "check_connection", lambda: False)
    report = client.status_report()
    assert report["ollama_running"] is False
    assert "vram_used_mb" in report


def test_list_models_raises_when_not_running(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(client.llm, "check_connection", lambda: False)
    with pytest.raises(OllamaNotRunning):
        client.list_models()
