"""تست OllamaClient - بدون نیاز به مدل برای تست‌های 1 و 2"""

from ollama_client import (
    OllamaClient,
    GenerationResult,
    OllamaNotRunning,
    ModelNotLoaded,
)


def test_status_report():
    """1. گزارش وضعیت حتی وقتی Ollama خاموش است کرش نکند"""
    client = OllamaClient()
    report = client.status_report()
    assert "ollama_running" in report
    assert "vram_used_mb" in report
    print(f"[PASS] 1. Status report: running={report['ollama_running']}")


def test_strip_thinking():
    """2. جدا کردن بلوک = "سلام! چطور می‌توانم کمک کنم؟"
    text, thinking = OllamaClient._strip_thinking(raw)
    assert thinking == "کاربر سلام گفته، جواب بدهم"
    assert text == "سلام! چطور می‌توانم کمک کنم؟"
    print(f"[PASS] 2. Strip thinking: '{text}'")


def test_strip_no_think_block():
    """3. پاسخ بدون بلوک think دست‌نخورده بماند"""
    text, thinking = OllamaClient._strip_thinking("پاسخ ساده")
    assert text == "پاسخ ساده" and thinking == ""
    print("[PASS] 3. No think block")


def test_not_running_error():
    """4. وقتی Ollama نیست، خطای واضح بدهد نه کرش"""
    client = OllamaClient(host="http://localhost:19999")
    try:
        client.list_models()
        assert False, "باید خطا می‌داد"
    except OllamaNotRunning:
        print("[PASS] 4. NotRunning error handled")


def test_result_dataclass():
    """5. محاسبه is_fast_enough"""
    r = GenerationResult(text="ok", eval_rate=25.0)
    assert r.is_fast_enough
    r2 = GenerationResult(text="ok", eval_rate=5.0)
    assert not r2.is_fast_enough
    print("[PASS] 5. is_fast_enough")


if __name__ == "__main__":
    test_status_report()
    test_strip_thinking()
    test_strip_no_think_block()
    test_not_running_error()
    test_result_dataclass()
    print("\n=== همه تست‌ها پاس شد ===")