"""تست اتصال مدل محلی Ollama"""

import logging
logging.basicConfig(level=logging.INFO)

from llm.local_llm import LocalLLM

llm = LocalLLM(model="gemma4:12b-it-qat")

print("--- Test 1: Availability ---")
print("Ollama available:", llm.is_available())

print("\n--- Test 2: Installed models ---")
for m in llm.list_models():
    print("  ", m)

print("\n--- Test 3: Simple Persian chat ---")
reply = llm.generate(
    "سلام. در یک جمله خودت را معرفی کن.",
    system="تو ROOM_AI هستی، دستیار هوشمند دسکتاپ. کوتاه جواب بده.",
)
print("Reply:", reply)

print("\n--- Test 4: Streaming ---")
print("Stream: ", end="")
for token in llm.chat(
    [{"role": "user", "content": "عدد ۷ را به فارسی بنویس و یک جمله درباره‌اش بگو."}],
    stream=True,
):
    print(token, end="", flush=True)
print()

print("\nAll LLM tests done!")