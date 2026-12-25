"""
VoiceLoop - حلقه اصلی گفتگوی صوتی

جریان:
  میکروفون → STT → LLM → TTS → بلندگو
"""

import os
import sys
import time
import logging
import tempfile

from .stt import STT
from .tts import TTS

logger = logging.getLogger(__name__)

# دستورات خروج
EXIT_WORDS = {"خروج", "quit", "exit", "خداحافظ", "ببند"}


class VoiceLoop:
    """حلقه گفتگوی صوتی: ضبط ← تشخیص ← پاسخ ← پخش"""

    def __init__(self, llm_client, stt: STT | None = None, tts: TTS | None = None):
        self.llm = llm_client
        self.stt = stt or STT()
        self.tts = tts or TTS()
        self.conversation_history: list[dict] = []
        self.running = False

    def start(self):
        """شروع حلقه صوتی"""
        self.running = True
        print("\n🎤 حالت صوتی فعال شد. حرف بزنید...")
        print("   برای خروج بگویید: «خروج» یا «خداحافظ»\n")

        # پیام خوش‌آمد
        welcome = "سلام! من ROOM_AI هستم. چطور می‌توانم کمکتان کنم؟"
        self._speak(welcome)

        while self.running:
            try:
                self._single_turn()
            except KeyboardInterrupt:
                print("\n⏹  توقف توسط کاربر.")
                self.running = False
            except Exception as exc:
                logger.error(f"Voice loop error: {exc}")
                self._speak("متأسفانه مشکلی پیش آمد. دوباره تلاش کنید.")
                time.sleep(1)

        self._cleanup()
        print("👋 خداحافظ!")

    def stop(self):
        """توقف حلقه"""
        self.running = False

    # ─────────────────────────────────────────

    def _single_turn(self):
        """یک دور گفتگو: ضبط → تشخیص → LLM → TTS"""

        # 1. ضبط صدا
        print("🎙  در حال گوش دادن...")
        audio_path = self.stt.record_audio()

        if not audio_path or os.path.getsize(audio_path) < 1000:
            print("   (صدایی شنیده نشد)")
            return

        # 2. تبدیل به متن
        print(" در حال تبدیل گفتار به متن...")
        text = self.stt.transcribe(audio_path)

        if not text or not text.strip():
            print("   (متنی تشخیص داده نشد)")
            self._cleanup_file(audio_path)
            return

        print(f"   شما گفتید: «{text}»")

        # 3. بررسی دستور خروج
        if text.strip().lower() in EXIT_WORDS:
            self._speak("خداحافظ! روز خوبی داشته باشید.")
            self.running = False
            self._cleanup_file(audio_path)
            return

        # 4. ارسال به LLM
        print("🤖 در حال فکر کردن...")
        self.conversation_history.append({"role": "user", "content": text})

        try:
            reply = self.llm.chat(self.conversation_history)
        except Exception as exc:
            logger.error(f"LLM error: {exc}")
            self._speak("متأسفانه در پردازش مشکلی پیش آمد.")
            self.conversation_history.pop()  # حذف پیام ناموفق
            self._cleanup_file(audio_path)
            return

        self.conversation_history.append({"role": "assistant", "content": reply})
        print(f"   پاسخ: {reply[:100]}{'...' if len(reply) > 100 else ''}")

        # 5. تبدیل متن به گفتار و پخش
        self._speak(reply)

        # پاک کردن فایل موقت
        self._cleanup_file(audio_path)

    def _speak(self, text: str):
        """تبدیل متن به صوت و پخش"""
        try:
            audio_path = self.tts.synthesize(text)
            self.tts.play(audio_path)
            self._cleanup_file(audio_path)
        except Exception as exc:
            logger.error(f"TTS error: {exc}")
            print(f"   [صوتی پخش نشد] {text}")

    def _cleanup_file(self, path: str | None):
        """حذف فایل موقت"""
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _cleanup(self):
        """پاکسازی نهایی"""
        pass