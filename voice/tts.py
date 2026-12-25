import asyncio
import edge_tts
import pygame
import tempfile
import os

class TTS:
    def __init__(self, voice="fa-IR-FaridNeural"):
        """
        voice choices:
          fa-IR-FaridNeural   - مرد فارسی
          fa-IR-GoharNeural   - زن فارسی
          en-US-JennyNeural   - زن انگلیسی
        """
        self.voice = voice
        pygame.mixer.init()

    async def _generate(self, text, output_path):
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_path)

    def speak(self, text):
        """تبدیل متن به صدا و پخش"""
        if not text.strip():
            return

        # فایل موقت
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp_path = tmp.name
        tmp.close()

        try:
            asyncio.run(self._generate(text, tmp_path))

            # پخش صدا
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)

        except Exception as e:
            print(f"خطای TTS: {e}")

        finally:
            # پاک کردن فایل موقت
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def change_voice(self, voice):
        """تغییر صدا"""
        self.voice = voice
        print(f"✓ صدای TTS تغییر کرد: {voice}")