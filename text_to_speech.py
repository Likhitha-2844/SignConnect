"""
Multilingual Text-to-Speech (TTS) Module
Supports: English, Hindi, Kannada, Tamil, Telugu (and other gTTS ISO codes).
"""

import io
import logging

logger = logging.getLogger(__name__)

GTTS_LANG_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
}


def get_audio_bytes(text: str, language: str = "English") -> bytes:
    from gtts import gTTS

    lang_code = GTTS_LANG_CODES.get(
        language, language.lower()[:2] if len(language) >= 2 else "en"
    )
    audio_io = io.BytesIO()
    tts = gTTS(text=text, lang=lang_code, slow=False)
    tts.write_to_fp(audio_io)
    audio_io.seek(0)
    return audio_io.getvalue()
