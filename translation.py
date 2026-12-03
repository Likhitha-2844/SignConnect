"""
Enhanced Multilingual Translation Module
Supports: English, Hindi, Kannada, Tamil, Telugu (and extensible ISO language names/codes).
Combines:
1. Offline dictionary for fast, deterministic translation of core ISL words/phrases
2. Google Translate GTX endpoint & deep-translator fallback for arbitrary sentences
3. LRU in-memory cache
"""

import json
import logging
import urllib.parse
import urllib.request
from functools import lru_cache

logger = logging.getLogger(__name__)

LANGUAGE_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
    "en": "en",
    "hi": "hi",
    "kn": "kn",
    "ta": "ta",
    "te": "te",
}

OFFLINE_TRANSLATIONS = {
    "ball": {"Hindi": "गेंद", "Kannada": "ಬಾಲ್", "Tamil": "பந்து", "Telugu": "బంతి"},
    "hello": {"Hindi": "नमस्ते", "Kannada": "ನಮಸ್ಕಾರ", "Tamil": "வணக்கம்", "Telugu": "నమస్కారం"},
    "hi": {"Hindi": "नमस्ते", "Kannada": "ನಮಸ್ಕಾರ", "Tamil": "வணக்கம்", "Telugu": "నమస్కారం"},
    "namaste": {"Hindi": "नमस्ते", "Kannada": "ನಮಸ್ಕಾರ", "Tamil": "வணக்கம்", "Telugu": "నమస్కారం"},
    "thank you": {"Hindi": "धन्यवाद", "Kannada": "ಧನ್ಯವಾದಗಳು", "Tamil": "நன்றி", "Telugu": "ధన్యవాదాలు"},
    "thanks": {"Hindi": "धन्यवाद", "Kannada": "ಧನ್ಯವಾದಗಳು", "Tamil": "நன்றி", "Telugu": "ధన్యవాదాలు"},
    "yes": {"Hindi": "हाँ", "Kannada": "ಹೌದು", "Tamil": "ஆம்", "Telugu": "అవును"},
    "no": {"Hindi": "नहीं", "Kannada": "ಇಲ್ಲ", "Tamil": "இல்லை", "Telugu": "కాదు"},
    "help": {"Hindi": "मदद", "Kannada": "ಸಹಾಯ", "Tamil": "உதவி", "Telugu": "సహాయం"},
    "please": {"Hindi": "कृपया", "Kannada": "ದಯವಿಟ್ಟು", "Tamil": "தயவுசெய்து", "Telugu": "దయచేసి"},
    "sorry": {"Hindi": "माफ़ कीजिए", "Kannada": "ಕ್ಷಮಿಸಿ", "Tamil": "மன்னிக்கவும்", "Telugu": "క్షమించండి"},
    "water": {"Hindi": "पानी", "Kannada": "ನೀರು", "Tamil": "தண்ணீர்", "Telugu": "నీరు"},
    "food": {"Hindi": "खाना", "Kannada": "ಆಹಾರ", "Tamil": "உணவு", "Telugu": "ఆహారం"},
    "doctor": {"Hindi": "डॉक्टर", "Kannada": "ವೈದ್ಯರು", "Tamil": "மருத்துவர்", "Telugu": "డాక్టర్"},
    "hospital": {"Hindi": "अस्पताल", "Kannada": "ಆಸ್ಪತ್ರೆ", "Tamil": "மருத்துவமனை", "Telugu": "ఆసుపత్రి"},
    "school": {"Hindi": "स्कूल", "Kannada": "ಶಾಲೆ", "Tamil": "பள்ளி", "Telugu": "పాఠశాల"},
    "good": {"Hindi": "अच्छा", "Kannada": "ಒಳ್ಳೆಯದು", "Tamil": "நல்லது", "Telugu": "మంచిది"},
    "morning": {"Hindi": "सुबह", "Kannada": "ಬೆಳಿಗ್ಗೆ", "Tamil": "காலை", "Telugu": "ఉదయం"},
    "good morning": {"Hindi": "सुप्रभात", "Kannada": "ಶುಭೋದಯ", "Tamil": "காலை வணக்கம்", "Telugu": "శుభోదయం"},
    "how are you": {"Hindi": "आप कैसे हैं?", "Kannada": "ನೀವು ಹೇಗಿದ್ದೀರಿ?", "Tamil": "நீங்கள் எப்படி இருக்கிறீர்கள்?", "Telugu": "మీరు ఎలా ఉన్నారు?"},
    "how are you?": {"Hindi": "आप कैसे हैं?", "Kannada": "ನೀವು ಹೇಗಿದ್ದೀರಿ?", "Tamil": "நீங்கள் எப்படி இருக்கிறீர்கள்?", "Telugu": "మీరు ఎలా ఉన్నారు?"},
    "my name is": {"Hindi": "मेरा नाम है", "Kannada": "ನನ್ನ ಹೆಸರು", "Tamil": "என் பெயர்", "Telugu": "నా పేరు"},
    "stop": {"Hindi": "रुको", "Kannada": "ನಿಲ್ಲಿಸಿ", "Tamil": "நிறுத்து", "Telugu": "ఆపు"},
    "wait": {"Hindi": "इंतज़ार करें", "Kannada": "ಕಾಯಿರಿ", "Tamil": "காத்திருங்கள்", "Telugu": "వేచి ఉండండి"},
    "love": {"Hindi": "प्यार", "Kannada": "ಪ್ರೀತಿ", "Tamil": "அன்பு", "Telugu": "ప్రేమ"},
    "family": {"Hindi": "परिवार", "Kannada": "ಕುಟುಂಬ", "Tamil": "குடும்பம்", "Telugu": "కుటుంబం"},
    "friend": {"Hindi": "दोस्त", "Kannada": "ಸ್ನೇಹಿತ", "Tamil": "நண்பர்", "Telugu": "స్నేహితుడు"},
    "home": {"Hindi": "घर", "Kannada": "ಮನೆ", "Tamil": "வீடு", "Telugu": "ఇల్లు"},
    "welcome": {"Hindi": "स्वागत है", "Kannada": "ಸ್ವಾಗತ", "Tamil": "நல்வரவு", "Telugu": "స్వాగతం"},
}


@lru_cache(maxsize=512)
def _online_translate(text: str, target_code: str) -> str:
    try:
        from deep_translator import GoogleTranslator

        res = GoogleTranslator(source="en", target=target_code).translate(text)
        if res:
            return res
    except Exception:
        pass

    try:
        q = urllib.parse.quote(text)
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl={target_code}&dt=t&q={q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], list):
                return "".join(chunk[0] for chunk in data[0] if chunk and chunk[0])
    except Exception as exc:
        logger.debug(f"Online translation fallback notice: {exc}")

    return ""


def translate_text(text: str, language: str = "English") -> str:
    clean = (text or "").strip()
    if not clean:
        return ""

    lang_norm = (language or "English").strip()
    if lang_norm.lower() in ("english", "en"):
        return clean

    key = clean.lower()
    if key in OFFLINE_TRANSLATIONS and lang_norm in OFFLINE_TRANSLATIONS[key]:
        return OFFLINE_TRANSLATIONS[key][lang_norm]

    target_code = LANGUAGE_CODES.get(lang_norm, lang_norm.lower()[:2])
    online = _online_translate(clean, target_code)
    if online:
        return online

    # Word-by-word offline dictionary fallback
    words = clean.split()
    if len(words) > 1:
        mapped = []
        any_mapped = False
        for w in words:
            w_key = w.lower().strip(".,!?")
            if w_key in OFFLINE_TRANSLATIONS and lang_norm in OFFLINE_TRANSLATIONS[w_key]:
                mapped.append(OFFLINE_TRANSLATIONS[w_key][lang_norm])
                any_mapped = True
            else:
                mapped.append(w)
        if any_mapped:
            return " ".join(mapped)

    return clean
