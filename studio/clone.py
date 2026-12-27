"""Zero-shot voice cloning with Coqui XTTS-v2.
The model takes a short reference clip (5-10 s) and the text to say, and generates
speech in that voice without any training. The XTTS-v2 licence is non-commercial.
"""
from functools import lru_cache

import soundfile as sf

LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl",
             "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"]
MIN_SECONDS, MAX_CHARS = 3, 250


@lru_cache(maxsize=1)
def load_model():
    import torch
    from TTS.api import TTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)


def check_inputs(reference_wav, text, language):
    if language not in LANGUAGES:
        raise ValueError(f"Language must be one of {LANGUAGES}")
    if not text.strip():
        raise ValueError("Text is empty.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text is too long ({len(text)} > {MAX_CHARS} characters).")
    info = sf.info(reference_wav)  # also fails for unreadable audio
    if info.duration < MIN_SECONDS:
        raise ValueError(f"Reference clip is {info.duration:.1f}s; use 5-10 s of clear speech.")


def clone(reference_wav, text, out_path, language="en"):
    check_inputs(reference_wav, text, language)
    load_model().tts_to_file(text=text, speaker_wav=reference_wav,
                             language=language, file_path=out_path)
    return out_path
