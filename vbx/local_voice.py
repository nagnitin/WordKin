"""Synchronous offline PCM synthesis. eSpeak has process-wide voice and callback state."""
import ctypes as c
import threading
import re
from functools import lru_cache

import numpy as np

_lock = threading.Lock()
_callback = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int, c.c_void_p)
_codes = dict(zip(
    "eɪ aɪ ɔɪ aʊ oʊ əʊ iː uː ɑː ɔː ɜː tʃ dʒ ɚ ɝ ɹ ɡ ʃ ʒ ð θ ŋ ɾ ɪ ɛ æ ʌ ə ʊ ɒ ɑ ɔ ɜ i u a ɐ".split(),
    "eI aI OI aU oU @U i: u: A: O: 3: tS dZ @r 3: r g S Z D T N t I E a V @ U 0 A: O: 3: i: u: a V".split()
))
_codes.update({"æɪ": "eI", "ɑɪ": "aI", "ɐʊ": "oU", "ʉː": "u:", "eː": "eI",
               "oː": "oU", "o": "oU", "e": "E", "ʧ": "tS", "ʤ": "dZ"})
_codes.update({ch: ch for ch in "pbtdkgfvszmnlrhwj"})


def _phones(ipa, stress):
    result = []
    accent = {1: "'", 2: ","}.get(stress, "")
    while ipa:
        token = ipa[:2] if ipa[:2] in _codes else ipa[0]
        if token not in _codes:
            return ""
        if token[0] in "aeiouɑɔɐɜɝɚʊɪɛæʌəɒʉ":
            result.append(accent)
            accent = ""
        result.append(_codes[token])
        ipa = ipa[len(token):]
    return "".join(result)


@lru_cache(maxsize=1)
def _engine():
    import espeakng_loader as loader

    lib = loader.load_library()
    rate = lib.espeak_Initialize(2, 0, loader.get_data_path().encode(), 0x8000)
    if rate <= 0:
        raise OSError("Offline voice unavailable")
    lib.espeak_Synth.argtypes = [c.c_char_p, c.c_size_t, c.c_uint, c.c_int,
                                 c.c_uint, c.c_uint, c.c_void_p, c.c_void_p]
    chunks = []

    @_callback
    def collect(ptr, count, events):
        if ptr and count > 0:
            chunks.append(c.string_at(ptr, count * 2))
        return 0

    lib.espeak_SetSynthCallback(collect)
    return lib, rate, chunks, collect


@lru_cache(maxsize=512)
def estimate_ipa(word, locale):
    """Request phonemes from the same local engine used for audio."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z'-]{1,63}", word):
        return ""
    with _lock:
        try:
            lib, *_ = _engine()
            voice = b"en-us" if locale.lower() == "en-us" else b"en"
            if lib.espeak_SetVoiceByName(voice):
                return ""
            convert = lib.espeak_TextToPhonemes
            convert.argtypes = [c.POINTER(c.c_void_p), c.c_int, c.c_int]
            convert.restype = c.c_char_p
            buf = c.create_string_buffer(word.encode())
            ptr = c.cast(buf, c.c_void_p)
            result = convert(c.byref(ptr), 1, 2)
            if not result or ptr.value:
                return ""
            return result.decode().replace("ᵻ", "ɪ").replace("ɹ̩", "ɚ")
        except (ImportError, OSError, AttributeError, UnicodeError):
            return ""


def synthesize(word, locale, syllables, ipa, stress, encode):
    with _lock:
        lib, rate, chunks, callback = _engine()
        voice = "en-us" if locale.lower() == "en-us" else "en-gb"
        if lib.espeak_SetVoiceByName(b"en" if voice == "en-gb" else voice.encode()):
            return None
        # eSpeak parameter 1 is the speaking rate in words per minute.
        lib.espeak_SetParameter(1, 150, 0)
        parts = [_phones(s, st) for s, st in zip(ipa, stress)]
        if len(parts) != len(syllables) or not all(parts):
            parts = [""] * len(syllables)
        items = []
        for text, phones in zip([word, *syllables], ["".join(parts), *parts]):
            data = (f"[[{phones}]]" if phones else text).encode()
            chunks.clear()
            if lib.espeak_Synth(data, len(data)+1, 0, 1, 0, 257 if phones else 1, None, None) or not chunks:
                return None
            pcm = np.frombuffer(b"".join(chunks), dtype="<i2")
            items.append({"wav": encode(pcm, rate)[0]})
        return {"voice": "eSpeak NG " + voice, "exact_accent": locale.lower() == voice, "items": items}
