"""Bounded live lookups with independent providers and short-lived positive caching."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser
import json
import re
import time
import urllib.parse
import urllib.request
from typing import List, Optional

_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="wordkin")
_TAG_RE = re.compile(r"<[^>]+>")


def _read(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "WordKin/1.0 (https://github.com/nagnitin/WordKin)"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read(3_000_000).decode("utf-8", errors="replace")


def _fetch_json(url, timeout=3.0):
    try:
        return json.loads(_read(url, timeout)), True
    except (OSError, ValueError):
        return None, False


def _from_dictionaryapi(word: str, timeout: float) -> tuple[Optional[dict], bool]:
    url = "https://api.dictionaryapi.dev/api/v2/entries/en/" + urllib.parse.quote(word)
    data, ok = _fetch_json(url, timeout=timeout)
    if not ok:
        return None, False
    if not isinstance(data, list) or not data:
        return None, True
    origins: List[str] = []
    defs: List[str] = []
    ipas: List[dict] = []
    seen_ipa = set()
    audio = []
    for e in data:
        if not isinstance(e, dict):
            continue
        if e.get("origin"):
            origins.append(str(e["origin"]))
        for ph in e.get("phonetics") or []:
            if isinstance(ph, dict) and str(ph.get("audio")).startswith("https://api.dictionaryapi.dev/"):
                audio.append(ph["audio"])
            if isinstance(ph, dict) and isinstance(ph.get("text"), str) and ph["text"].strip():
                txt = ph["text"].strip()
                if txt not in seen_ipa:
                    seen_ipa.add(txt)
                    audio_url = (ph.get("audio") or "").lower()
                    tags = ["US"] if "-us." in audio_url else (["UK"] if "-uk." in audio_url else [])
                    ipas.append({"ipa": txt, "tags": tags})
        if not ipas and e.get("phonetic"):
            ipas.append({"ipa": e["phonetic"], "tags": []})
        for m in e.get("meanings") or []:
            if not isinstance(m, dict):
                continue
            pos = m.get("partOfSpeech", "?")
            for d in (m.get("definitions") or [])[:2]:
                if isinstance(d, dict) and d.get("definition"):
                    defs.append(f"({pos}) {d['definition']}")
    return {
        "origin": " ".join(dict.fromkeys(origins)) or None,
        "definitions": defs[:6],
        "ipa": ipas[:4],
        "audio": audio[:2],
    }, True


def _from_wiktionary_rest(word: str, timeout: float) -> tuple[Optional[dict], bool]:
    url = "https://en.wiktionary.org/api/rest_v1/page/definition/" + urllib.parse.quote(word)
    data, ok = _fetch_json(url, timeout=timeout)
    if not ok or not isinstance(data, dict):
        return None, ok
    defs: List[str] = []
    for entry in data.get("en") or []:
        if not isinstance(entry, dict):
            continue
        pos = entry.get("partOfSpeech", "")
        for d in (entry.get("definitions") or [])[:2]:
            txt = unescape(_TAG_RE.sub("", d.get("definition") or "")).strip() if isinstance(d, dict) else ""
            if txt:
                defs.append(f"({pos}) {txt}" if pos else txt)
    if not defs:
        return None, True
    return {"origin": None, "definitions": defs[:6], "ipa": []}, True




def _from_free_dictionary(word, timeout):
    data, ok = _fetch_json("https://freedictionaryapi.com/api/v1/entries/en/" + urllib.parse.quote(word), timeout)
    if not isinstance(data, dict):
        return None, ok
    defs, ipas, examples, synonyms = [], [], [], []
    for entry in data.get("entries") or []:
        for item in entry.get("pronunciations") or []:
            if item.get("type") == "ipa" and item.get("text"):
                ipas.append({"ipa": item["text"], "tags": item.get("tags") or []})
        for sense in (entry.get("senses") or [])[:3]:
            if sense.get("definition"):
                defs.append(f"({entry.get('partOfSpeech', 'word')}) {sense['definition']}")
            examples.extend(x for x in sense.get("examples", []) if isinstance(x, str))
            synonyms.extend(x for x in sense.get("synonyms", []) if isinstance(x, str))
        synonyms.extend(x for x in entry.get("synonyms", []) if isinstance(x, str))
    return {"definitions": defs[:6], "ipa": ipas[:5], "examples": examples[:3], "synonyms": synonyms[:8]}, ok


class _EnglishPage(HTMLParser):
    """Extract English evidence only. Never display remote markup."""
    def __init__(self):
        super().__init__()
        self.english = False
        self.heading = ""
        self.capture = None
        self.out = {"ipa": [], "origin": None, "audio": [], "related": []}

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "h2":
            self.english = attr.get("id") == "English"
        if not self.english:
            return
        if tag in ("h2", "h3", "h4", "h5", "h6"):
            self.heading = attr.get("id", "")
            self.capture = None
        if tag == "source" and self.heading.startswith("Pronunciation"):
            src = urllib.parse.urljoin("https://en.wiktionary.org", attr.get("src", ""))
            if src.startswith("https://upload.wikimedia.org/") and src.endswith((".mp3", ".ogg", ".wav")):
                self.out["audio"].append(src)
        if self.capture:
            if self.capture[0] == tag:
                self.capture[1] += 1
            return
        if tag == "span" and "IPA" in attr.get("class", "").split() and self.heading.startswith("Pronunciation"):
            self.capture = [tag, 1, "ipa", []]
        elif tag == "p" and self.heading.startswith("Etymology") and not self.out["origin"]:
            self.capture = [tag, 1, "origin", []]
        elif tag == "a" and self.heading.startswith(("Derived_terms", "Related_terms")):
            self.capture = [tag, 1, "related", []]

    def handle_data(self, data):
        if self.capture:
            self.capture[3].append(data)

    def handle_endtag(self, tag):
        if not self.capture or tag != self.capture[0]:
            return
        self.capture[1] -= 1
        if self.capture[1]:
            return
        _, _, field, parts = self.capture
        self.capture = None
        value = " ".join("".join(parts).split())
        if field == "ipa" and value.startswith(("/", "[")) and "-" not in value:
            self.out["ipa"].append({"ipa": value, "tags": []})
        elif field == "origin" and value:
            self.out[field] = value[:800]
        elif field == "related" and value.replace("-", "").isalpha() and len(value) < 60:
            self.out[field].append(value)


def _from_page(word, timeout):
    page = _EnglishPage()
    page.feed(_read("https://en.wiktionary.org/w/rest.php/v1/page/" + urllib.parse.quote(word) + "/html", timeout))
    return page.out, True


_PROVIDERS = (
    ("Free Dictionary API", _from_free_dictionary),
    ("English Wiktionary", _from_page),
    ("DictionaryAPI.dev", _from_dictionaryapi),
    ("Wiktionary definitions", _from_wiktionary_rest),
)


class _NoEntry(Exception):
    pass


@lru_cache(maxsize=256)
def _cached_lookup(word, timeout, period):
    # Fetch in parallel but merge in fixed preference order, independent of latency.
    jobs = [_POOL.submit(provider, word, timeout) for _, provider in _PROVIDERS]
    done, pending = wait(jobs, timeout=timeout + 0.25)
    for job in pending:
        job.cancel()
    result = dict(definitions=[], ipa=[], examples=[], synonyms=[], related=[], audio=[], origin=None, sources=[])
    for (name, _), job in zip(_PROVIDERS, jobs):
        if job not in done or job.cancelled() or job.exception():
            continue
        data, _ = job.result()
        if not data or not any(data.values()):
            continue
        result["sources"].append(name)
        result["origin"] = result["origin"] or data.get("origin")
        for field in ("definitions", "ipa", "examples", "synonyms", "related", "audio"):
            if field == "definitions" and result[field]:
                continue
            for item in data.get(field) or []:
                if item not in result[field] and len(result[field]) < 8:
                    result[field].append(item)
    if not result["sources"]:
        raise _NoEntry  # Do not cache a miss or connection failure.
    return result


def lookup_online(word: str, timeout: float = 4.0) -> Optional[dict]:
    w = word.strip().lower().replace("’", "'")
    if not w or len(w) > 80 or not w.replace("-", "").replace("'", "").isalpha():
        return None
    try:
        return _cached_lookup(w, timeout, int(time.monotonic() // 600))
    except _NoEntry:
        return None


def recording(urls, timeout=3.0):
    """Try trusted dictionary mirrors within one deadline. Skip broken or non-audio responses."""
    end = time.monotonic() + timeout
    for url in urls:
        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        if not url.startswith(("https://upload.wikimedia.org/", "https://api.dictionaryapi.dev/")):
            continue
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "WordKin/1.0 (https://github.com/nagnitin/WordKin)"})
            with urllib.request.urlopen(request, timeout=remaining) as response:
                data = response.read(2_000_001)
            if not 100 < len(data) <= 2_000_000:
                continue
            if data.startswith(b"OggS"):
                return data, "audio/ogg"
            if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
                return data, "audio/wav"
            if data.startswith(b"ID3") or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
                return data, "audio/mpeg"
        except (OSError, ValueError):
            continue
    return None
