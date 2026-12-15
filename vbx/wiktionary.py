"""Wiktionary data via Kaikki/Wiktextract JSONL, stored in a local SQLite index.

Get the English file from https://kaikki.org (very large, several GB), then run
scripts/build_wikt_index.py once. Wiktionary text is CC BY-SA: credit it.
"""
from __future__ import annotations

import datetime
import gzip
import json
import sqlite3
from pathlib import Path
from typing import Callable, Dict, List, Optional

LANG_NAMES = {
    "en": "English", "enm": "Middle English", "ang": "Old English", "la": "Latin",
    "LL.": "Late Latin", "ML.": "Medieval Latin", "fr": "French", "fro": "Old French",
    "frm": "Middle French", "xno": "Anglo-Norman", "grc": "Ancient Greek", "el": "Greek",
    "de": "German", "goh": "Old High German", "nl": "Dutch", "non": "Old Norse",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese", "ar": "Arabic", "hi": "Hindi",
    "sa": "Sanskrit", "fa": "Persian", "tr": "Turkish", "ru": "Russian", "ro": "Romanian",
    "ine-pro": "Proto-Indo-European", "gem-pro": "Proto-Germanic",
    "gmw-pro": "Proto-West Germanic", "itc-pro": "Proto-Italic", "cel-pro": "Proto-Celtic",
    "ja": "Japanese", "zh": "Chinese", "he": "Hebrew", "bn": "Bengali", "as": "Assamese",
}
_AFFIX_TEMPLATES = {"affix", "af", "suffix", "prefix", "confix", "compound", "com",
                    "surf", "surface analysis", "pre", "suf"}
_ORIGIN_TEMPLATES = {"inh", "inherited", "der", "derived", "bor", "borrowed", "lbor",
                     "slbor", "calque", "cal", "clq"}


def lang_name(code: Optional[str]) -> str:
    return LANG_NAMES.get(code or "", code or "unknown language")


def _clean(s) -> Optional[str]:
    return s.strip() if isinstance(s, str) and s.strip() else None


def _words(items) -> List[str]:
    out = []
    for it in items or []:
        w = it.get("word") if isinstance(it, dict) else it
        if isinstance(w, str) and w:
            out.append(w)
    return out


def _sense_details(senses, limit: int = 8) -> List[dict]:
    """Meanings with usage tags, an example sentence, synonyms and the word they are a form of."""
    out: List[dict] = []
    for sn in senses or []:
        if not isinstance(sn, dict):
            continue
        g = [x for x in (sn.get("glosses") or []) if isinstance(x, str) and x.strip()]
        if not g:
            continue
        text = g[0] if len(g) == 1 else f"{g[0]}: {g[-1]}"
        tags = [t for t in (sn.get("tags") or []) if isinstance(t, str) and t != "form-of"][:2]
        form_of = None
        for key in ("form_of", "alt_of"):
            fo = sn.get(key)
            if isinstance(fo, list) and fo and isinstance(fo[0], dict) and fo[0].get("word"):
                form_of = fo[0]["word"]
                break
        ex = next((e["text"].strip()[:200] for e in (sn.get("examples") or [])
                   if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip()), None)
        syn = [x["word"] for x in (sn.get("synonyms") or []) if isinstance(x, dict) and x.get("word")][:5]
        out.append({"gloss": text[:300], "tags": tags, "form_of": form_of, "example": ex, "synonyms": syn})
        if len(out) >= limit:
            break
    return out


def _meanings(senses, limit: int = 8) -> List[str]:
    """Plain-text meanings, with usage tags such as (archaic)."""
    return [(f"({', '.join(d['tags'])}) " if d["tags"] else "") + d["gloss"] for d in _sense_details(senses, limit)]


def _ipa_list(sounds, limit: int = 6) -> List[dict]:
    out = []
    for sd in sounds or []:
        if isinstance(sd, dict) and isinstance(sd.get("ipa"), str) and sd["ipa"].strip():
            out.append({"ipa": sd["ipa"].strip(), "tags": [t for t in (sd.get("tags") or []) if isinstance(t, str)]})
            if len(out) >= limit:
                break
    return out


def build_index(jsonl_path: Path, db_path: Path, lang_code: str = "en",
                progress: Optional[Callable[[int], None]] = None) -> Dict[str, int]:
    """Stream the JSONL file into SQLite. Malformed lines are counted and skipped."""
    jsonl_path, db_path = Path(jsonl_path), Path(db_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"{jsonl_path} not found")
    tmp = db_path.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.execute("""CREATE TABLE entries(key TEXT, word TEXT, pos TEXT, etymology TEXT,
                   templates TEXT, derived TEXT, related TEXT, gloss TEXT, senses TEXT,
                   detail TEXT, ipa TEXT, etym_num INTEGER, etym_links TEXT)""")
    con.execute("""CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)""")
    con.executemany("INSERT INTO meta VALUES (?,?)", [
        ("built_utc", datetime.datetime.now(datetime.timezone.utc).isoformat()),
        ("lang_code", lang_code),
        ("source_name", jsonl_path.name),
    ])
    stats = {"lines": 0, "kept": 0, "bad": 0}
    batch = []
    opener = gzip.open if jsonl_path.suffix == ".gz" else open
    with opener(jsonl_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["lines"] += 1
            try:
                o = json.loads(line)
                if o.get("lang_code") != lang_code or not isinstance(o.get("word"), str):
                    continue
                details = _sense_details(o.get("senses"))
                meanings = [(f"({', '.join(d['tags'])}) " if d["tags"] else "") + d["gloss"] for d in details]
                batch.append((o["word"].lower(), o["word"], o.get("pos"),
                              o.get("etymology_text"),
                              json.dumps(o.get("etymology_templates") or []),
                              json.dumps(_words(o.get("derived"))),
                              json.dumps(_words(o.get("related"))),
                              meanings[0] if meanings else None, json.dumps(meanings),
                              json.dumps(details), json.dumps(_ipa_list(o.get("sounds"))),
                              o.get("etymology_number"),
                              json.dumps(o.get("etymology_links") or [])))
                stats["kept"] += 1
            except Exception:  # noqa: BLE001
                stats["bad"] += 1
                continue
            if len(batch) >= 5000:
                con.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
                batch.clear()
                if progress:
                    progress(stats["lines"])
    if batch:
        con.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
    con.execute("CREATE INDEX idx_key ON entries(key)")
    con.commit()
    con.close()
    tmp.replace(db_path)
    return stats


class WiktIndex:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.con = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
        cols = {r[1] for r in self.con.execute("PRAGMA table_info(entries)")}
        self.has_senses, self.has_detail, self.has_ipa = "senses" in cols, "detail" in cols, "ipa" in cols
        self.has_etym_meta = "etym_num" in cols and "etym_links" in cols

    @classmethod
    def open_if_exists(cls, db_path: Path) -> Optional["WiktIndex"]:
        try:
            return cls(db_path) if Path(db_path).exists() else None
        except Exception:  # noqa: BLE001
            return None

    def lookup(self, word: str) -> List[dict]:
        cols = ["word", "pos", "etymology", "templates", "derived", "related", "gloss"]
        cols += [c for c, ok in (
            ("senses", self.has_senses), ("detail", self.has_detail), ("ipa", self.has_ipa),
            ("etym_num", self.has_etym_meta), ("etym_links", self.has_etym_meta),
        ) if ok]
        rows = self.con.execute(f"SELECT {','.join(cols)} FROM entries WHERE key=?", (word.strip().lower(),)).fetchall()

        def load(x):
            try:
                return json.loads(x) if x else []
            except Exception:  # noqa: BLE001
                return []
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            senses = load(d.get("senses"))
            if not senses and d.get("gloss"):
                senses = [d["gloss"]]
            out.append({"word": d["word"], "pos": d["pos"], "etymology": d["etymology"],
                        "templates": load(d["templates"]), "derived": load(d["derived"]),
                        "related": load(d["related"]), "gloss": d["gloss"], "senses": senses,
                        "detail": load(d.get("detail")), "ipa": load(d.get("ipa")),
                        "etym_num": d.get("etym_num"), "etym_links": load(d.get("etym_links"))})
        return out

    def first_gloss(self, word: str) -> Optional[str]:
        for e in self.lookup(word):
            if e["gloss"]:
                return e["gloss"]
        return None


def _args(t: dict) -> Dict[str, str]:
    a = t.get("args") or {}
    return {str(k): v for k, v in a.items() if isinstance(v, str)}


def parse_etymology(entry: dict) -> Dict[str, list]:
    """Pull structured parts and origin chain out of Wiktionary templates."""
    parts: List[dict] = []
    chain: List[dict] = []
    for t in entry.get("templates") or []:
        if not isinstance(t, dict):
            continue
        name, a = t.get("name"), _args(t)
        if name in _AFFIX_TEMPLATES and not parts:
            nums = sorted(int(k) for k in a if k.isdigit() and int(k) >= 2)
            texts = [_clean(a.get(str(n))) for n in nums]
            glosses = [_clean(a.get("t%d" % n)) or _clean(a.get("gloss%d" % n)) for n in nums]
            items = [(x, g) for x, g in zip(texts, glosses) if x]
            if name in ("suffix", "suf"):
                items = [(x if i == 0 else ("-" + x.lstrip("-")), g) for i, (x, g) in enumerate(items)]
            elif name in ("prefix", "pre"):
                last = len(items) - 1
                items = [(x if i == last else (x.rstrip("-") + "-"), g) for i, (x, g) in enumerate(items)]
            parts = [{"text": x, "gloss": g} for x, g in items]
        elif name in _ORIGIN_TEMPLATES:
            word = _clean(a.get("3")) or _clean(a.get("2"))
            code = _clean(a.get("2")) if _clean(a.get("3")) else _clean(a.get("1"))
            if word:
                chain.append({"relation": name, "lang": lang_name(code), "word": word,
                              "gloss": _clean(a.get("t")) or _clean(a.get("5"))})
    return {"parts": parts, "chain": chain, "text": entry.get("etymology") or ""}


def part_meaning(wikt: WiktIndex, part: str) -> Optional[str]:
    """Look up an affix or stem. Tries 'able', '-able', 'able-'."""
    p = part.strip()
    core = p.strip("-")
    for form in dict.fromkeys([p, core, "-" + core, core + "-"]):
        if not form:
            continue
        g = wikt.first_gloss(form)
        if g:
            return g
    return None


def resolve_meanings(wikt: "WiktIndex", word: str, per_pos: int = 6) -> List[dict]:
    """Meanings per part of speech. A sense that only says 'plural of X' or 'past tense of X'
    is expanded with the meanings of X, so inflected words still get a real definition."""
    out = []
    for e in wikt.lookup(word):
        det = e.get("detail") or [{"gloss": g, "tags": [], "form_of": None, "example": None, "synonyms": []}
                                   for g in e["senses"]]
        items = []
        for d in det[:per_pos]:
            item = dict(d)
            if d.get("form_of"):
                lem = []
                for le in wikt.lookup(d["form_of"]):
                    lem += [x for x in le["senses"][:3] if not x.lower().startswith(("plural of", "past tense of"))]
                    if len(lem) >= 3:
                        break
                item["lemma"], item["lemma_senses"] = d["form_of"], lem[:3]
            items.append(item)
        if items:
            out.append({"pos": e.get("pos"), "word": e["word"], "items": items, "total": len(det)})
    return out
