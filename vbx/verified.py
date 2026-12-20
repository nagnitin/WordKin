"""Researcher and linguist verification workflow for WordKin.

Supports three plain-CSV workflows (UTF-8, Excel/spreadsheet friendly):

1. Legacy relation-level store (`data/verified_relations.csv`):
   columns: base, relative, ending, status, note, reviewer
   status: accepted | rejected | uncertain | needs_investigation | needs_review | (absent = unreviewed).

2. Case-level Lexical Conservatism verification store (`data/case_verification.csv`):
   Verifies every competing-explanation case across six checks plus status & notes.

3. Structured Candidate-Relationship Verification workflow (`data/relationship_verification.csv`):
   Exact 10-field linguistic audit table with CSV import and export:
   - derived_word, immediate_base, remote_relative, relationship_type,
     morphological_justification, pronunciation_evidence, stress_position,
     source, reviewer_decision, reviewer_notes
   Decisions: Unreviewed | Accepted | Rejected | Uncertain | Needs further investigation.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from . import config

import hashlib
import sqlite3
from contextlib import closing
from functools import wraps

PATH = config.DATA_DIR / "verified_relations.csv"
FIELDS = ["base", "relative", "ending", "status", "note", "reviewer"]
STATUSES = ("unreviewed", "accepted", "rejected", "uncertain", "needs_investigation", "needs_review")

STATUS_LABELS: Dict[str, str] = {
    "unreviewed": "Unreviewed",
    "accepted": "Accepted",
    "rejected": "Rejected",
    "uncertain": "Uncertain",
    "needs_investigation": "Needs further investigation",
    "needs_review": "Needs further review",
}
_LABEL_TO_STATUS: Dict[str, str] = {
    "unreviewed": "unreviewed",
    "accepted": "accepted",
    "rejected": "rejected",
    "uncertain": "uncertain",
    "needs_investigation": "needs_investigation",
    "needs further investigation": "needs_investigation",
    "needs investigation": "needs_investigation",
    "needs_review": "needs_review",
    "needs further review": "needs_review",
    "needs review": "needs_review",
}

CASE_PATH = config.DATA_DIR / "case_verification.csv"
CASE_CHECK_FIELDS = [
    "base_correct",
    "remote_relatives_relevant",
    "synchronically_valid",
    "property_extracted_ok",
    "observed_pron_reliable",
    "genuine_competing_case",
]
CASE_FIELDS = [
    "target_word",
    "affix",
    "immediate_base",
    "family_id",
    "status",
    *CASE_CHECK_FIELDS,
    "remote_verdicts",
    "reviewer",
    "notes",
    "updated_at",
]

RELATION_CANDIDATE_PATH = config.DATA_DIR / "relationship_verification.csv"
RELATION_CANDIDATE_FIELDS = [
    "derived_word",
    "immediate_base",
    "remote_relative",
    "relationship_type",
    "morphological_justification",
    "pronunciation_evidence",
    "stress_position",
    "source",
    "reviewer_decision",
    "reviewer_notes",
]


def normalize_status(raw: Optional[str]) -> str:
    key = (raw or "unreviewed").strip().lower()
    return _LABEL_TO_STATUS.get(key, "unreviewed")


def status_label(status: Optional[str]) -> str:
    return STATUS_LABELS.get(normalize_status(status), "Unreviewed")


def load(path: Path = PATH) -> Dict[Tuple[str, str], dict]:
    out: Dict[Tuple[str, str], dict] = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("base") and r.get("relative"):
                    out[(r["base"].lower(), r["relative"].lower())] = r
    except FileNotFoundError:
        pass
    return out


def status_of(base: str, relative: str, store: Dict[Tuple[str, str], dict]) -> str:
    raw = (store.get((base.lower(), relative.lower())) or {}).get("status", "unreviewed")
    return normalize_status(raw)


def revision(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "empty"


def evidence_version():
    return tuple(revision(p) for p in (PATH, CASE_PATH, RELATION_CANDIDATE_PATH))


def _serialized(default_path):
    """Serialize read/merge/write across processes. Archive the previous CSV locally."""
    def decorate(fn):
        @wraps(fn)
        def save_locked(entries, path=default_path, *, expected=None):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path.parent / "review_history.sqlite", timeout=10)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS versions(file TEXT, saved TEXT, contents BLOB)")
                if expected is not None and revision(path) != expected:
                    raise ValueError("Reviews changed while editing. Reload the latest decisions and reconcile your changes.")
                if path.exists():
                    db.execute("INSERT INTO versions VALUES (?,datetime('now'),?)", (path.name, path.read_bytes()))
                result = fn(entries, path)
                db.commit()
                return result
        return save_locked
    return decorate


@_serialized(PATH)
def save(entries: Iterable[dict], path: Path = PATH) -> int:
    """Merge reviewed entries into the file. 'unreviewed' removes an entry. Returns rows written."""
    store = load(path)
    for e in entries:
        key = (e["base"].lower(), e["relative"].lower())
        st = normalize_status(e.get("status", "unreviewed"))
        if st == "unreviewed":
            store.pop(key, None)
        else:
            row = {k: e.get(k, "") for k in FIELDS}
            row["status"] = st
            store[key] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_reviews(path, FIELDS, store.values())
    return len(store)


def apply(base: str, relatives, store) -> Tuple[list, list]:
    """Remove rejected relatives. Returns (kept, rejected)."""
    kept = [r for r in relatives if status_of(base, r, store) != "rejected"]
    return kept, [r for r in relatives if r not in kept]


def _write_reviews(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False)
    try:
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def load_cases(path: Path = CASE_PATH) -> Dict[str, dict]:
    """Load case-level linguist annotations keyed by lowercase target_word."""
    out: Dict[str, dict] = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                w = (r.get("target_word") or "").strip().lower()
                if not w:
                    continue
                row = {k: (r.get(k) or "").strip() for k in CASE_FIELDS}
                row["target_word"] = w
                row["status"] = normalize_status(row.get("status"))
                out[w] = row
    except FileNotFoundError:
        pass
    return out


def case_status(target_word: str, case_store: Dict[str, dict]) -> str:
    row = (case_store or {}).get(target_word.strip().lower())
    if not row:
        return "unreviewed"
    return normalize_status(row.get("status"))


def is_case_verified(target_word: str, case_store: Dict[str, dict]) -> bool:
    """Require explicit acceptance and six affirmative answers."""
    row = (case_store or {}).get(target_word.strip().lower())
    if not row or normalize_status(row.get("status")) != "accepted":
        return False
    for chk in CASE_CHECK_FIELDS:
        if (row.get(chk) or "").strip().lower() != "yes":
            return False
    return True


@_serialized(CASE_PATH)
def save_cases(entries: Iterable[dict], path: Path = CASE_PATH) -> int:
    """Merge case-level linguist reviews into CSV. Returns total rows persisted."""
    store = load_cases(path)
    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for e in entries:
        w = (e.get("target_word") or "").strip().lower()
        if not w:
            continue
        st = normalize_status(e.get("status", "unreviewed"))
        row = {k: str(e.get(k, "") or "").strip() for k in CASE_FIELDS}
        row["target_word"] = w
        row["status"] = st
        if not row.get("updated_at"):
            row["updated_at"] = now
        if st == "unreviewed" and not any(row.get(c) for c in CASE_CHECK_FIELDS) and not row.get("notes"):
            store.pop(w, None)
        else:
            store[w] = row
    _write_reviews(path, CASE_FIELDS, store.values())
    return len(store)


def load_relationship_candidates(path: Path = RELATION_CANDIDATE_PATH) -> Dict[Tuple[str, str], dict]:
    """Load candidate-relationship linguist reviews keyed by (derived_word, remote_relative)."""
    out: Dict[Tuple[str, str], dict] = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                dw = (r.get("derived_word") or "").strip().lower()
                rr = (r.get("remote_relative") or "").strip().lower()
                if not dw or not rr:
                    continue
                row = {k: (r.get(k) or "").strip() for k in RELATION_CANDIDATE_FIELDS}
                row["derived_word"] = dw
                row["remote_relative"] = rr
                row["reviewer_decision"] = normalize_status(row.get("reviewer_decision"))
                out[(dw, rr)] = row
    except FileNotFoundError:
        pass
    return out


@_serialized(RELATION_CANDIDATE_PATH)
def save_relationship_candidates(entries: Iterable[dict], path: Path = RELATION_CANDIDATE_PATH) -> int:
    """Merge candidate-relationship annotations into CSV. Returns persisted count."""
    store = load_relationship_candidates(path)
    for e in entries:
        dw = (e.get("derived_word") or "").strip().lower()
        rr = (e.get("remote_relative") or "").strip().lower()
        if not dw or not rr:
            continue
        dec = normalize_status(e.get("reviewer_decision", "unreviewed"))
        row = {k: str(e.get(k, "") or "").strip() for k in RELATION_CANDIDATE_FIELDS}
        row["derived_word"] = dw
        row["remote_relative"] = rr
        row["reviewer_decision"] = dec
        if dec == "unreviewed" and not row.get("reviewer_notes"):
            store.pop((dw, rr), None)
        else:
            store[(dw, rr)] = row
    _write_reviews(path, RELATION_CANDIDATE_FIELDS, store.values())
    return len(store)


def _review_rows(csv_data, keys, decision):
    """Validate the entire file before changing any reviews. Skip untouched template rows."""
    text = csv_data.decode("utf-8-sig") if isinstance(csv_data, (bytes, bytearray)) else csv_data.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    headers = reader.fieldnames or []
    if len(set(headers)) != len(headers) or not set((*keys, decision)).issubset(headers):
        raise ValueError("Expected unique CSV columns including " + ", ".join((*keys, decision)))
    seen, rows = set(), []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Wrong column count at line {reader.line_num}")
        key = tuple(row[k].strip().lower() for k in keys)
        status = row[decision].strip().lower()
        if status in ("", "unreviewed"):
            continue
        if status not in _LABEL_TO_STATUS or not all(key) or key in seen:
            raise ValueError(f"Invalid decision, missing word or duplicate review at line {reader.line_num}")
        if decision == "status":
            for field in CASE_CHECK_FIELDS:
                row[field] = row.get(field, "").strip().lower()
                allowed = {"", "yes", "no", "uncertain"}
                if field == "remote_relatives_relevant":
                    allowed.add("partial")
                if row[field] not in allowed:
                    raise ValueError(f"Invalid {field} at line {reader.line_num}")
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("No completed decisions found. Unreviewed rows are skipped.")
    return rows


def import_case_csv(csv_data: Union[str, bytes], path: Path = CASE_PATH, *, expected=None) -> int:
    return save_cases(_review_rows(csv_data, ("target_word",), "status"), path, expected=expected)


def import_relationship_csv(csv_data: Union[str, bytes], path: Path = RELATION_CANDIDATE_PATH, *, expected=None) -> int:
    rows = _review_rows(csv_data, ("derived_word", "remote_relative"), "reviewer_decision")
    return save_relationship_candidates(rows, path, expected=expected)


def export_relationship_template(
    disagreement_records: Sequence[dict],
    path: Path,
    candidate_store: Optional[Dict[Tuple[str, str], dict]] = None,
) -> int:
    """Export one row per (derived_word, remote_relative) candidate without fabricating decisions."""
    existing = candidate_store or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    for rec in disagreement_records:
        dw = str(rec.get("target_word", "")).strip().lower()
        ib = str(rec.get("immediate_base", "")).strip().lower()
        be = str(rec.get("base_evidence", "")).strip()
        lv = rec.get("local_base_value", "")
        rems = rec.get("remote_relatives") or []
        rtypes = rec.get("remote_relationship_types") or []
        rsrcs = rec.get("remote_evidence_sources") or []
        rvals = rec.get("remote_family_values") or []
        for rr, rt, rs, rv in zip(rems, rtypes, rsrcs, rvals):
            rr_l = str(rr).strip().lower()
            prev = existing.get((dw, rr_l), {})
            rows.append({
                "derived_word": dw,
                "immediate_base": ib,
                "remote_relative": rr_l,
                "relationship_type": rt,
                "morphological_justification": prev.get("morphological_justification") or f"base={be}; remote={rs}:{rt}",
                "pronunciation_evidence": prev.get("pronunciation_evidence") or f"{rec.get('pronunciation_source', 'CMUdict')} (local={lv}, remote={rv}, obs={rec.get('observed_value', '')})",
                "stress_position": str(rv),
                "source": rs,
                "reviewer_decision": prev.get("reviewer_decision", "unreviewed"),
                "reviewer_notes": prev.get("reviewer_notes", ""),
            })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RELATION_CANDIDATE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def verified_family_ids(
    records: Sequence[dict],
    case_store: Optional[Dict[str, dict]] = None,
    candidate_store: Optional[Dict[Tuple[str, str], dict]] = None,
) -> Set[str]:
    """A link decision alone cannot verify an entire case or family."""
    return {r["family_id"] for r in records if r.get("family_id")
            and is_case_verified(r["target_word"], case_store or {})}


def link_status(candidates, target, base, relative):
    row = candidates.get((target.lower(), relative.lower()), {})
    if row.get("immediate_base") and row["immediate_base"].lower() != base.lower():
        return "unreviewed"
    return normalize_status(row.get("reviewer_decision"))


def export_annotation_template(
    records: Iterable[dict],
    path: Path,
    case_store: Optional[Dict[str, dict]] = None,
) -> int:
    """Write a spreadsheet-ready case annotation template without fabricating any judgements."""
    existing = case_store or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    template_fields = [
        "target_word",
        "affix",
        "family_id",
        "immediate_base",
        "base_evidence",
        "local_base_value",
        "remote_relatives_summary",
        "observed_value",
        "pronunciation_source",
        "status",
        *CASE_CHECK_FIELDS,
        "remote_verdicts",
        "reviewer",
        "notes",
    ]
    rows: List[dict] = []
    for rec in records:
        tw = str(rec.get("target_word", "")).strip().lower()
        prev = existing.get(tw, {})
        rows.append({
            "target_word": tw,
            "affix": rec.get("affix", ""),
            "family_id": rec.get("family_id", ""),
            "immediate_base": rec.get("immediate_base", ""),
            "base_evidence": rec.get("base_evidence", ""),
            "local_base_value": rec.get("local_base_value", ""),
            "remote_relatives_summary": rec.get("remote_relatives_summary", ""),
            "observed_value": rec.get("observed_value", ""),
            "pronunciation_source": rec.get("pronunciation_source", ""),
            "status": prev.get("status", "unreviewed"),
            **{chk: prev.get(chk, "") for chk in CASE_CHECK_FIELDS},
            "remote_verdicts": prev.get("remote_verdicts", ""),
            "reviewer": prev.get("reviewer", ""),
            "notes": prev.get("notes", ""),
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=template_fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)
