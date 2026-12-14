"""MorphyNet English derivational morphology index (Batsuren et al., CC BY-SA 4.0)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class MorphyNet:
    """Fast in-memory derivational graph: base <-> derivative."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.parents: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        self.children: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        self.pos_tags: Dict[str, set] = defaultdict(set)
        _POS_MAP = {"n": "noun", "v": "verb", "j": "adj", "a": "adj", "r": "adv"}
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 6:
                    continue
                base, deriv, bp, dp, affix, kind = (
                    parts[0].strip().lower(), parts[1].strip().lower(),
                    parts[2].strip().lower(), parts[3].strip().lower(),
                    parts[4].strip().lower(), parts[5].strip().lower()
                )
                if not base or not deriv or base == deriv:
                    continue
                self.parents[deriv].append((base, affix, kind))
                self.children[base].append((deriv, affix, kind))
                if bp in _POS_MAP:
                    self.pos_tags[base].add(_POS_MAP[bp])
                elif bp:
                    self.pos_tags[base].add(bp)
                if dp in _POS_MAP:
                    self.pos_tags[deriv].add(_POS_MAP[dp])
                elif dp:
                    self.pos_tags[deriv].add(dp)

    def pos_of(self, word: str) -> set:
        return set(self.pos_tags.get(word.strip().lower(), set()))

    @classmethod
    def open_if_exists(cls, path: Path) -> Optional["MorphyNet"]:
        try:
            p = Path(path)
            return cls(p) if p.exists() and p.stat().st_size > 0 else None
        except Exception:  # noqa: BLE001
            return None

    def bases_of(self, word: str, affix: Optional[str] = None) -> List[str]:
        w = word.strip().lower()
        items = self.parents.get(w, [])
        if affix:
            a = affix.strip().lower().lstrip("-")
            matched = [b for b, af, _k in items if af == a or a.endswith(af)]
            if matched:
                return list(dict.fromkeys(matched))
        return list(dict.fromkeys(b for b, _af, _k in items))

    def derivatives_of(self, word: str) -> List[str]:
        w = word.strip().lower()
        return list(dict.fromkeys(d for d, _af, _k in self.children.get(w, [])))

    def relatives(self, word: str, limit: int = 60) -> List[str]:
        """Parents, direct derivatives, and sibling derivatives sharing a MorphyNet base."""
        w = word.strip().lower()
        out: List[str] = []
        bases = self.bases_of(w)
        out.extend(bases)
        out.extend(self.derivatives_of(w))
        for b in bases[:6]:
            out.extend(self.derivatives_of(b))
        # Also include second-hop children of direct derivatives (e.g. remedy -> remedial -> remediation)
        for d in self.derivatives_of(w)[:12]:
            out.extend(self.derivatives_of(d))
        seen = {w}
        uniq = []
        for r in out:
            if r not in seen:
                seen.add(r)
                uniq.append(r)
                if len(uniq) >= limit:
                    break
        return uniq
