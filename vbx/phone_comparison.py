"""CMUdict comparisons. Align phone symbols independently of their stress digits."""
from difflib import SequenceMatcher
from html import escape


def aligned_phones(base, other):
    def sounds(seq):
        return [phone.rstrip("012") for phone in seq]

    left, right = ["changed"] * len(base), ["changed"] * len(other)
    for i, j, size in SequenceMatcher(None, sounds(base), sounds(other), autojunk=False).get_matching_blocks():
        for k in range(size):
            kind = "same" if base[i+k] == other[j+k] else "stress"
            left[i+k] = right[j+k] = kind
    return list(zip(base, left)), list(zip(other, right))


def comparison_html(lex, base, target):
    a, b = lex.pron(base), lex.pron(target)
    if not a or not b:
        return ""
    tiles = []
    for word, phones in zip((base, target), aligned_phones(a, b)):
        tokens = " ".join(f'<span class="wk-{kind}">{escape(phone)}</span>' for phone, kind in phones)
        tiles.append(f'<div><strong>{escape(word)}</strong><br>{tokens}</div>')
    return '<div class="wk-phones">' + "".join(tiles) + "</div>"


STYLE = """
.wk-phones {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:12px}
.wk-phones>div {padding:12px;border:1px solid #87999c66;border-radius:8px}
.wk-phones span {font:600 16px/2 monospace;display:inline-block;padding:0 4px;border-radius:4px}
.wk-same {background:#bce9dd;color:#09443d}
.wk-stress {background:#f3dc99;color:#5f3900;text-decoration:underline}
.wk-changed {border:1px dashed currentColor}
"""
LEGEND = ("Green marks identical phones. Underlined gold marks the same vowel with different stress. "
          "Dashed boxes mark unmatched sounds. CMUdict uses 1 for primary stress, 2 for secondary "
          "and 0 for unstressed vowels. Alignment compares the first listed pronunciations "
          "automatically and does not establish morphological relationships.")
