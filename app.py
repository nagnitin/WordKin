"""WordKin: run with   streamlit run app.py"""
import csv
import hashlib
import inspect
import json
import random
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import pandas as pd
import streamlit as st
try:
    import streamlit.components.v1 as st_components
except Exception:  # noqa: BLE001
    st_components = None

from vbx import (audio, celex as celex_mod, compare, compose, config, conservatism_test, counterfactual, discovery,
                 families, freq, meanings, model, morphynet, online, phonology, pivot, pronounce_guide, syllables,
                 tts_sync, ui, verified, wiktionary)
from vbx import phone_comparison
from vbx.lexicon import load_lexicon
from vbx.pronounce import Pron, Pronouncer

APP_NAME = "WordKin"
FEATURE = "stress_from_left"      # property tracked everywhere in the UI (stress position)

st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="auto")
st.markdown(f"<style>{ui.CSS}</style>", unsafe_allow_html=True)

_CHART_USE_WIDTH = "width" in inspect.signature(st.altair_chart).parameters
_TABS_HAS_KEY = "key" in inspect.signature(st.tabs).parameters


def show_chart(ch) -> None:
    if _CHART_USE_WIDTH:
        st.altair_chart(ch, width="stretch")
    else:
        st.altair_chart(ch, use_container_width=True)


def md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _render_html_widget(html: str, height: int = 235) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    elif st_components is not None and hasattr(st_components, "html"):
        st_components.html(html, height=height, scrolling=False)
    else:
        md(html)


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_tts_bundle(
    word: str, bcp47: str, ipa_word: str,
    ipa_syllables: tuple, syllables_tup: tuple, visemes_tup: tuple, stress_tup: tuple,
):
    try:
        return tts_sync.synthesize_card_audio(
            word, bcp47, ipa_word, ipa_syllables, syllables_tup, visemes_tup, stress=stress_tup,
        )
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(show_spinner=False, ttl=300, max_entries=32)
def _dictionary_recording(urls):
    return online.recording(urls)


def _render_pronunciation_card(
    word: str, key: str, *, fallback_syllables=None,
    override_stress_idx=None, constituent_words=None, live_ipa=None,
) -> pronounce_guide.SoundsLikeGuide:
    acc = st.selectbox("Pronunciation variety", pronounce_guide.ACCENT_LABELS, key=key)
    guide = pronounce_guide.build_sounds_like(
        word, acc, lex=lex, wikt=wikt, pron=pron,
        fallback_syllables=fallback_syllables,
        override_stress_idx=override_stress_idx,
        constituent_words=constituent_words, live_ipa=live_ipa,
    )
    if key == "lookup_accent":
        choices = pronounce_guide.variants(word, acc, guide, lex, wikt, live_ipa)
        previous = st.session_state.get("selected_reading")
        if len(choices) > 1:
            labels = [f"/{g.ipa_word}/ · {g.source}" for g in choices]
            index = next((i for i, g in enumerate(choices) if previous and previous.word == word
                          and previous.accent_label == acc and previous.ipa_word == g.ipa_word), 0)
            picked = st.selectbox("Which pronunciation do you mean?", labels, index=index,
                                  key=f"reading_{word}_{guide.bcp47}")
            guide = choices[labels.index(picked)] if picked in labels else choices[index]
        st.session_state["selected_reading"] = guide
    bundle = None
    if st_components is not None:
        bundle = _cached_tts_bundle(
            guide.word,
            guide.bcp47,
            getattr(guide, "ipa_word", ""),
            tuple(getattr(guide, "ipa_syllables", []) or ()),
            tuple(guide.syllables or ()),
            tuple(tuple(v) for v in (guide.visemes or ())),
            tuple(guide.stress or ()),
        )
    if bundle and not bundle.get("exact_accent", True):
        st.caption(f"Requested {guide.bcp47}. Closest installed synthesis voice is {bundle['voice']}. "
                   "The selected sound pattern is approximate.")
    _render_html_widget(ui.pronunciation_card_html(guide, uid=key, tts_bundle=bundle), height=270)
    return guide


def _slot_md(slot, html: str) -> None:
    if slot is not None:
        slot.markdown(html, unsafe_allow_html=True)


def _slot_clear(slot) -> None:
    if slot is not None:
        slot.empty()


# ---------- cached resources ----------
@st.cache_resource
def get_lexicon():
    return load_lexicon()


@st.cache_resource
def get_wikt():
    return wiktionary.WiktIndex.open_if_exists(config.WIKT_DB)


@st.cache_resource
def get_morphy():
    return morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH)


@st.cache_resource
def get_celex():
    return celex_mod.CelexIndex.open_if_exists(config.CELEX_DIR)


@st.cache_data(show_spinner="Scanning the dictionary (first run takes a moment)...")
def cached_scan(affix: str, feature: str, lex_source: str, use_wikt: bool):
    return discovery.scan_affix(
        get_lexicon(), affix, feature,
        wikt=get_wikt() if use_wikt else None,
        morphy=get_morphy() if use_wikt else None,
        celex=get_celex() if use_wikt else None,
    )


@st.cache_data(show_spinner="Finding common word endings...")
def cached_endings(lex_source: str):
    return discovery.discover_endings(get_lexicon())


@st.cache_data(show_spinner="Testing pronunciation patterns across real words...")
def cached_compare(affix, feature, lex_source, drop_amb, use_freq, max_cases, use_wikt):
    rows = cached_scan(affix, feature, lex_source, use_wikt)
    cases = compare.rows_to_cases(rows, drop_ambiguous=drop_amb, zipf_fn=freq.zipf if use_freq else None)
    total = len(cases)
    if total > max_cases:
        cases = random.Random(0).sample(cases, max_cases)
    res = compare.compare_all(cases, feature, use_freq=use_freq) if cases else None
    influence, fitted = None, {}
    if res:
        fitted = compare.params_from_rows(res["rows"])
        v = fitted.get("voting")
        if v is not None:
            influence = pivot.aggregate_influence(cases, feature, v)
    return {"summary": discovery.summarize(rows, drop_amb), "total_cases": total, "used_cases": len(cases),
            "results": res, "influence": influence, "cases": cases, "fitted": fitted}




def safe(fn):
    """Run a tab; show a readable message instead of crashing the whole app."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        md(ui.note("err", "Something went wrong in this tab", str(e)))
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


def clean_ending(raw: str):
    a = (raw or "").strip().lower().lstrip("-")
    return a if a.isalpha() and len(a) <= 12 else None


def _is_live_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def _boot_step(slot, frac: float, prev_frac: float, work=None, min_s: float = 0.42):
    _slot_md(slot, ui.loading_stage_bar(frac, prev_frac=prev_frac))
    t0 = time.monotonic()
    res = work() if work is not None else None
    if _is_live_streamlit():
        wait = min_s - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)
    return res


_boot_wrap = st.empty()
if not st.session_state.get("_booted"):
    _boot_box = _boot_wrap.container() if hasattr(_boot_wrap, "container") else None
    if _boot_box is not None:
        with _boot_box:
            _boot_top = st.empty()
            _boot_bar = st.empty()
            _slot_md(_boot_top, ui.loading_stage_top())
            lex = _boot_step(_boot_bar, 0.15, 0.00, get_lexicon, min_s=0.40)
            wikt = _boot_step(_boot_bar, 0.42, 0.15, get_wikt, min_s=0.40)
            morphy = _boot_step(_boot_bar, 0.72, 0.42, get_morphy, min_s=0.42)
            celex = _boot_step(_boot_bar, 0.92, 0.72, get_celex, min_s=0.36)
            _boot_step(_boot_bar, 1.00, 0.92, None, min_s=0.55)
    else:
        lex, wikt, morphy, celex = get_lexicon(), get_wikt(), get_morphy(), get_celex()
    st.session_state["_booted"] = True
    _slot_clear(_boot_wrap)
else:
    lex = get_lexicon()
    wikt = get_wikt()
    morphy = get_morphy()
    celex = get_celex()
HOME_DEMOS = [
    ("illustrate", "ive"),
    ("predict", "able"),
    ("differentiate", "ion"),
    ("recognize", "able"),
    ("antipersonnel", "able"),
]
ENDINGS = [p.affix for p in config.PATTERNS.values()]

# ---------- sidebar ----------
with st.sidebar:
    md(f'<div class="vbx-brand-side">{ui.logo_html(width=38, cls="", full=False)}<span>Word<b>Kin</b></span></div>')
    status_items = [
        ("warn" if lex.is_sample else "ok",
         "Sample only (22 words)" if lex.is_sample else f"Pronunciations: {len(lex):,} words"),
        ("ok" if wikt else "off",
         "Meanings & origins: ready" if wikt else "Meanings & origins: not set up"),
        ("ok" if morphy else "off",
         "MorphyNet families: ready" if morphy else "MorphyNet families: not set up"),
    ]
    if celex:
        status_items.append(("ok", "CELEX2 data: ready"))
    md(ui.status(status_items))
    if lex.is_sample:
        md(ui.note("warn", "Test data only", "Load the full dictionary to unlock all words."))
    if wikt and not (wikt.has_detail and wikt.has_ipa):
        md(ui.note("info", "Rebuild the Wiktionary index",
                   "Run python scripts/build_wikt_index.py to include IPA and full meanings."))

    offline = st.checkbox("Offline mode", value=False, key="offline_mode",
                          help="Use local data and voices. Disable web lookups and cloud transcription.")
    with st.expander("Advanced settings"):
        drop_amb = st.checkbox("Skip words with ambiguous stress", value=True,
                               help="Skips words that have multiple conflicting stress patterns in experiments.")
        has_evidence = bool(wikt or morphy or celex)
        use_wikt_scan = st.checkbox("Use dictionary evidence for families", value=has_evidence,
                                    disabled=not has_evidence,
                                    help="Uses Wiktionary and MorphyNet links instead of spelling guesses alone.")
        use_freq = False
        if freq.AVAILABLE:
            use_freq = st.checkbox("Weight common words higher", value=False,
                                   help="Gives frequently used words more voting power.")
        use_wordnet = False
        if meanings.AVAILABLE:
            use_wordnet = st.checkbox("Include WordNet definitions", value=True,
                                      help="Adds extra definitions, examples, and synonyms.")
        use_online = not offline and st.checkbox("Allow online lookup of additional family words", value=False,
                                 help="Sends unknown words and candidate relatives to external dictionary services.")
        use_g2p = not offline and st.checkbox("Predict stress for unlisted words", value=True,
                              help="Estimates pronunciation when a word is outside the dictionaries.")
    st.markdown("#### Datasets used & licenses")
    md(ui.dataset_acks([
        ("CMU Pronouncing Dictionary", "English phoneme and syllable stress lookups, corpus model fitting, and cross-validation."),
        ("Wiktionary (via Kaikki.org · CC BY-SA)", "Definitions, IPA, parts of speech, and etymology chains (community-edited; may be incomplete or disputed)."),
        ("MorphyNet (CC BY-SA 4.0 · Batsuren et al.)", "Derivational morphology pairs linking bases to derived word families."),
        ("CELEX2 (LDC, optional)", "Curated stress variants and immediate morphological parses when installed locally."),
        ("NLTK WordNet & wordfreq", "Optional extra definitions/synonyms and Zipf word-frequency weights."),
        ("g2p_en (optional)", "Fallback neural pronunciation and stress predictor for unlisted or invented words."),
    ]))
    st.caption("Tip: switch Light / Dark theme from the top-right menu -> Settings.")

zf = freq.zipf if use_freq else (lambda w: None)
pron = Pronouncer(lex, wikt, use_g2p=use_g2p, celex=celex, use_online=use_online)
for _w, (_n, _s) in st.session_state.get("manual_pron", {}).items():
    pron.set_manual(_w, _n, _s)

ALL_AFFIXES = list(dict.fromkeys(
    ENDINGS + ["ible", "ation", "ition", "ness", "less", "ify", "ate", "ic", "ly", "er", "or", "ist", "ism", "ary", "ory"]
))


def _combined_word(base: str, affix: str) -> str:
    b, a = base.strip().lower(), clean_ending(affix) or ""
    if not b or not a:
        return b
    actual = discovery.find_derivative(b, a, lex)
    if actual:
        return actual
    for cand in discovery.spell_forms(b, a):
        cp = pron.get(cand)
        if cp and cp.reliable and cp.source != "Entered by you":
            return cand
    return discovery.spell_forms(b, a)[0]


def _sync_from_word(word: str, origin_tab: str) -> None:
    w = (word or "").strip().lower()
    if not w or not w.replace("-", "").replace("'", "").replace(" ", "").isalpha():
        return
    dec = discovery.decompose_word(w, lex, ALL_AFFIXES, wikt=wikt, morphy=morphy, celex=celex)
    if dec:
        b, aff = dec
    else:
        b = w
        aff = st.session_state.get("fam_end", "able")
    if origin_tab != "lookup":
        st.session_state["lookup"] = w
    if origin_tab != "family":
        st.session_state["fam_base"] = b
        st.session_state["fam_end"] = aff
    if origin_tab != "compare":
        st.session_state["cmp_end"] = aff
    if origin_tab != "speech":
        st.session_state["spk_target"] = w
    st.session_state["synced_word"] = w


def _on_lookup_change() -> None:
    _sync_from_word(st.session_state.get("lookup", ""), "lookup")


def _on_family_change() -> None:
    mode = st.session_state.get("fam_build_mode", "Prefix + Base + Suffix")
    if mode.startswith("Merge"):
        w1 = (st.session_state.get("fam_w1", "") or "").strip().lower()
        w2 = (st.session_state.get("fam_w2", "") or "").strip().lower()
        if w1 and w2:
            solid = f"{w1}{w2}"
            in_lex = solid in lex
            target = solid if in_lex else f"{w1} {w2}"
            st.session_state["lookup"] = target if in_lex else w2
            st.session_state["spk_target"] = target
            st.session_state["synced_word"] = target
        return
    pre = compose.clean_part(st.session_state.get("fam_pre", "")) or ""
    b = st.session_state.get("fam_base", "").strip().lower()
    a = compose.clean_part(st.session_state.get("fam_end", "")) or ""
    if b:
        surf, _, _, _ = compose.combine_affixed_surface(pre, b, a, lex, pron)
        st.session_state["lookup"] = surf
        st.session_state["spk_target"] = surf
        st.session_state["synced_word"] = surf
    if a:
        st.session_state["cmp_end"] = a


def _on_compare_change() -> None:
    a = clean_ending(st.session_state.get("cmp_end", ""))
    if a:
        st.session_state["fam_end"] = a
        b = st.session_state.get("fam_base", "").strip().lower()
        if b:
            target = _combined_word(b, a)
            st.session_state["lookup"] = target
            st.session_state["spk_target"] = target
            st.session_state["synced_word"] = target


def _on_speech_change() -> None:
    _sync_from_word(st.session_state.get("spk_target", ""), "speech")


# Apply deferred cross-tab sync (e.g. from microphone transcription) BEFORE any widget is instantiated
_pending_sync = st.session_state.pop("_pending_sync_word", None)
if _pending_sync:
    _sync_from_word(_pending_sync, origin_tab="all")


# ---------- shared helpers ----------
def build_bases(base, chosen, fam=None):
    bases = []
    lv = pron.feature(base, FEATURE)
    if lv is not None:
        bases.append(model.Base(base, lv, "local", zf(base), rel_type="local", source="local"))
    for r in chosen:
        v = pron.feature(r, FEATURE)
        if v is not None:
            rel = fam.relationship.get(r, "unspecified") if fam is not None else "unspecified"
            src = fam.provenance.get(r, "unknown") if fam is not None else "unknown"
            bases.append(model.Base(r, v, "remote", zf(r), rel_type=rel, source=src))
    return bases


def _render_counterfactual_explorer(
    target_word: str, bases: list[model.Base], n_new: int, params: model.Params,
    *, heavy_penult: bool = False, syl_parts: Sequence[str] = (), key_prefix: str = "cf",
) -> None:
    remote_words = [b.word for b in bases if b.kind == "remote" and b.value is not None]
    if not remote_words:
        return
    with st.expander("Counterfactual Lexical Family Explorer (what-if relationship ablation)", expanded=False):
        st.caption(
            "Simulate removing specific remote lexical relationships or evidence sources to measure each "
            "relative's causal contribution to the predicted stress pattern."
        )
        c1, c2 = st.columns([2.2, 1.4])
        drop_words = c1.multiselect(
            "Remove specific remote relationships (simulate absence)",
            remote_words,
            default=[],
            key=f"{key_prefix}_drop_{target_word}",
        )
        avail_srcs = sorted({b.source for b in bases if b.kind == "remote" and b.source != "unknown"})
        drop_srcs = c2.multiselect(
            "Or drop entire evidence sources",
            avail_srcs,
            default=[],
            key=f"{key_prefix}_src_{target_word}",
        )
        removed = list(dict.fromkeys(
            list(drop_words) + [b.word for b in bases if b.kind == "remote" and b.source in set(drop_srcs)]
        ))
        cf = counterfactual.counterfactual_family_explorer(
            bases, int(n_new), FEATURE, params, heavy_penult=heavy_penult, excluded_words=removed,
        )
        md(ui.note("info", f"Causal summary — {target_word}", cf["summary"]))
        svg = ui.counterfactual_family_graph_svg(target_word, cf, syl_parts=syl_parts)
        if svg:
            md(svg)
        if cf["impacts"]:
            imp_df = pd.DataFrame([
                {
                    "Relative": r["word"],
                    "Votes syl": r["value"],
                    "Relationship": r["rel_type"],
                    "Source": r["source"],
                    "Weight": round(float(r["weight"]), 2),
                    "Without it -> Syl": r["without_top"],
                    "ΔP on winner": f"{(-r['delta_p_winner']):+.1%}",
                    "Flips winner?": "Yes" if r["flips"] else "No",
                    "Shapley": f"{r['shapley_share']:.0%}",
                    "Status": "Removed" if r["removed"] else "Active",
                }
                for r in cf["impacts"]
            ])
            st.dataframe(imp_df, hide_index=True)


def first_meaning(word):
    if not wikt:
        return None
    try:
        for e in wikt.lookup(word):
            if e["senses"]:
                return e["senses"][0]
    except Exception:  # noqa: BLE001
        return None
    return None


def reason_text(pred, top):
    parts = []
    for c in sorted(pred.breakdown):
        words = list(pred.breakdown[c]["votes"])
        if words:
            parts.append(f"{', '.join(words[:5])}{' and others' if len(words) > 5 else ''} "
                         f"{'vote' if len(words) > 1 else 'votes'} for syllable {c}")
    if not parts:
        return "Predicted from the word's natural rhythm and sound pattern."
    return "; ".join(parts).capitalize() + "."


def pron_notice(p) -> None:
    if p.source == "CMU":
        return
    kind = "warn" if p.source.startswith(("Estimated", "Predicted", "WordKin predicted")) else "info"
    what = {"Wiktionary IPA": "Read from Wiktionary's pronunciation guide.",
            "CELEX": "Read from CELEX phonology.",
            "Dictionary IPA": "Read from dictionary IPA.",
            "Predicted (g2p_en)": "Predicted automatically for a word outside the main dictionaries.",
            "Predicted (rules)": "Estimated from spelling and English stress rules.",
            "Entered by you": "Using the pronunciation you entered."}.get(p.source, "")
    md(ui.note(kind, f"Source: {p.source}", f"{what} {p.detail}".strip()))


def render_meaning_cards(items) -> None:
    for i, it in enumerate(items, 1):
        tags = f"<em>({ui.esc(', '.join(it['tags']))})</em> " if it.get("tags") else ""
        html = f'<div class="vbx-meaning-card"><b>{i}.</b> {tags}{ui.esc(it["gloss"])}'
        if it.get("example"):
            html += f'<div class="m-ex">"{ui.esc(it["example"])}"</div>'
        if it.get("synonyms"):
            html += f'<div class="m-syn">Similar: {ui.esc(", ".join(it["synonyms"]))}</div>'
        if it.get("lemma"):
            ls = "; ".join(it.get("lemma_senses") or []) or "see its own entry"
            html += f'<div class="m-syn">Form of <b>{ui.esc(it["lemma"])}</b> — {ui.esc(ls)}</div>'
        html += "</div>"
        md(html)


# ---------- header ----------
md(ui.hero(APP_NAME, "Type any English word — real or invented — to see its rhythm, origins, and how word families shape pronunciation."))
_TAB_LABELS = [
    "Home", "Word Explorer", "Build a Word", "Compare Models",
    "Lexical Conservatism Prediction Test", "Pattern Finder", "Speak & Check",
]
tabs = (
    st.tabs(_TAB_LABELS, key="main_tabs", on_change="rerun")
    if _TABS_HAS_KEY else st.tabs(_TAB_LABELS)
)


# ---------- tab: home ----------
def tab_home():
    review = (Path(__file__).parent / "assets" / "WordKin.html").read_text(encoding="utf8")
    if hasattr(st, 'iframe'):
        st.iframe(review, height=620)
    elif st_components is not None:
        st_components.html(review, height=620, scrolling=True)
    st.download_button("Download the offline word family comparison", review.encode("utf-8"),
                       "WordKin.html", "text/html", key="review_download")
    browser_path = config.DATA_DIR / "Family-browser.html"
    if browser_path.is_file():
        st.download_button("Download the offline dictionary browser", browser_path.read_bytes(),
                           browser_path.name, "text/html", key="family_browser_download")
    st.divider()
    st.subheader("Dictionary and model experiments")
    acc_info = model.load_model_accuracies()
    sys_acc = acc_info.get("cv_accuracy")
    bmarks = acc_info.get("benchmarks") or {}
    broad_bm = bmarks.get("broad_exploratory") or {}
    broad_acc = broad_bm.get("cv_accuracy")
    md(ui.kpi_row([
        ("22 words (sample)" if lex.is_sample else f"{len(lex):,}", "Pronounced words ready"),
        ("1.5M+" if wikt else "Optional", "Wiktionary entries & origins"),
        ("MorphyNet" if morphy else "Spelling", "Word-family links"),
        (f"{sys_acc:.1%}" if sys_acc is not None else "Any word",
         f"Dictionary-backed CV ({acc_info.get('n', 0):,} cases; broad {broad_acc:.1%})"
         if (sys_acc is not None and broad_acc is not None)
         else (f"Overall system accuracy ({acc_info.get('n', 0):,} CV cases)" if sys_acc is not None else "Works even on coined words")),
    ]))

    md(ui.feature_cards([
        ("01 · Explore", "Word Explorer", "Visualize syllable stress as a rhythm curve, break words into parts, and map their relatives."),
        ("02 · Build", "Build a Word", "Combine prefixes, bases, suffixes, or merge two words together and watch families vote."),
        ("03 · Compare", "Compare Models", "Explore interactive charts showing when English copies the base word vs. its cousins."),
        ("04 · Speak", "Speak & Check", "Type a word and record yourself to compare the stressed syllable."),
    ]))

    st.divider()
    md(ui.guide_strip([
        ("Step 1 · Starting word", "Begin with any base word, like illustrate or predict."),
        ("Step 2 · Family votes", "Related words pull the new word's stress toward their own beat."),
        ("Step 3 · Winning syllable", "See the exact syllable chunk that wins and why."),
    ]))
    md(ui.headline("Interactive Demo: Five Words, Five Different Stress Winners",
                   "Select any of the five examples below to see how different word families pull stress to syllables 1, 2, 3, 4, or 5."))

    avail = [(b, a) for b, a in HOME_DEMOS if pron.has(b)]
    if len(avail) < 2:
        avail = [("remedy", "able"), ("predict", "able")]

    labels = [f"{b} + {a} = {_combined_word(b, a)}" for b, a in avail]
    picked_lbl = st.radio("Try a demo case:", labels, horizontal=True, key="home_demo_pick")
    idx = labels.index(picked_lbl) if picked_lbl in labels else 0
    demo_base, demo_aff = avail[idx]
    demo_combined = _combined_word(demo_base, demo_aff)

    fam_demo = families.build_family(demo_base, lex, wikt, morphy=morphy, celex=celex, known=pron.has, mode="auto")
    rels, _ = discovery.exclude_target(
        demo_base,
        fam_demo.relatives,
        demo_aff,
    )
    bases = build_bases(demo_base, rels[:8], fam=fam_demo)
    actual = discovery.find_derivative(demo_base, demo_aff, lex)
    n = (lex.n_syl(actual) if actual else None) or max(1, (pron.n_syl(demo_base) or 1) + discovery.estimate_added_syllables(demo_aff))
    demo_params, demo_meta = model.load_fitted_params(demo_aff)
    demo_hp = model.has_heavy_penult(demo_combined, demo_aff)
    try:
        pr = model.predict(bases, n, FEATURE, demo_params, heavy_penult=demo_hp)
        syl_parts = syllables.syllabify_word(demo_combined, n)
        top_chunk = syl_parts[pr.top - 1] if 1 <= pr.top <= len(syl_parts) else f"Syl {pr.top}"
        md(ui.word_equation(demo_base, demo_aff, demo_combined, syl_parts, pr.top))
        md(ui.verdict(f"{demo_combined}: Stress lands on Syllable {pr.top} \"{top_chunk.upper()}\" ({pr.probs[pr.top]:.0%} confidence)",
                      reason_text(pr, pr.top)))
        st.caption(f"Corpus-calibrated parameters ({demo_meta.get('scope')}). Family source: {fam_demo.method}.")
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            voters = [{"word": b.word, "kind": b.kind, "value": b.value,
                       "weight": demo_params.w_local if b.kind == "local" else demo_params.w_remote} for b in bases]
            md(ui.voting_graph_svg(f"{demo_base} + {demo_aff}", pr.top, voters,
                                   target_word=demo_combined, stress_syl_text=top_chunk))
            md(ui.legend())
        with c2:
            md(ui.stress_strip(demo_combined, pr.probs, n, pr.top, syllables=syl_parts))
            prob_df = pd.DataFrame([
                {"Syllable": f"{k}: {syl_parts[k - 1].upper() if k == pr.top else syl_parts[k - 1]}" if k <= len(syl_parts) else f"Syl {k}",
                 "Chance (%)": round(pr.probs.get(k, 0.0) * 100, 1)}
                for k in range(1, n + 1)
            ])
            ch = (alt.Chart(prob_df)
                  .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#14A39B")
                  .encode(x=alt.X("Syllable:N", sort=None, title=""),
                          y=alt.Y("Chance (%):Q", scale=alt.Scale(domain=[0, 100])),
                          tooltip=["Syllable", "Chance (%)"])
                  .properties(height=175))
            show_chart(ch)
    except ValueError:
        pass

    with st.expander("Quick guide & plain-language glossary"):
        st.markdown(
            "- **Stress**: the loudest, clearest beat in a word, like *re-**ME**-dy*.\n"
            "- **Starting word**: the base word you begin with (*remedy* -> *remediable*).\n"
            "- **Candidate relatives**: dictionary or spelling-matched words (*remedial*, *remediation*) until verified by a researcher.\n"
            "- **Voting**: each candidate relative nudges the new word toward its own stress beat.\n"
            "- **Evidence**: whether a link comes from Wiktionary/MorphyNet/CELEX, researcher verification, or spelling."
        )


# ---------- tab: lookup ----------
def tab_lookup():
    md(ui.headline("Word Explorer", "Type any word — common, rare, or newly invented — to see its rhythm, parts, and family."))
    live = not offline and st.checkbox("Check live dictionaries in Word Explorer", value=True, key="explorer_live",
                       help="Look up the entered word with Wiktionary, Free Dictionary API and DictionaryAPI.dev. "
                            "Turn this off to use only local entries.")
    st.session_state.setdefault("lookup", "")
    word = st.text_input("Type a word", key="lookup", on_change=_on_lookup_change,
                         placeholder="e.g. remediable, rizz, delulu").strip().lower().replace("’", "'")
    if not word:
        st.caption("Try typing words like remediable, illustrative, admiration, serendipity, or any word you invent.")
        return
    if not word.replace("-", "").replace("'", "").isalpha():
        md(ui.note("warn", "Letters only, please", "Type a single word without spaces or numbers."))
        return

    entries, resolved = [], []
    if wikt:
        try:
            entries = wikt.lookup(word)
            resolved = wiktionary.resolve_meanings(wikt, word)
        except Exception:  # noqa: BLE001
            entries, resolved = [], []

    bg_res = None
    if live:
        with st.spinner("Checking live dictionaries…"):
            bg_res = online.lookup_online(word)
    # Only the typed word goes online by default. Do not query the entire family.
    local = Pronouncer(lex, wikt, use_g2p=use_g2p, celex=celex)
    local.manual = pron.manual
    p = local.get(word)
    if not p or not p.reliable:
        p = Pronouncer.from_online(word, bg_res) or p
    wn = meanings.wordnet_senses(word) if use_wordnet else None
    if live and not bg_res:
        st.caption("No live entry returned. Showing local results and any available estimates.")
    if bg_res:
        st.caption("Online sources · " + " · ".join(bg_res["sources"]))
        if bg_res["audio"]:
            clip = _dictionary_recording(tuple(bg_res["audio"]))
            if clip:
                st.caption("Independent dictionary recording. The speaker may use another variant.")
                st.audio(clip[0], format=clip[1])
            else:
                st.caption("No playable dictionary recording. Use the synthesized reading below.")
        st.markdown(f"[English Wiktionary entry and recording credits](https://en.wiktionary.org/wiki/{word}#English)")

    if not p and not entries and not bg_res and not wn and not word.isalpha():
        md(ui.note("warn", f"Could not find '{word}'", "Check the spelling."))
        sug = lex.suggest(word)
        if sug:
            st.caption("Did you mean: " + ", ".join(sug))
        return

    md(ui.headline(word))
    guide = _render_pronunciation_card(
        word,
        key="lookup_accent", live_ipa=(bg_res or {}).get("ipa"),

        fallback_syllables=syllables.syllabify_word(word, len(p.digits)) if p else None,
    )
    p = Pron(word, guide.stress, guide.source, guide.ipa_word)
    fam = families.build_family(word, lex, wikt, limit=12, mode="auto", known=pron.has, morphy=morphy, celex=celex)
    rel = [r for e in entries for r in (e["derived"] + e["related"]) if isinstance(r, str)]
    if morphy:
        rel += morphy.relatives(word, limit=12)
    rel += fam.relatives
    reviews = verified.load()
    rel = [r for r in dict.fromkeys(r.lower() for r in rel if isinstance(r, str))
           if r != word and verified.status_of(word, r, reviews) != "rejected"]
    doubtful = [r for r in rel if verified.status_of(word, r, reviews) != "accepted"
                and families.needs_review(word, r, fam.provenance.get(r, "spelling"))]
    rel = [r for r in rel if r not in doubtful][:10]

    col_l, col_r = st.columns([1, 1], gap="large")
    with col_l:
        st.markdown("#### Sound & Rhythm")
        if p:
            syl_parts = list(guide.syllables)
            md(ui.stress_pattern(p.digits, f"{len(p.digits)} syllables", syllables=syl_parts))
            md(ui.stress_wave_svg(p.digits, word, syllables=syl_parts))
            pron_notice(p)
            ipas = {}
            for item in [i for e in entries for i in e.get("ipa", [])] + (bg_res or {}).get("ipa", []):
                if item["ipa"] and "-" not in item["ipa"]:
                    ipas.setdefault(item["ipa"], item)
            ipas = list(ipas.values())[:4]
            if ipas:
                st.caption("IPA: " + "   ".join(f"{i['ipa']} {' '.join(i['tags'])}".strip() for i in ipas))
            with st.expander("Raw pronunciation details"):
                st.code(p.detail or " ".join(map(str, p.digits)))
        else:
            md(ui.note("info", "No stress information yet", "Try entering it in Build a Word."))

    with col_r:
        st.markdown("#### Word Family Network")
        if doubtful:
            st.caption("Check these possible links separately · " + ", ".join(doubtful[:10]))
        if rel:
            md(ui.family_hub_svg(word, rel))
            st.caption("Related words: " + ", ".join(rel))
            _jkey = f"jump_{word}"
            def _on_jump(k=_jkey):
                val = str(st.session_state.get(k, ""))
                if val and not val.startswith("—"):
                    _sync_from_word(val, "all")
                    st.session_state.pop(k, None)

            st.selectbox(
                "Jump to a related word",
                ["— stay on " + word + " —"] + rel,
                key=_jkey,
                on_change=_on_jump,
            )
        else:
            st.caption("No local family links found.")
        if bg_res and bg_res["related"]:
            st.text("Wiktionary derived and related terms · " + ", ".join(bg_res["related"]))

    if p and rel:
        w_bases = [model.Base(word, phonology.FEATURES[FEATURE](p.phones), "local", zf(word), rel_type="local", source="local")]
        for r in rel[:8]:
            rv = pron.feature(r, FEATURE)
            if rv is not None:
                w_bases.append(model.Base(
                    r, rv, "remote", zf(r),
                    rel_type=fam.relationship.get(r, "unspecified"),
                    source=fam.provenance.get(r, "unknown"),
                ))
        w_params, _ = model.load_fitted_params()
        _render_counterfactual_explorer(
            word, w_bases, len(p.digits), w_params,
            heavy_penult=model.has_heavy_penult(word),
            syl_parts=syllables.syllabify_word(word, len(p.digits)),
            key_prefix="lookup_cf",
        )

    seen = set()
    etym_shown = False
    for e in entries:
        key = e.get("etymology") or ""
        info = wiktionary.parse_etymology(e)
        if key in seen or not (info["chain"] or info["text"] or info["parts"]):
            continue
        seen.add(key)
        etym_shown = True
        if info["parts"]:
            st.markdown("#### Word Building Blocks")
            parts_with_meaning = [
                {"text": x["text"], "meaning": x["gloss"] or wiktionary.part_meaning(wikt, x["text"]) or "word part"}
                for x in info["parts"]
            ]
            md(ui.morpheme_blocks(parts_with_meaning, e["word"]))
        st.markdown("#### Where It Comes From")
        if info["chain"]:
            md(ui.origin_path([{"word": e["word"], "lang": "English"}] +
                              [{"word": c["word"], "lang": c["lang"]} for c in info["chain"]]))
        if info["text"]:
            st.write(info["text"])
        st.caption("Source: Wiktionary (CC BY-SA). Community-edited etymologies may be incomplete or disputed.")
    if not etym_shown and bg_res and bg_res.get("origin"):
        st.markdown("#### Where It Comes From")
        st.text(bg_res["origin"])

    st.markdown("#### Meanings")
    shown = False
    for r in resolved:
        shown = True
        md(f'<span class="vbx-pos">{ui.esc(r["pos"] or "word")}</span>')
        render_meaning_cards(r["items"])
        if r["total"] > len(r["items"]):
            st.caption(f"+ {r['total'] - len(r['items'])} additional senses available.")
    if wn:
        shown = True
        with st.expander("More definitions (WordNet)", expanded=not resolved):
            for s_ in wn:
                ex = f" *({s_['example']})*" if s_.get("example") else ""
                st.markdown(f"- *{s_['pos']}*: {s_['gloss']}{ex}")
    local_glosses = {item["gloss"].strip().casefold() for r in resolved for item in r["items"]}
    extra_defs = [d for d in (bg_res or {}).get("definitions", [])
                  if d.partition(") ")[2].strip().casefold() not in local_glosses]
    if extra_defs:
        if resolved:
            st.markdown("#### Online senses")
        shown = True
        for d in extra_defs:
            md(f'<div class="vbx-meaning-card">{ui.esc(d)}</div>')
    if bg_res and bg_res["examples"]:
        st.text("Usage · " + bg_res["examples"][0])
    if bg_res and bg_res["synonyms"]:
        st.text("Synonyms · " + ", ".join(bg_res["synonyms"]))
    if not shown:
        md(ui.note("info", "No meaning available", "No recorded meaning was found for this word."))


# ---------- tab: family ----------
def _prompt_manual_pron(word: str, key_suffix: str) -> None:
    md(ui.note("warn", f"Help us pronounce '{word}'",
               "Enter its syllable count and stressed beat below so WordKin can pronounce it accurately."))
    sug = lex.suggest(word)
    if sug:
        st.caption("Did you mean: " + ", ".join(sug))
    m1, m2, m3 = st.columns([1, 1, 1])
    mn = m1.number_input("Syllables", min_value=1, max_value=12, value=2, key=f"man_n_{key_suffix}")
    ms = m2.number_input("Stressed syllable", min_value=1, max_value=12, value=1, key=f"man_s_{key_suffix}")
    if m3.button("Use this", key=f"man_use_{key_suffix}"):
        if ms > mn:
            md(ui.note("warn", "Check the numbers", "The stressed syllable cannot exceed total syllables."))
        else:
            st.session_state.setdefault("manual_pron", {})[word] = (int(mn), int(ms))
            st.rerun()


def _render_family_prediction(
    *, new_label: str, combined_word: str, syl_parts: list[str], pred: model.Prediction,
    bases: list[model.Base], n_new: int, params: model.Params,
    eq_base: str, eq_affix: str = "", eq_prefix: str = "", eq_second_word: str = "",
    actual=None, actual_pron=None, dropped=(), fam=None,
    vstore=None, review_base: str = "", review_ending: str = "", review_key: str = "rev",
    meaning_words=(), rejected=(), composed_meaning=None, constituent_words=None,
) -> None:
    st.session_state["last_pred"] = {
        "label": new_label, "word": combined_word,
        "probs": dict(pred.probs), "n_new": int(n_new),
        "feature": FEATURE, "relatives": [b.word for b in bases if b.kind == "remote"],
        "syl_parts": list(syl_parts),
    }

    top_chunk = syl_parts[pred.top - 1] if 1 <= pred.top <= len(syl_parts) else f"Syl {pred.top}"
    md(ui.word_equation(eq_base, eq_affix, combined_word, syl_parts, pred.top,
                        prefix=eq_prefix, second_word=eq_second_word))
    md(ui.verdict(f"{combined_word}: Most likely stress on Syllable {pred.top} \"{top_chunk.upper()}\" ({pred.probs[pred.top]:.0%} confidence)",
                  reason_text(pred, pred.top)))
    _render_pronunciation_card(
        combined_word,
        key="family_accent",
        fallback_syllables=syl_parts,
        override_stress_idx=pred.top,
        constituent_words=constituent_words,
    )
    v_col, s_col = st.columns([3, 2], gap="large")
    with v_col:
        voters = [{"word": b.word, "kind": b.kind, "value": b.value,
                   "weight": params.w_local if b.kind == "local" else params.w_remote} for b in bases]
        md(ui.voting_graph_svg(new_label, pred.top, voters, target_word=combined_word, stress_syl_text=top_chunk))
        md(ui.legend())
    with s_col:
        md(ui.stress_strip(combined_word, pred.probs, int(n_new), pred.top, syllables=syl_parts))
        prob_df = pd.DataFrame([
            {"Syllable": f"{k}: {syl_parts[k - 1].upper() if k == pred.top else syl_parts[k - 1]}" if k <= len(syl_parts) else f"Syl {k}",
             "Probability": round(pred.probs.get(k, 0.0) * 100, 1)}
            for k in range(1, int(n_new) + 1)
        ])
        chart = (alt.Chart(prob_df)
                 .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#14A39B")
                 .encode(x=alt.X("Syllable:N", sort=None, title=""),
                         y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Chance (%)"),
                         tooltip=["Syllable", "Probability"])
                 .properties(height=180))
        show_chart(chart)

    if actual and actual_pron:
        real = phonology.FEATURES[FEATURE](actual_pron.phones)
        md(ui.note("ok" if real == pred.top else "warn", f"Dictionary check on '{actual}'",
                   f"In real usage '{actual}' stresses syllable {real}. WordKin gave syllable {real} a "
                   f"{pred.probs.get(real, 0):.0%} chance (and kept '{actual}' out of the vote)."))

    if dropped:
        st.caption(f"Note: {', '.join(dropped)} was excluded from voting because it is the target word.")

    if composed_meaning:
        st.markdown("#### Possible Meaning of the New Word")
        md(ui.meaning_prediction_card(composed_meaning))

    with st.expander("Who has the biggest influence? (Voting power analysis)"):
        try:
            pv = pivot.analyze(bases, int(n_new), FEATURE, params)
            if pv.markedness_decides:
                md(ui.note("info", "Rhythm alone settles this", "No single relative changes the outcome."))
            else:
                top_r = pv.rows[0]
                flips = [r["word"] for r in pv.rows if r["flips_if_removed"]]
                msg = f"**{top_r['word']}** carries {top_r['shapley']:.0%} of the decision. "
                msg += (f"Removing {' or '.join(flips[:3])} would flip the winning syllable."
                        if flips else "No single relative is decisive on its own.")
                st.write(msg)
                md(ui.power_bars(pv.rows))
        except ValueError as e:
            md(ui.note("warn", "Cannot analyze influence", str(e)))

    _render_counterfactual_explorer(
        combined_word, bases, int(n_new), params,
        heavy_penult=model.has_heavy_penult(combined_word, eq_affix),
        syl_parts=syl_parts,
        key_prefix="fam_cf",
    )

    with st.expander("What do these words mean?"):
        rows = []
        for w in meaning_words:
            m = first_meaning(w)
            if m is None and use_wordnet:
                wn_s = meanings.wordnet_senses(w, limit=1)
                m = wn_s[0]["gloss"] if wn_s else None
            if m is None and use_online:
                o = online.lookup_online(w)
                m = o["definitions"][0] if o and o.get("definitions") else None
            rows.append({"Word": w, "Meaning": m or "not available"})
        st.table(pd.DataFrame(rows))

    if fam is not None and (fam.relatives or rejected):
        with st.expander("Researcher review (accept or reject relatives)"):
            st.caption("Saved decisions are stored in data/verified_relations.csv and apply across Build, Compare, and Pattern Finder.")
            table = pd.DataFrame([{"Word": r,
                                   "Sources": ", ".join(fam.sources.get(r, [fam.provenance.get(r, "rejected")])),
                                   "Relation": fam.relationship.get(r, "morphological"),
                                   "Status": verified.status_of(review_base, r, vstore),
                                   "Note": (vstore.get((review_base, r)) or {}).get("note", "")}
                                  for r in list(dict.fromkeys(fam.relatives + list(rejected)))])
            edited = st.data_editor(table, hide_index=True, key=review_key,
                                    column_config={"Word": st.column_config.TextColumn(disabled=True),
                                                   "Sources": st.column_config.TextColumn(disabled=True),
                                                   "Relation": st.column_config.TextColumn(disabled=True),
                                                   "Status": st.column_config.SelectboxColumn(options=list(verified.STATUSES))})
            base_revision = f"base_revision_{review_base}"
            st.session_state.setdefault(base_revision, verified.revision(verified.PATH))
            who = st.text_input("Your initials", key="reviewer")
            if st.button("Save review", key="save_review") and edited is not None:
                try:
                    n_saved = verified.save([{"base": review_base, "relative": r["Word"], "ending": review_ending,
                                              "status": r["Status"], "note": r["Note"], "reviewer": who}
                                             for _, r in edited.iterrows()], expected=st.session_state[base_revision])
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
                    return
                st.session_state[base_revision] = verified.revision(verified.PATH)
                md(ui.note("ok", "Review saved", f"{n_saved} reviewed relationships saved."))


def _tab_family_merge():
    st.session_state.setdefault("fam_w1", "over")
    st.session_state.setdefault("fam_w2", "interesting")
    c1, c2 = st.columns(2)
    w1 = c1.text_input("First word", key="fam_w1", on_change=_on_family_change,
                       placeholder="e.g. over, beautiful, sun, note").strip().lower()
    w2 = c2.text_input("Second word", key="fam_w2", on_change=_on_family_change,
                       placeholder="e.g. interesting, looks, flower, book").strip().lower()
    st.caption("Examples: over + interesting · beautiful + looks · sun + flower · note + book · black + bird")
    if not w1 or not w2:
        md(ui.note("info", "Enter two words", "Type both words to merge and predict stress."))
        return
    p1 = pron.get(w1)
    if p1 is None:
        _prompt_manual_pron(w1, f"m1_{w1}")
        return
    p2 = pron.get(w2)
    if p2 is None:
        _prompt_manual_pron(w2, f"m2_{w2}")
        return
    pron_notice(p1)
    pron_notice(p2)

    n1 = len(p1.digits)
    s1 = phonology.FEATURES[FEATURE](p1.phones)
    n2 = len(p2.digits)
    s2 = phonology.FEATURES[FEATURE](p2.phones)

    auto_kind, auto_reason = compose.classify_merge(w1, w2, lex, wikt=wikt)
    rel_choice = st.radio(
        "Merge stress pattern",
        ["Auto (from dictionary & parts of speech)",
         "Lexical compound (left word leads · e.g. sunflower)",
         "Modifier + Head phrase (right head leads · e.g. beautiful looks, over interesting)"],
        horizontal=True,
        key="fam_merge_rel",
    )
    rel_kind = auto_kind if rel_choice.startswith("Auto") else ("compound" if rel_choice.startswith("Lexical") else "phrase")
    if rel_choice.startswith("Auto"):
        st.caption(auto_reason)

    solid = f"{w1}{w2}"
    actual_pron = pron.get(solid) if ((solid in lex) or (wikt and wikt.lookup(solid))) else None
    actual = solid if (actual_pron and actual_pron.reliable) else None
    if rel_kind == "compound" or actual:
        combined_word = actual or solid
    else:
        join_fmt = st.radio("Display style", ["Spaced (phrase)", "Merged (one word)", "Hyphenated"],
                            horizontal=True, key="fam_merge_fmt")
        combined_word = f"{w1} {w2}" if join_fmt.startswith("Spaced") else (f"{w1}-{w2}" if join_fmt.startswith("Hyphenated") else solid)

    vstore = verified.load()
    fam1 = families.build_family(w1, lex, wikt, limit=6, mode="auto", known=pron.has, morphy=morphy, celex=celex, verified_store=vstore)
    fam2 = families.build_family(w2, lex, wikt, limit=6, mode="auto", known=pron.has, morphy=morphy, celex=celex, verified_store=vstore)
    r1_clean = [r for r in fam1.relatives if r not in (w1, w2, solid)]
    r2_clean = [r for r in fam2.relatives if r not in (w1, w2, solid)]

    fitted_p, comp_meta = compose.load_compound_params(rel_kind)
    chosen1, chosen2 = r1_clean[:4], r2_clean[:4]
    n_def = len(actual_pron.digits) if actual_pron else (n1 + n2)
    with st.expander("Customize voters & syllable count", expanded=False):
        cc1, cc2 = st.columns([3, 1])
        chosen1 = cc1.multiselect(f"Relatives of '{w1}' (left)", r1_clean, default=r1_clean[:4], key=f"m_c1_{w1}_{w2}") if r1_clean else []
        chosen2 = cc1.multiselect(f"Relatives of '{w2}' (right)", r2_clean, default=r2_clean[:4], key=f"m_c2_{w1}_{w2}") if r2_clean else []
        n_new = cc2.number_input("Total syllables", min_value=2, max_value=24, value=min(24, max(2, n_def)), key=f"m_ns_{w1}_{w2}_{n_def}")
        s1c, s2c, s3c, s4c = st.columns(4)
        s5c, s6c = st.columns([1, 1])
        params = model.Params(
            w_local=s1c.slider(f"'{w1}' (left) weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_local, 2))), 0.05, key=f"m_wl_{rel_kind}"),
            w_remote=s2c.slider(f"'{w2}' (right) weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_remote, 2))), 0.05, key=f"m_wr_{rel_kind}"),
            w_mark=s3c.slider("Right-edge lapse weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_mark, 2))), 0.05, key=f"m_wm_{rel_kind}"),
            lapse=int(s4c.number_input("Max unstressed gap", min_value=1, max_value=6, value=int(fitted_p.lapse), key=f"m_lap_{rel_kind}")),
            w_nonfinal=s5c.slider("Nonfinality weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_nonfinal, 2))), 0.05, key=f"m_wnf_{rel_kind}"),
            w_left_lapse=s6c.slider("Pre-tonic lapse weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_left_lapse, 2))), 0.05, key=f"m_wll_{rel_kind}"),
        )
        if comp_meta.get("n_cases") and comp_meta.get("cv_accuracy") is not None:
            st.caption(f"Compound calibration: n={comp_meta['n_cases']:,} CMU+Wiktionary noun compounds (left-stress rate {comp_meta['left_stress_rate']:.1%}, CV {comp_meta['cv_accuracy']:.0%}).")

    bases, _ = compose.build_merge_voters(w1, w2, n1, s1, n2, s2, chosen1, chosen2, pron, FEATURE, zf)
    hp_flag = model.has_heavy_penult(combined_word, "")
    try:
        pred = model.predict(bases, int(n_new), FEATURE, params, heavy_penult=hp_flag)
    except ValueError as e:
        md(ui.note("warn", "Cannot predict yet", str(e)))
        return

    if actual_pron and len(actual_pron.digits) == int(n_new):
        syl_parts = syllables.syllabify_word(combined_word, int(n_new))
    elif int(n_new) == n1 + n2:
        syl_parts = syllables.syllabify_word(w1, n1) + syllables.syllabify_word(w2, n2)
    else:
        syl_parts = syllables.syllabify_word(solid, int(n_new))

    comp_meaning = compose.suggest_merge_meaning(
        w1, w2, rel_kind, combined_word, wikt=wikt,
        wordnet_fn=meanings.wordnet_senses if use_wordnet else None,
        online_fn=online.lookup_online if use_online else None,
    )
    _render_family_prediction(
        new_label=f"{w1} + {w2}", combined_word=combined_word, syl_parts=syl_parts, pred=pred,
        bases=bases, n_new=int(n_new), params=params, eq_base=w1, eq_second_word=w2,
        actual=actual, actual_pron=actual_pron, meaning_words=[w1, w2] + chosen1[:3] + chosen2[:3],
        composed_meaning=comp_meaning, constituent_words=[w1, w2],
    )


def tab_family():
    default = next((w for w in ("remedy", "predict", "admire", "illustrate") if pron.has(w)),
                   next(iter(sorted(lex.entries))))
    st.session_state.setdefault("fam_pre", "")
    st.session_state.setdefault("fam_base", default)
    st.session_state.setdefault("fam_end", "able")
    md(ui.headline("Build & Predict a New Word",
                   "Attach prefixes, suffixes, or merge any two words together to see how English word families shape stress."))

    build_mode = st.radio(
        "Word building mode",
        ["Prefix + Base + Suffix", "Merge two words (Compound / Phrase)"],
        horizontal=True,
        key="fam_build_mode",
    )
    if build_mode.startswith("Merge"):
        _tab_family_merge()
        return

    cp, cb, cs = st.columns([1, 1.4, 1])
    prefix = compose.clean_part(cp.text_input("Prefix (optional)", key="fam_pre", on_change=_on_family_change,
                                            placeholder="e.g. un, re, over, pre"))
    base = cb.text_input("Starting word (base)", key="fam_base", on_change=_on_family_change,
                         placeholder="e.g. remedy, predict, interesting").strip().lower()
    affix = compose.clean_part(cs.text_input("Ending / suffix (optional)", key="fam_end", on_change=_on_family_change,
                                             placeholder="e.g. able, ive, ion, ity"))
    st.caption("Examples: remedy + able · un + predict + able · over + interesting · dis + agree + ment · google + able")
    if prefix is None:
        md(ui.note("warn", "Check the prefix", "Use letters only (up to 18), for example: un, re, over."))
        return
    if not base:
        return
    if affix is None:
        md(ui.note("warn", "Check the ending", "Use letters only (up to 18), for example: able, ive, ion."))
        return
    if not prefix and not affix:
        md(ui.note("info", "Add a prefix or suffix", "Type a prefix (e.g. un, over) and/or a suffix (e.g. able, ive), or switch to 'Merge two words' above."))

    bp = pron.get(base)
    if bp is None:
        _prompt_manual_pron(base, base)
        return

    pron_notice(bp)
    vstore = verified.load()
    fam = families.build_family(base, lex, wikt, mode="auto", known=pron.has, morphy=morphy, celex=celex, verified_store=vstore)
    if affix:
        fam.relatives, dropped = discovery.exclude_target(base, fam.relatives, affix)
    else:
        dropped = []
    if prefix:
        fam.relatives = [r for r in fam.relatives if r != f"{prefix}{base}" and not r.startswith(f"{prefix}{base}")]
    rejected = [r for (_b, r), rec in vstore.items() if _b == base and rec.get("status") == "rejected"]

    combined_word, stem_surface, actual, actual_pron = compose.combine_affixed_surface(prefix, base, affix, lex, pron)
    n_pre = compose.part_syllables(prefix, pron=pron, is_prefix=True) if prefix else 0
    if affix:
        stem_act = discovery.find_derivative(base, affix, lex)
        stem_pron = pron.get(stem_act) if stem_act else None
        est = syllables.quick_estimate_added(lex, base, affix)
        n_stem_def = len(stem_pron.digits) if (stem_act and stem_pron) else (len(bp.digits) + est.added)
        how = (f"Stem '{stem_act}' has {n_stem_def} syllables ({stem_pron.source})." if (stem_act and stem_pron) else est.how)
    else:
        n_stem_def = len(bp.digits)
        how = f"Base '{base}' has {n_stem_def} syllables ({bp.source})."

    if actual and actual_pron:
        n_default = len(actual_pron.digits)
        how = f"Real word '{actual}' has {n_default} syllables ({actual_pron.source})."
    else:
        n_default = n_pre + n_stem_def
        if prefix:
            how = f"{n_pre} syllable(s) in '{prefix}-' + {n_stem_def} in '{stem_surface}'. {how}"

    pre_rate, _, pre_note = compose.prefix_empirical_prior(prefix, base, lex, wikt=wikt) if prefix else (0.0, 0, "")
    if pre_note:
        st.caption(pre_note)

    fitted_p, fitted_meta = model.load_fitted_params(affix or None)
    with st.expander("Customize voters & syllable count", expanded=False):
        cc1, cc2 = st.columns([3, 1])
        method = st.radio(
            "Find relatives using",
            ["Dictionary when available (auto)", "All dictionary + spelling", "All dictionary only", "Wiktionary only", "MorphyNet only", "CELEX2 only", "Spelling only"],
            horizontal=True,
        )
        mode = {
            "Dictionary when available (auto)": "auto",
            "All dictionary + spelling": "both",
            "All dictionary only": "all_dictionary",
            "Wiktionary only": "wiktionary",
            "MorphyNet only": "morphynet",
            "CELEX2 only": "celex",
            "Spelling only": "spelling",
        }[method]
        if mode != "auto":
            fam = families.build_family(base, lex, wikt, mode=mode, known=pron.has,
                                        morphy=morphy, celex=celex, verified_store=vstore)
            if affix:
                fam.relatives, _ = discovery.exclude_target(base, fam.relatives, affix)
        chosen = cc1.multiselect("Relatives included in the vote", fam.relatives,
                                 default=fam.relatives[:10], key=f"fam_chosen_{prefix}_{base}_{affix}_{mode}") if fam.relatives else []
        n_new = cc2.number_input("Syllables in new word", min_value=1, max_value=24,
                                 value=min(24, max(1, n_default)), help=how,
                                 key=f"fam_nsyl_{prefix}_{base}_{affix}_{n_default}")
        st.caption(f"{how} Family evidence: {fam.method}.")
        s1, s2, s3, s4 = st.columns(4)
        s5, s6, s7, s8 = st.columns(4)
        pk = f"{prefix}_{affix}"
        params = model.Params(
            w_local=s1.slider("Starting word weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_local, 2))), 0.05, key=f"wl_{pk}"),
            w_remote=s2.slider("Relative weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_remote, 2))), 0.05, key=f"wr_{pk}"),
            w_mark=s3.slider("Right-edge lapse weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_mark, 2))), 0.05, key=f"wm_{pk}"),
            lapse=int(s4.number_input("Max unstressed gap", min_value=1, max_value=6, value=int(fitted_p.lapse), key=f"lap_{pk}")),
            w_nonfinal=s5.slider("Nonfinality weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_nonfinal, 2))), 0.05, key=f"wnf_{pk}"),
            w_left_lapse=s6.slider("Pre-tonic lapse weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_left_lapse, 2))), 0.05, key=f"wll_{pk}"),
            w_need_penult=s7.slider("Penult attraction", 0.0, 10.0, float(min(10.0, round(fitted_p.w_need_penult, 2))), 0.05, key=f"wnp_{pk}"),
            w_heavy_penult=s8.slider("Heavy-penult weight", 0.0, 10.0, float(min(10.0, round(fitted_p.w_heavy_penult, 2))), 0.05, key=f"whp_{pk}"),
            w_avoid_penult=float(fitted_p.w_avoid_penult),
        )
        if fitted_meta.get("n_cases") and fitted_meta.get("cv_accuracy") is not None:
            st.caption(f"Default weights calibrated on corpus ({fitted_meta.get('scope')}; n={fitted_meta['n_cases']:,}, held-out CV {fitted_meta['cv_accuracy']:.0%}).")
        if use_freq:
            params.w_freq = st.slider("Common-word boost", 0.0, 3.0, float(min(3.0, round(fitted_p.w_freq or 0.5, 2))), 0.05, key=f"wf_{pk}")

    bases: list[model.Base] = []
    lv = pron.feature(base, FEATURE)
    if lv is not None:
        bases.append(model.Base(base, lv + n_pre, "local", zf(base), rel_type="local", source="local"))
    for r in chosen:
        v = pron.feature(r, FEATURE)
        if v is not None:
            pos_v = v if (prefix and r.startswith(prefix)) else (v + n_pre)
            bases.append(model.Base(
                r, pos_v, "remote", zf(r),
                rel_type=fam.relationship.get(r, "unspecified"),
                source=fam.provenance.get(r, "unknown"),
            ))
    if prefix and pre_rate >= 0.35:
        bases.append(model.Base(f"{prefix}-", 1, "remote", None, rel_type="morphological", source="prefix_prior"))

    hp_flag = model.has_heavy_penult(combined_word, affix)
    try:
        pred = model.predict(bases, int(n_new), FEATURE, params, heavy_penult=hp_flag)
    except ValueError as e:
        md(ui.note("warn", "Cannot predict yet", str(e)))
        return

    new_label = " + ".join(x for x in (f"{prefix}-" if prefix else "", base, f"-{affix}" if affix else "") if x)
    if prefix and not (actual_pron and len(actual_pron.digits) == int(n_new)):
        syl_parts = compose.split_prefixed_syllables(prefix, stem_surface, int(n_new), pron=pron)
    else:
        syl_parts = syllables.syllabify_word(combined_word, int(n_new))

    comp_meaning = compose.suggest_affixed_meaning(
        prefix, base, affix, combined_word, wikt=wikt,
        wordnet_fn=meanings.wordnet_senses if use_wordnet else None,
        online_fn=online.lookup_online if use_online else None,
    )
    _render_family_prediction(
        new_label=new_label, combined_word=combined_word, syl_parts=syl_parts, pred=pred,
        bases=bases, n_new=int(n_new), params=params, eq_base=base, eq_affix=affix, eq_prefix=prefix,
        actual=actual, actual_pron=actual_pron, dropped=dropped, fam=fam, vstore=vstore,
        review_base=base, review_ending=affix, review_key=f"rev_{prefix}_{base}_{affix}",
        meaning_words=[base] + list(chosen), rejected=rejected, composed_meaning=comp_meaning,
        constituent_words=([prefix, stem_surface] if (prefix and actual is None) else None),
    )


# ---------- tab: compare ----------
def tab_compare():
    st.session_state.setdefault("cmp_end", "able")
    md(ui.headline("Which Pronunciation Theory Fits Best?",
                   "Tests four simple theories on real dictionary words where a word's relatives disagree about stress."))
    md(ui.guide_strip([
        ("Voting Bases", "All family relatives vote, led by the starting word."),
        ("Local base only", "Only the starting word itself votes."),
        ("Markedness / Copy base", "Pure rhythm preference vs. always copying the base."),
    ]))
    c1, c2 = st.columns([1, 1])
    affix = clean_ending(c1.text_input("Ending to test", key="cmp_end", on_change=_on_compare_change,
                                       help="For example able, ive, ion, ity."))
    max_cases = int(c2.number_input("Sample size limit", min_value=20, max_value=2000, value=300))
    eval_mode = st.radio(
        "Evaluation mode",
        [
            "Exploratory (all candidates, rejected excluded)",
            "High-concordance dictionary links (dictionary base + relative)",
            "Verified research (accepted relations only)",
        ],
        horizontal=True,
        key="cmp_mode",
    )
    verified_only = eval_mode.startswith("Verified")
    concordance_only = eval_mode.startswith("High-concordance")
    vstore = verified.load()
    st.caption("Examples: -able, -ive, -ion, -ity, -al, -ment, -ize, -ous")
    if affix is None:
        md(ui.note("warn", "Check the ending", "Use letters only, for example able."))
        return
    cmp_key = (affix, lex.source, drop_amb, use_freq, max_cases, use_wikt_scan, verified_only, concordance_only, verified.evidence_version())
    run_cmp = st.button("Run comparison", type="primary", key="runcmp")
    cmp_store = st.session_state.setdefault("cmp_results", {})
    if run_cmp or cmp_key not in cmp_store:
        if not run_cmp:
            md(ui.note("info", "Ready to run", "Click Run comparison to visualize how each theory performs."))
            return
        pbar = st.empty()
        _slot_md(pbar, ui.progress_bar(0.02, f"Scanning dictionary for -{affix}...", "Preparing lexicon"))
        rows = discovery.scan_affix(
            lex, affix, FEATURE,
            wikt=wikt if use_wikt_scan else None,
            morphy=morphy if use_wikt_scan else None,
            celex=celex if use_wikt_scan else None,
            verified_store=vstore,
            verified_only=verified_only,
            progress=lambda f, msg: _slot_md(
                pbar, ui.progress_bar(0.02 + 0.43 * f, f"Scanning -{affix}", msg)
            ),
        )
        _slot_md(pbar, ui.progress_bar(0.46, "Preparing word families...", f"Found {len(rows)} words ending in -{affix}"))
        cases = compare.rows_to_cases(
            rows, drop_ambiguous=drop_amb,
            zipf_fn=freq.zipf if use_freq else None,
            verified_store=vstore,
            concordance_only=concordance_only,
            exclude_spelling_remotes=concordance_only,
        )
        total = len(cases)
        if total > max_cases:
            cases = random.Random(0).sample(cases, max_cases)
        res = (compare.compare_all(
            cases, FEATURE, use_freq=use_freq,
            include_rel_model=True,
            progress=lambda f, msg: _slot_md(
                pbar, ui.progress_bar(0.48 + 0.44 * f, f"Evaluating models on {len(cases)} cases", msg)
            ),
        ) if cases else None)
        influence, fitted = None, {}
        if res:
            _slot_md(pbar, ui.progress_bar(0.94, "Computing family influence...", "Analyzing Shapley shares"))
            fitted = compare.params_from_rows(res["rows"])
            v = fitted.get("voting")
            if v is not None:
                influence = pivot.aggregate_influence(cases, FEATURE, v)
        _slot_md(pbar, ui.progress_bar(1.0, "Comparison complete", f"Tested {len(cases)} disagreement cases"))
        _slot_clear(pbar)
        cmp_store[cmp_key] = {
            "summary": discovery.summarize(rows, drop_amb), "total_cases": total,
            "used_cases": len(cases), "results": res, "influence": influence,
            "cases": cases, "fitted": fitted, "oof": res.get("oof_by_case", {}) if res else {},
            "verified_only": verified_only, "concordance_only": concordance_only,
        }
    out = cmp_store[cmp_key]
    sm = out["summary"]
    md(ui.kpi_row([
        (f"{sm['pairs']:,}", f"Eligible -{affix} words"),
        (f"{out['used_cases']:,} / {out['total_cases']:,}", "Evaluated / total disagreement cases"),
        (f"{out['results']['n_families']}" if out["results"] else "0", "Connected family groups"),
    ]))
    res = out["results"]
    if not res:
        md(ui.note("info", "No disagreement cases found", "Try another ending like -able, -ive, or -al."))
        return

    rows, paired = res["rows"], res["paired"]
    df = pd.DataFrame(rows)
    ok = df.iloc[:3].dropna(subset=["cv_loglik"])
    mode_tag = "verified" if out.get("verified_only") else ("dictionary-concordance" if out.get("concordance_only") else "exploratory")
    if len(ok):
        best = ok.sort_values("cv_loglik", ascending=False).iloc[0]
        base_row = df.iloc[-1]
        md(ui.verdict(f"Top performer ({mode_tag}): {best['model']}",
                      f"{best['cv_accuracy']:.0%} accuracy on held-out family groups "
                      f"(vs {base_row['cv_accuracy']:.0%} for copying the starting word)."))

    plot_df = df.dropna(subset=["cv_accuracy"]).copy()
    if len(plot_df):
        plot_df["Accuracy (%)"] = (plot_df["cv_accuracy"] * 100).round(1)
        plot_df["Low (%)"] = (plot_df["cv_ci_low"].fillna(plot_df["cv_accuracy"]) * 100).round(1)
        plot_df["High (%)"] = (plot_df["cv_ci_high"].fillna(plot_df["cv_accuracy"]) * 100).round(1)
        bars = (alt.Chart(plot_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#14A39B")
                .encode(y=alt.Y("model:N", sort="-x", title=""),
                        x=alt.X("Accuracy (%):Q", scale=alt.Scale(domain=[0, 100]),
                                title="Accuracy on held-out connected family / root groups (%)"),
                        tooltip=["model", "Accuracy (%)", "Low (%)", "High (%)", "n"]))
        whiskers = (alt.Chart(plot_df)
                    .mark_rule(strokeWidth=2.5, color="#D81610")
                    .encode(y=alt.Y("model:N", sort="-x"),
                            x="Low (%):Q", x2="High (%):Q"))
        show_chart((bars + whiskers).properties(height=220))

    inf = out["influence"]
    if inf and inf["cases"]:
        md(ui.headline("Starting Word vs. Relatives",
                       f"Across {inf['cases']} words, the starting word holds {inf['local_share']:.0%} of the pull "
                       f"and distant relatives hold {inf['remote_share']:.0%}."))
        inf_df = pd.DataFrame([
            {"Source": "Starting word (local base)", "Share (%)": round(inf["local_share"] * 100, 1)},
            {"Source": "Other relatives", "Share (%)": round(inf["remote_share"] * 100, 1)},
        ])
        ch2 = (alt.Chart(inf_df)
               .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
               .encode(y=alt.Y("Source:N", title=""),
                       x=alt.X("Share (%):Q", scale=alt.Scale(domain=[0, 100])),
                       color=alt.Color("Source:N", scale=alt.Scale(range=["#14A39B", "#7C89A6"]), legend=None),
                       tooltip=["Source", "Share (%)"])
               .properties(height=110))
        show_chart(ch2)

    with st.expander("Detailed numbers & head-to-head table"):
        show = df.rename(columns={
            "model": "Theory", "n": "Cases", "fit_procedure": "Procedure",
            "cv_accuracy": "CV accuracy",
            "cv_ci_low": "Low (95%)", "cv_ci_high": "High (95%)",
            "cv_loglik": "Log-likelihood",
            "fit_accuracy": "In-sample fit (matched proc.)",
            "global_fit_accuracy": "Global fit (descriptive)",
            "w_nonfinal": "w_nonfinal", "w_left_lapse": "w_left_lapse",
        })
        cols = [c for c in ["Theory", "Cases", "Procedure", "CV accuracy", "Low (95%)", "High (95%)", "Log-likelihood", "In-sample fit (matched proc.)", "Global fit (descriptive)", "w_nonfinal", "w_left_lapse"] if c in show]
        st.dataframe(show[cols].round(3), hide_index=True)
        st.caption("Held-out CV and matched-procedure in-sample fit both use the same hierarchical/single-affix family; global fit is shown separately for transparency. High-concordance dictionary mode excludes spelling guesses.")
        if paired:
            pdf = pd.DataFrame(paired).rename(columns={"a": "Theory A", "b": "Theory B", "mean": "A - B",
                                                       "low": "Low (95%)", "high": "High (95%)", "clear": "Clear gap?"})
            st.dataframe(pdf.round(3), hide_index=True)

    cases = out["cases"]
    oof_map = out.get("oof") or {}
    if cases and (oof_map or out["fitted"]):
        with st.expander("Inspect a single word's predictions & counterfactual graph (out-of-fold)"):
            pick = st.selectbox("Word", [c.derivative for c in cases])
            case = next(c for c in cases if c.derivative == pick)
            oof_fit = oof_map.get(case.derivative) or out["fitted"]
            rep = counterfactual.case_report(case, FEATURE, oof_fit)
            scope_note = "Out-of-fold models (fitted without this word's family)." if case.derivative in oof_map else "Fitted models."
            md(ui.note("info", f"{pick}: observed stress on syllable {rep['observed']}", f"{rep['text']} {scope_note}"))
            st.dataframe(pd.DataFrame(rep["rows"]).rename(columns={
                "theory": "Theory", "predicts": "Predicts syllable", "chance_of_top": "Top probability",
                "chance_of_observed": "Observed probability", "correct": "Correct?"}).round(3), hide_index=True)
            cf_param = oof_fit.get("voting_rel") or oof_fit.get("voting") or model.Params()
            _render_counterfactual_explorer(
                pick, case.bases, case.n_new, cf_param,
                heavy_penult=case.heavy_penult,
                syl_parts=syllables.syllabify_word(pick, case.n_new),
                key_prefix="cmp_cf",
            )


# ---------- tab: lexical conservatism test ----------
def _render_conservatism_visuals(
    target_word: str,
    eq_label: str,
    bases: list,
    n_syl: int,
    top_syl: int,
    probs: dict,
    syl_chunks: list,
    rem_rows: list,
) -> None:
    """Render side-by-side Lexical Family Voting SVG + stress strip alongside the relatives table."""
    top_chunk = syl_chunks[top_syl - 1] if 1 <= top_syl <= len(syl_chunks) else ""
    voters = [
        {
            "word": b.word,
            "kind": b.kind,
            "value": b.value,
            "weight": 1.0 if b.kind == "local" else 0.7,
        }
        for b in bases
        if b.value is not None
    ]
    c_diag, c_rem = st.columns([1.35, 1.0], gap="large")
    with c_diag:
        st.markdown("**Lexical Family Graph & Syllable Stress Profile**")
        if voters:
            md(ui.voting_graph_svg(
                eq_label, top_syl, voters, target_word=target_word, stress_syl_text=top_chunk,
            ))
            md(ui.legend())
        md(ui.stress_strip(target_word, probs, max(1, int(n_syl)), top_syl, syllables=syl_chunks))
    with c_rem:
        st.markdown("**Discovered Family Relatives & Provenance**")
        if rem_rows:
            st.dataframe(pd.DataFrame(rem_rows), hide_index=True, height=340)
        else:
            md(ui.note(
                "info",
                "No aligned remote relatives",
                "Prediction uses the immediate base and/or phonological markedness.",
            ))


def _load_or_fit_conservatism_suite(lex_obj, wikt_obj, morphy_obj, celex_obj, rel_store, case_store):
    """Return Train-fitted `FittedModelSuite` instantaneously from disk/session, fitting only if missing."""
    suite_path = config.ROOT / "results" / "fitted_conservatism_suite.json"
    cache_key = ("cons_suite", lex_obj.source, suite_path.exists() and suite_path.stat().st_mtime, verified.evidence_version())
    cached = st.session_state.get("cons_suite_cache")
    if cached and cached.get("key") == cache_key:
        return cached["suite"]
    suite = None if (rel_store or verified.load_relationship_candidates()) else conservatism_test.load_suite(suite_path)
    if suite is None:
        corpus = conservatism_test.build_enriched_corpus(
            lex_obj, wikt=wikt_obj, morphy=morphy_obj, celex=celex_obj,
            verified_rel_store=rel_store, verified_case_store=case_store, zipf_fn=freq.zipf,
        )
        train_all = [ec for ec in corpus["all_eligible"] if ec.split == "train"]
        suite = conservatism_test.fit_model_suite(train_all, lex=lex_obj, morphy=morphy_obj, wikt=wikt_obj)
    st.session_state["cons_suite_cache"] = {"key": cache_key, "suite": suite}
    return suite


def tab_conservatism():
    md(ui.headline(
        "Lexical Conservatism Prediction Test",
        "Test ANY English or novel word live, inspect strict family-disjoint evaluations of local-base vs. "
        "remote-family hypotheses on genuine disagreements, and record linguist verifications.",
    ))

    root_dir = config.ROOT
    ds_json_path = config.DATA_DIR / "disagreement_dataset.json"
    ds_csv_path = config.DATA_DIR / "disagreement_dataset.csv"
    eval_json_path = root_dir / "results" / "conservatism_evaluation.json"
    err_json_path = root_dir / "results" / "baseline_error_analysis.json"
    tmpl_csv_path = config.DATA_DIR / "linguist_annotation_template.csv"
    rel_tmpl_csv_path = config.DATA_DIR / "relationship_verification_template.csv"

    if "review_notice" in st.session_state:
        st.success(st.session_state.pop("review_notice"))
    case_store = verified.load_cases()
    rel_store = verified.load()
    cand_store = verified.load_relationship_candidates()

    # Load saved disagreement records early if available so live lookup can tag split membership
    saved_records = []
    if ds_json_path.exists():
        try:
            saved_records = json.loads(ds_json_path.read_text(encoding="utf-8")).get("records") or []
        except Exception:  # noqa: BLE001
            saved_records = []

    # --- Interactive Live Adaptive Any-Word Predictor ---
    st.session_state.setdefault("cons_live_word", "remediable")
    st.markdown("#### Test Any Word Live (Adaptive to Existing, Prefixed, Inflected, Root & Novel Words)")
    w_in_col, w_info_col = st.columns([2.2, 1.8])
    with w_in_col:
        typed_live_w = st.text_input(
            "Type any English or novel word",
            key="cons_live_word",
            placeholder="e.g. remediable, gelatinoid, parodiable, acceptability, unhappy, blargable",
        ).strip()
    with w_info_col:
        st.caption(
            "Zero target-stress leakage: predicts strictly from immediate base, remote family relatives "
            "(CMU/Wiktionary/MorphyNet/orthography), and metrical markedness using Train-fitted weights."
        )

    ex_words = ["remediable", "gelatinoid", "parodiable", "acceptability", "unthinkability", "photographic", "unhappy", "blargable"]
    ex_cols = st.columns(len(ex_words))
    for i, ew in enumerate(ex_words):
        if ex_cols[i].button(ew, key=f"cons_ex_{ew}"):
            st.session_state["cons_live_word"] = ew
            st.rerun()

    if typed_live_w:
        live_suite = _load_or_fit_conservatism_suite(lex, wikt, morphy, celex, rel_store, case_store)
        live_res = conservatism_test.predict_arbitrary_word(
            typed_live_w, live_suite, lex=lex, wikt=wikt, morphy=morphy, celex=celex,
            zipf_fn=freq.zipf, verified_rel_store=rel_store, verified_case_store=case_store,
            corpus_records=saved_records,
        )
        if not live_res.get("ok"):
            md(ui.note("warn", "Invalid word input", live_res.get("error", "")))
        else:
            dm = live_res.get("dataset_match")
            split_tag = f"In disagreement dataset ({dm['split']} split)" if dm else "Live adaptive analysis"
            base_lbl = (
                f"{live_res['immediate_base']} (syl {live_res['local_base_value']}, {live_res['base_evidence']})"
                if live_res["immediate_base"] else f"None ({live_res['base_evidence']})"
            )
            obs_lbl = (
                f"Syl {live_res['observed_value']} ({live_res['observed_source']})"
                if live_res["observed_value"] is not None else "Unavailable"
            )
            md(ui.kpi_row([
                (live_res["target_word"], f"{live_res['n_syllables']} syllables · {split_tag}"),
                (base_lbl, f"Affix model: {live_res['model_affix']}"),
                (str(len(live_res["remote_relatives"])), f"Remote relatives (consensus syl {live_res['remote_consensus_value'] or '-'})"),
                (obs_lbl, "Post-prediction reference (hidden during inference)"),
            ]))

            dis_flag = "Genuine Disagreement (Local ≠ Remote)" if live_res["genuine_disagreement"] else "Local & Remote Agree / Non-Competing"
            md(ui.verdict(
                f"{live_res['target_word']}: {live_res['explanation_class']}",
                f"{dis_flag} | Surface affix: -{live_res['surface_affix'] or 'none'} | "
                f"Penult weight: {'heavy' if live_res['heavy_penult'] else 'light'} | Reference reliable: {live_res['observed_reliable']}",
            ))

            syl_chunks = live_res["syllable_chunks"] or [live_res["target_word"]]
            def _fmt_stress(k: int) -> str:
                return "-".join(s.upper() if idx + 1 == k else s.lower() for idx, s in enumerate(syl_chunks))

            live_rows = []
            for mk, mname in conservatism_test.MODEL_DISPLAY_NAMES.items():
                if mk not in live_res["predictions"]:
                    continue
                pv = live_res["predictions"][mk]
                live_rows.append({
                    "Model": mname,
                    "Pred Syllable": pv,
                    "Stress Pattern": _fmt_stress(pv),
                    "Confidence": live_res["confidences"].get(mk),
                    "Matches Ref?": (
                        "-" if live_res["observed_value"] is None
                        else ("Yes" if pv == live_res["observed_value"] else "No")
                    ),
                })
            st.dataframe(pd.DataFrame(live_rows), hide_index=True)

            rem_rows = [
                {"Relative": r["word"], "Aligned Syl": r["value"], "Relationship": r["rel_type"], "Source": r["source"]}
                for r in (live_res.get("remote_relatives") or [])
            ]
            top_live = live_res["predictions"].get("combined_voting_rel", 1)
            live_probs = (live_res.get("probs") or {}).get("combined_voting_rel") or {top_live: 1.0}
            eq_lbl = f"{live_res['immediate_base'] or live_res['target_word']} + -{live_res['surface_affix'] or 'none'}"
            _render_conservatism_visuals(
                live_res["target_word"],
                eq_lbl,
                live_res["bases_for_diagram"],
                int(live_res["n_syllables"]),
                top_live,
                live_probs,
                syl_chunks,
                rem_rows,
            )

    st.divider()

    live_key = ("conservatism_live", lex.source, verified.evidence_version())
    run_live = st.button("Re-run live split & evaluation with current annotations", type="secondary", key="run_cons_live")
    if run_live and lex.is_sample:
        st.warning("Install CMUdict to evaluate the models on the full dictionary.")
        run_live = False
    if run_live:
        pbar = st.empty()
        _slot_md(pbar, ui.progress_bar(0.15, "Building global lexical-family graph...", "Scanning 8 English affixes"))
        corpus = conservatism_test.build_enriched_corpus(
            lex, wikt=wikt, morphy=morphy, celex=celex,
            verified_rel_store=rel_store, verified_case_store=case_store, zipf_fn=freq.zipf,
        )
        if not corpus["split_audit"]["is_clean"]:
            st.error("Shared words or families across splits. Evaluation stopped.")
            return
        _slot_md(pbar, ui.progress_bar(0.50, "Fitting models strictly on Train...", "No shared words or families"))
        train_all = [ec for ec in corpus["all_eligible"] if ec.split == "train"]
        suite_all = conservatism_test.fit_model_suite(train_all, lex=lex, morphy=morphy, wikt=wikt)
        test_broad = [ec for ec in corpus["broad_disagreement"] if ec.split == "test"]
        test_conc = [ec for ec in corpus["concordance_disagreement"] if ec.split == "test"]
        ev_broad_all = conservatism_test.evaluate_suite_on_cases(
            corpus["broad_disagreement"], suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=120,
        )
        ev_broad_test = conservatism_test.evaluate_suite_on_cases(
            test_broad, suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=120,
        )
        ev_conc_test = conservatism_test.evaluate_suite_on_cases(
            test_conc, suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=120,
        )
        ev_elig_test = conservatism_test.evaluate_suite_on_cases(
            [ec for ec in corpus["all_eligible"] if ec.split == "test"],
            suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=120,
        )
        _slot_clear(pbar)
        st.session_state["cons_live_payload"] = {
            "key": live_key,
            "n_all_eligible": len(corpus["all_eligible"]),
            "n_broad_disagreement": len(corpus["broad_disagreement"]),
            "n_concordance_disagreement": len(corpus["concordance_disagreement"]),
            "split_audit": corpus["split_audit"],
            "records": ev_broad_all["records"],
            "cohorts": {
                "Untouched Test: All Eligible Words": ev_elig_test,
                "Untouched Test: Broad Disagreement": ev_broad_test,
                "Untouched Test: Concordance Disagreement": ev_conc_test,
            },
        }

    live_payload = st.session_state.get("cons_live_payload")
    ds_data = None
    eval_data = None
    if live_payload and live_payload.get("key") == live_key:
        ds_data = live_payload
        eval_data = {"live_cohorts": live_payload["cohorts"], "split_audit": live_payload["split_audit"]}
    else:
        if ds_json_path.exists():
            try:
                ds_data = json.loads(ds_json_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                ds_data = None
        if eval_json_path.exists():
            try:
                eval_data = json.loads(eval_json_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                eval_data = None

    if not ds_data and not eval_data:
        md(ui.note(
            "info",
            "Disagreement dataset not yet generated on disk",
            "Click 'Re-run live split & evaluation' above or run scripts/build_disagreement_dataset.py and scripts/run_conservatism_evaluation.py.",
        ))
        return

    n_elig = int((ds_data or {}).get("n_all_eligible") or (eval_data or {}).get("dataset_sizes", {}).get("all_eligible", 0))
    n_broad = int((ds_data or {}).get("n_broad_disagreement") or (eval_data or {}).get("dataset_sizes", {}).get("broad_disagreement", 0))
    n_conc = int((ds_data or {}).get("n_concordance_disagreement") or (eval_data or {}).get("dataset_sizes", {}).get("concordance_disagreement", 0))
    records = [
        dict(r, linguist_status=verified.case_status(r["target_word"], case_store),
             linguist_verified=verified.is_case_verified(r["target_word"], case_store))
        for r in (ds_data or {}).get("records", [])
    ]
    ver_accepted = sum(verified.is_case_verified(w, case_store)
                       for w in {r["target_word"] for r in records})
    ver_fam_cnt = len(verified.verified_family_ids(records, case_store, cand_store))
    split_audit = (ds_data or eval_data or {}).get("split_audit", {})
    n_fams = sum((split_audit.get("family_counts") or {}).values()) if split_audit else 0
    clean_lbl = "Zero leakage verified" if split_audit.get("is_clean") else "Check split audit"

    md(ui.kpi_row([
        (f"{n_elig:,}", "All eligible derived words"),
        (f"{n_broad:,} / {n_conc:,}", "Disagreement (broad / dict concordance)"),
        (f"{n_fams:,}", f"Global families ({clean_lbl})"),
        (f"{ver_accepted:,} cases / {ver_fam_cnt:,} families", "Linguist-verified (Accepted)"),
    ]))
    extra_path = root_dir / "results" / "stress_ranker.json"
    extra = {}
    if extra_path.is_file() and not (live_payload and live_payload.get("key") == live_key):
        extra = json.loads(extra_path.read_bytes())
        if ({x["target_word"] for x in records if x.get("split") == "test"} != set(extra["predictions"])
                or any(extra["predictions"][x["target_word"]] > x["n_syllables"]
                       for x in records if x.get("split") == "test")):
            extra = {}
        if extra:
            st.caption(f"Separate stress predictor · {extra['correct']}/{extra['test']} "
                       f"({extra['correct']/extra['test']:.2%}) on the saved disagreement test. "
                       "Uses known syllable counts. Original theory comparisons are unchanged.")
    if cand_store or case_store or rel_store:
        st.caption("Saved predictions reflect the original snapshot. Use Re-run live split & evaluation "
                   "to compute results for the latest reviews.")
    if ver_accepted == 0 and ver_fam_cnt == 0:
        md(ui.note(
            "warn",
            "Verified dataset size: 0 human-accepted cases / 0 verified families so far",
            "All current predictions are evaluated on unverified automated dictionary/corpus links kept strictly "
            "separate from verified reporting. Use the Linguist Verification workflow below to annotate or import CSV reviews.",
        ))

    if records:
        with st.expander("Evidence-Quality Breakdown (Base Evidence, Remote Sources & Verification Status)"):
            ev_col1, ev_col2, ev_col3 = st.columns(3)
            with ev_col1:
                be_counts = pd.Series([r.get("base_evidence", "unknown") for r in records]).value_counts()
                st.markdown("**Immediate Base Evidence**")
                st.dataframe(pd.DataFrame({"Evidence": be_counts.index, "Cases": be_counts.values}), hide_index=True)
            with ev_col2:
                src_flat = [s for r in records for s in (r.get("remote_evidence_sources") or [])]
                if src_flat:
                    rs_counts = pd.Series(src_flat).value_counts()
                    st.markdown("**Remote Relative Links by Source**")
                    st.dataframe(pd.DataFrame({"Source": rs_counts.index, "Links": rs_counts.values}), hide_index=True)
            with ev_col3:
                st_counts = pd.Series([verified.status_label(verified.case_status(r["target_word"], case_store)) for r in records]).value_counts()
                st.markdown("**Linguist Verification Status**")
                st.dataframe(pd.DataFrame({"Status": st_counts.index, "Cases": st_counts.values}), hide_index=True)

    # --- Evaluation tables on identical untouched test cases ---
    cohort_map = {}
    if eval_data and "live_cohorts" in eval_data:
        cohort_map = eval_data["live_cohorts"]
    elif eval_data and "evaluations" in eval_data:
        ev_top = eval_data["evaluations"]
        t_all = ev_top.get("trained_on_all_eligible") or {}
        t_dis = ev_top.get("trained_on_disagreement_only") or {}
        if t_all.get("strict_morphological_disagreement_test"):
            cohort_map["Train(All Eligible) -> Untouched Test (Strict Morphological Disagreement)"] = t_all["strict_morphological_disagreement_test"]
        if t_all.get("broad_disagreement_test"):
            cohort_map["Train(All Eligible) -> Untouched Test (Broad Disagreement)"] = t_all["broad_disagreement_test"]
        if t_all.get("concordance_disagreement_test"):
            cohort_map["Train(All Eligible) -> Untouched Test (Concordance Disagreement)"] = t_all["concordance_disagreement_test"]
        if t_all.get("agreeing_secondary_test"):
            cohort_map["Secondary: Train(All Eligible) -> Untouched Test (Agreeing Relatives Only)"] = t_all["agreeing_secondary_test"]
        if t_all.get("all_eligible_test"):
            cohort_map["Train(All Eligible) -> Untouched Test (All Eligible)"] = t_all["all_eligible_test"]
        if t_dis.get("strict_morphological_disagreement_test"):
            cohort_map["Train(Disagreement Only) -> Untouched Test (Strict Morphological Disagreement)"] = t_dis["strict_morphological_disagreement_test"]
        if t_dis.get("broad_disagreement_test"):
            cohort_map["Train(Disagreement Only) -> Untouched Test (Broad Disagreement)"] = t_dis["broad_disagreement_test"]
        if t_dis.get("concordance_disagreement_test"):
            cohort_map["Train(Disagreement Only) -> Untouched Test (Concordance Disagreement)"] = t_dis["concordance_disagreement_test"]

    if cohort_map:
        cohort_choice = st.selectbox("Evaluation regime & untouched test cohort", list(cohort_map.keys()), key="cons_cohort")
        cdata = cohort_map[cohort_choice]
        models_dict = cdata.get("models") or {}
        rows_tbl = []
        for mkey, ms in models_dict.items():
            ci = ms.get("accuracy_ci95")
            ci_str = f"[{ci[0]:.1%}, {ci[1]:.1%}]" if isinstance(ci, list) and len(ci) == 2 else ""
            rows_tbl.append({
                "Model": ms.get("label", mkey),
                "Accuracy": round(float(ms.get("accuracy", 0.0)), 4),
                "95% CI": ci_str,
                "Balanced Acc": round(float(ms.get("balanced_accuracy", 0.0)), 4),
                "Macro F1": round(float(ms.get("f1_macro", 0.0)), 4),
                "Log Loss": round(float(ms.get("log_loss", 0.0)), 4),
                "Brier Score": round(float(ms.get("brier_score", 0.0)), 4),
                "ECE": round(float(ms.get("ece", 0.0)), 4),
            })
        mdf = pd.DataFrame(rows_tbl)
        st.markdown(f"**Identical-case comparison (`n = {cdata.get('n', 0)}`, `families = {cdata.get('n_families', 0)}`)**")
        st.dataframe(mdf, hide_index=True)

        if len(mdf):
            ch = (alt.Chart(mdf)
                  .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#14A39B")
                  .encode(y=alt.Y("Model:N", sort="-x", title=""),
                          x=alt.X("Accuracy:Q", scale=alt.Scale(domain=[0, 1]), title="Held-out accuracy"),
                          tooltip=["Model", "Accuracy", "Balanced Acc", "Macro F1", "Log Loss", "Brier Score", "ECE"])
                  .properties(height=max(240, 28 * len(mdf))))
            show_chart(ch)

        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            st.markdown("**Explanation Outcomes (Model-based: Local+Mark vs Remote+Mark)**")
            st.dataframe(pd.DataFrame([
                {"Outcome": k, "Cases": v} for k, v in (cdata.get("explanations_model_based") or {}).items()
            ]), hide_index=True)
        with c_exp2:
            st.markdown("**Raw Unadjusted Evidence (Local value vs Direct Remote Consensus)**")
            st.dataframe(pd.DataFrame([
                {"Outcome": k, "Cases": v} for k, v in (cdata.get("explanations_raw_base_vs_remote") or {}).items()
            ]), hide_index=True)

        gate = cdata.get("m_improvement_gate") or {}
        paired_fc = cdata.get("paired_formal_vs_computational") or {}
        if gate or paired_fc:
            with st.expander("Formal Steriade (1999, 2025) Analysis & CORR_BL M-Improvement Gate", expanded=False):
                st.caption(
                    "WordKin is a computational framework inspired by Steriade (1999, 2025). The formal models "
                    "`formal_corr_bl_2025` (explicit CORR_BL + M-improvement gate) and `formal_lex_1999` "
                    "(Lex[±stress], LexCat via MorphyNet/Wiktionary POS, and consonant-skeleton stem allomorphy) "
                    "approximate key formal constraints on identical English stress data, rather than claiming verbatim "
                    "cross-linguistic reproduction (e.g., French liaison/hiatus is outside scope)."
                )
                for gkey, glabel in (("all_conflicted", "All Conflicted Binary Cases"), ("third_group_conflicted", "Third-Group Subset (-able, -ive, -ize)")):
                    sub = gate.get(gkey) or {}
                    if sub.get("n_binary_cases", 0) > 0:
                        st.markdown(f"##### {glabel} (`n = {sub.get('n_binary_cases', 0)}`)")
                        n_opt = sub.get("optimizing_br_adopted_br", 0) + sub.get("optimizing_br_kept_bl", 0)
                        n_no = sub.get("no_optimizing_br_adopted_br", 0) + sub.get("no_optimizing_br_kept_bl", 0)
                        gcols = st.columns(3)
                        gcols[0].metric(
                            "BR Rate When M Improves",
                            f"{(sub.get('adoption_rate_when_br_improves_m') or 0.0):.1%}",
                            f"k={sub.get('optimizing_br_adopted_br', 0)}/{n_opt}",
                        )
                        gcols[1].metric(
                            "BR Rate When M Not Improved",
                            f"{(sub.get('adoption_rate_when_br_does_not_improve_m') or 0.0):.1%}",
                            f"k={sub.get('no_optimizing_br_adopted_br', 0)}/{n_no}",
                        )
                        fp = float(sub.get("fisher_exact_p") if sub.get("fisher_exact_p") is not None else 1.0)
                        gcols[2].metric("Fisher Exact p-value", "< 1e-6" if fp < 1e-6 else f"{fp:.4g}")
                if paired_fc:
                    st.markdown("##### Paired Formal vs. Computational Comparisons (Family-Clustered Bootstrap 95% CI)")
                    prows = []
                    for pname, pval in paired_fc.items():
                        prows.append({
                            "Comparison": pname.replace("_", " "),
                            "Delta Acc": round(float(pval.get("mean") or 0.0), 4),
                            "95% CI": f"[{float(pval.get('low') or 0.0):+.4f}, {float(pval.get('high') or 0.0):+.4f}]",
                            "Clear Diff": bool(pval.get("clear", False)),
                        })
                    st.dataframe(pd.DataFrame(prows), hide_index=True)

        with st.expander("Per-Affix, Per-Relationship-Type & Calibration Reliability Breakdown"):
            af_rows = []
            for af, afd in sorted((cdata.get("by_affix") or {}).items()):
                ms_af = afd.get("models") or {}
                af_rows.append({
                    "Affix": f"-{af}", "Cases": afd.get("n", 0),
                    "Strict Copy-Base": round((ms_af.get("strict_copy_base") or {}).get("accuracy") or 0.0, 3),
                    "Structure-Aware Local": round((ms_af.get("structure_aware_local") or {}).get("accuracy") or 0.0, 3),
                    "Pure Remote": round((ms_af.get("strict_remote_consensus") or {}).get("accuracy") or 0.0, 3),
                    "Local+Mark": round((ms_af.get("local_base_only") or {}).get("accuracy") or 0.0, 3),
                    "Remote+Mark": round((ms_af.get("remote_family_only") or {}).get("accuracy") or 0.0, 3),
                    "Combined Rel": round((ms_af.get("combined_voting_rel") or {}).get("accuracy") or 0.0, 3),
                    "Formal 2025": round((ms_af.get("formal_corr_bl_2025") or {}).get("accuracy") or 0.0, 3),
                    "Formal 1999": round((ms_af.get("formal_lex_1999") or {}).get("accuracy") or 0.0, 3),
                })
            if af_rows:
                st.markdown("##### Per-Affix Accuracy")
                st.dataframe(pd.DataFrame(af_rows), hide_index=True)

            rt_rows = []
            for rt, rtd in sorted((cdata.get("by_relationship_type") or {}).items()):
                ms_rt = rtd.get("models") or {}
                rt_rows.append({
                    "Dominant Remote Relationship": rt, "Cases": rtd.get("n", 0),
                    "Strict Copy-Base": round((ms_rt.get("strict_copy_base") or {}).get("accuracy") or 0.0, 3),
                    "Pure Remote": round((ms_rt.get("strict_remote_consensus") or {}).get("accuracy") or 0.0, 3),
                    "Combined Rel": round((ms_rt.get("combined_voting_rel") or {}).get("accuracy") or 0.0, 3),
                })
            if rt_rows:
                st.markdown("##### Per-Relationship-Type Accuracy")
                st.dataframe(pd.DataFrame(rt_rows), hide_index=True)

            es_rows = []
            for es, esd in sorted((cdata.get("by_evidence_source") or {}).items()):
                ms_es = esd.get("models") or {}
                es_rows.append({
                    "Dominant Evidence Source": es, "Cases": esd.get("n", 0),
                    "Strict Copy-Base": round((ms_es.get("strict_copy_base") or {}).get("accuracy") or 0.0, 3),
                    "Local+Mark": round((ms_es.get("local_base_only") or {}).get("accuracy") or 0.0, 3),
                    "Remote+Mark": round((ms_es.get("remote_family_only") or {}).get("accuracy") or 0.0, 3),
                    "Combined Rel": round((ms_es.get("combined_voting_rel") or {}).get("accuracy") or 0.0, 3),
                })
            if es_rows:
                st.markdown("##### Per-Evidence-Source Accuracy")
                st.dataframe(pd.DataFrame(es_rows), hide_index=True)

            cm_pick = st.selectbox("Confusion Matrix for model", list(models_dict.keys()),
                                   format_func=lambda k: (models_dict.get(k) or {}).get("label", k), key="cons_cm_pick")
            cm_dict = (models_dict.get(cm_pick) or {}).get("confusion_matrix") or {}
            if cm_dict:
                all_lbls = sorted({k for k in cm_dict} | {pk for row in cm_dict.values() for pk in row}, key=lambda x: int(x))
                cm_df = pd.DataFrame(
                    [{**{"Actual \\ Pred": f"Syl {ak}"}, **{f"Pred {pk}": cm_dict.get(ak, {}).get(pk, 0) for pk in all_lbls}}
                     for ak in all_lbls]
                )
                st.dataframe(cm_df, hide_index=True)

            cal_bins = (models_dict.get("combined_voting_rel") or {}).get("calibration_bins") or []
            if cal_bins:
                st.markdown("##### Calibration Reliability (Combined Relationship-Aware Model)")
                st.dataframe(pd.DataFrame(cal_bins), hide_index=True)

    # --- Strict Copy-the-Base Audit & Error Analysis ---
    if err_json_path.exists():
        try:
            err_data = json.loads(err_json_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            err_data = None
        if err_data:
            with st.expander("Strict Copy-the-Base Baseline Audit & Error Analysis"):
                da = err_data.get("dictionary_audit") or {}
                st.caption(
                    f"CMUdict audit: {da.get('cmudict_total_words', 0):,} entries, "
                    f"{da.get('cmudict_multi_pron_words', 0):,} multi-pronunciation words, "
                    f"{da.get('decomposable_affix_words_missing_primary_stress', 0)} derived pairs missing primary stress."
                )
                cohs = err_data.get("cohorts") or {}
                audit_coh = st.selectbox("Baseline audit cohort", list(cohs.keys()), key="cons_err_coh")
                ac = cohs[audit_coh]
                st.markdown(
                    f"**Strict Copy-the-Base = {ac.get('strict_copy_base_accuracy', 0.0):.2%}** "
                    f"(`n = {ac.get('n_cases', 0):,}`, secondary stress at base position in `{ac.get('secondary_stress_at_bv_among_misses', 0):,}` misses, "
                    f"prefix-shifted accuracy `{ac.get('prefix_shifted_accuracy')}`)."
                )
                tax = ac.get("error_taxonomy") or {}
                if tax:
                    st.dataframe(pd.DataFrame([{"Failure Category": k, "Misses": v} for k, v in tax.items()]), hide_index=True)

    # --- CSV Exports & Annotation Import ---
    d_col1, d_col2, d_col3 = st.columns(3)
    with d_col1:
        if ds_csv_path.exists():
            st.download_button(
                "Download Disagreement Dataset (CSV)",
                ds_csv_path.read_bytes(),
                file_name="wordkin_disagreement_dataset.csv",
                mime="text/csv",
                key="dl_disagree_csv",
            )
    with d_col2:
        if rel_tmpl_csv_path.exists():
            st.download_button(
                "Export Candidate Relationships (CSV)",
                rel_tmpl_csv_path.read_bytes(),
                file_name="relationship_verification_template.csv",
                mime="text/csv",
                key="dl_rel_tmpl_csv",
            )
    with d_col3:
        if tmpl_csv_path.exists():
            st.download_button(
                "Export Case Annotation Template (CSV)",
                tmpl_csv_path.read_bytes(),
                file_name="linguist_annotation_template.csv",
                mime="text/csv",
                key="dl_tmpl_csv",
            )

    st.caption("A verified case needs Accepted and six yes answers. Partial and uncertain answers stay available for review. "
               "A verified family must contain at least one verified case.")
    st.caption("Imports merge completed decisions. Blank or unreviewed rows leave existing reviews intact. "
               "Rerun the evaluation to update its verified subsets.")
    for name, label, importer, store_path in [
        ("case", "Case annotations", verified.import_case_csv, verified.CASE_PATH),
        ("rel", "Candidate relationships", verified.import_relationship_csv, verified.RELATION_CANDIDATE_PATH),
    ]:
        token = f"{name}_upload_revision"
        upload = st.file_uploader(f"{label} (CSV)", type=["csv"], key=f"{name}_csv_up")
        if upload is None:
            st.session_state[token] = verified.revision(store_path)
        if upload is not None and st.button(f"Import {label.lower()}", key=f"{name}_import"):
            try:
                total = importer(upload.getvalue(), expected=st.session_state.get(token))
                st.session_state[token] = verified.revision(store_path)
            except (ValueError, csv.Error, OSError) as exc:
                st.error(f"Could not import {label.lower()}. {exc}")
            else:
                st.session_state["review_notice"] = f"{label} saved. {total} reviews on file."
                st.session_state.pop("cons_live_payload", None)
                st.rerun()
        if store_path.is_file():
            st.download_button(f"Download saved {label.lower()}", store_path.read_bytes(),
                               store_path.name, "text/csv", key=f"{name}_saved_csv")

    # --- Case-level Inspector & Linguist Verification Form ---
    st.divider()
    md(ui.headline("Case Inspector & Linguist Verification",
                   "Type ANY word (disagreement dataset, other splits, extended suffixes, roots, or novel words) "
                   "to inspect competing local vs. remote explanations, visualize its family, and record linguistic judgments."))
    f1, f2, f3 = st.columns([1.0, 1.2, 1.4])
    with f1:
        split_f = st.selectbox("Split", ["All", "test", "val", "train"], key="cons_split_f")
    with f2:
        expl_f = st.selectbox("Outcome filter", ["All"] + list(conservatism_test.EXPLANATION_CLASSES), key="cons_expl_f")
    with f3:
        search_q = st.text_input(
            "Type or search any word", "", key="cons_search",
            placeholder="Type any word (e.g. remediable, gelatinoid, unhappy, blargable)",
        ).strip().lower()

    filtered = [
        r for r in records
        if (split_f == "All" or r.get("split") == split_f)
        and (expl_f == "All" or r.get("explanation_class") == expl_f)
        and (not search_q or any(search_q in word.lower() for word in
                                 [r["target_word"], r["immediate_base"], *r["remote_relatives"]]))
    ]

    rec = None
    is_live_adaptive = False
    clean_q = "".join(ch for ch in search_q if ch.isalpha())
    exact_in_filtered = next((r for r in filtered if r.get("target_word", "").lower() == clean_q), None) if clean_q else None

    if filtered:
        st.caption(f"Showing {len(filtered)} matching disagreement cases (adaptive live analysis also available for any typed word).")
        opts = [r["target_word"] for r in filtered]
        live_opt = f"[Live adaptive] {search_q}"
        if clean_q and exact_in_filtered is None:
            opts = opts + [live_opt]
        pick_w = st.selectbox("Inspect word", opts, key="cons_pick_w")
        if pick_w == live_opt:
            is_live_adaptive = True
        else:
            rec = next(r for r in filtered if r["target_word"] == pick_w)
    elif clean_q:
        # Automatically adapt to ANY typed word even if outside disagreement dataset / current filter!
        in_other = next((r for r in records if r.get("target_word", "").lower() == clean_q), None)
        if in_other is not None and split_f == "All" and expl_f == "All":
            rec = in_other
        else:
            if in_other is not None:
                st.info(f"'{clean_q}' is in the '{in_other.get('split')}' split ({in_other.get('explanation_class')}); displaying live adaptive inspection.")
            else:
                st.info(f"'{clean_q}' is outside the 629-case disagreement subset; displaying live adaptive analysis.")
            is_live_adaptive = True
    else:
        st.caption(f"Showing 0 of {len(records)} disagreement cases under the selected filter. Type any word above to inspect it live.")

    if is_live_adaptive and search_q:
        insp_suite = _load_or_fit_conservatism_suite(lex, wikt, morphy, celex, rel_store, case_store)
        ares = conservatism_test.predict_arbitrary_word(
            search_q, insp_suite, lex=lex, wikt=wikt, morphy=morphy, celex=celex,
            zipf_fn=freq.zipf, verified_rel_store=rel_store, verified_case_store=case_store,
            corpus_records=records,
        )
        if not ares.get("ok"):
            md(ui.note("warn", "Cannot analyze typed input", ares.get("error", "")))
        else:
            rem_list = ares.get("remote_relatives") or []
            dm = ares.get("dataset_match") or {}
            rec = {
                "target_word": ares["target_word"],
                "affix": ares["surface_affix"] or ares["model_affix"],
                "family_id": dm.get("family_id") or f"live_{ares['target_word']}",
                "split": dm.get("split") or "live",
                "immediate_base": ares["immediate_base"] or ares["target_word"],
                "base_evidence": ares["base_evidence"],
                "local_base_value": ares["local_base_value"],
                "remote_relatives": [r["word"] for r in rem_list],
                "remote_relationship_types": [r["rel_type"] for r in rem_list],
                "remote_evidence_sources": [r["source"] for r in rem_list],
                "remote_family_values": [r["value"] for r in rem_list],
                "remote_consensus_value": ares["remote_consensus_value"],
                "dominant_relationship_type": rem_list[0]["rel_type"] if rem_list else "none",
                "observed_value": ares["observed_value"],
                "n_syllables": ares["n_syllables"],
                "heavy_penult": ares["heavy_penult"],
                "pronunciation_source": ares["observed_source"],
                "evidence_provenance": ares["base_evidence"],
                "genuine_disagreement": ares["genuine_disagreement"],
                "explanation_class": ares["explanation_class"],
                "raw_evidence_class": ares["raw_evidence_class"],
                "linguist_status": ares["linguist_status"],
                "linguist_verified": ares["linguist_verified"],
                "predictions": ares["predictions"],
                "confidences": ares["confidences"],
                "_syllable_chunks": ares["syllable_chunks"],
                "_bases_for_diagram": ares["bases_for_diagram"],
            }

    if rec is not None:
        pick_w = rec["target_word"]
        if not is_live_adaptive:
            sources = list(dict.fromkeys([rec["immediate_base"], *rec["remote_relatives"]]))
            source = st.selectbox("Compare pronunciation with", sources, key=f"phone_source_{pick_w}")
            pair = phone_comparison.comparison_html(lex, source, pick_w)
            if pair:
                md(f"<style>{phone_comparison.STYLE}</style>{pair}")
                st.caption(phone_comparison.LEGEND)
        interp = conservatism_test.interpret_case(rec)
        md(ui.verdict(
            f"{rec['target_word']} (-{rec['affix'] or 'none'}, {rec['split']} split): {interp['explanation_class']}",
            f"Verdict: {interp['theoretical_verdict']} | {interp['interpretation']} | Reliability: {interp['evidence_reliability']}",
        ))

        preds = rec["predictions"]
        confs = rec["confidences"]
        obs_v = rec.get("observed_value")
        try:
            insp_chunks = rec.get("_syllable_chunks") or syllables.syllabify_word(pick_w, int(rec["n_syllables"]))
        except Exception:  # noqa: BLE001
            insp_chunks = [pick_w]

        def _fmt_insp_stress(k: int) -> str:
            return "-".join(s.upper() if idx + 1 == k else s.lower() for idx, s in enumerate(insp_chunks))

        cmp_case_df = pd.DataFrame([
            {"Model": conservatism_test.MODEL_DISPLAY_NAMES.get(mk, mk),
             "Predicted Syllable": preds[mk],
             "Stress Pattern": _fmt_insp_stress(preds[mk]),
             "Confidence": confs.get(mk),
             "Observed": obs_v if obs_v is not None else "-",
             "Correct?": ("-" if obs_v is None else bool(preds[mk] == obs_v))}
            for mk in conservatism_test.MODEL_DISPLAY_NAMES if mk in preds
        ])
        st.dataframe(cmp_case_df, hide_index=True)
        if not is_live_adaptive and pick_w in extra.get("predictions", {}):
            st.caption("Supplementary predictor · " + _fmt_insp_stress(extra["predictions"][pick_w]))
        flagged = [r for r, src in zip(rec["remote_relatives"], rec["remote_evidence_sources"])
                   if families.needs_review(rec["immediate_base"], r, src)
                   and verified.link_status(cand_store, pick_w, rec["immediate_base"], r) != "accepted"]
        if flagged:
            st.caption("Weak spelling overlap or spelling-only evidence. Check these links · " + ", ".join(flagged))

        # Visual SVG connected lexical family graph + relatives table
        if rec.get("_bases_for_diagram") is not None:
            vis_bases = rec["_bases_for_diagram"]
        else:
            vis_bases = [model.Base(rec["immediate_base"], rec["local_base_value"], "local", rel_type=rec["base_evidence"], source=rec["base_evidence"])]
            for rw, rv, rt, rs in zip(
                rec["remote_relatives"], rec["remote_family_values"],
                rec["remote_relationship_types"], rec["remote_evidence_sources"],
            ):
                vis_bases.append(model.Base(rw, rv, "remote", rel_type=rt, source=rs))
        insp_rem_rows = [
            {"Relative": rw, "Aligned Syl": rv, "Relationship": rt, "Source": rs}
            for rw, rv, rt, rs in zip(
                rec.get("remote_relatives") or [],
                rec.get("remote_family_values") or [],
                rec.get("remote_relationship_types") or [],
                rec.get("remote_evidence_sources") or [],
            )
        ]
        top_insp = preds.get("combined_voting_rel", 1)
        try:
            vis_pr = model.predict(
                [b for b in vis_bases if b.value is not None] or [model.Base("_root", 1, "local")],
                int(rec["n_syllables"]), FEATURE, model.Params(),
                heavy_penult=bool(rec.get("heavy_penult", False)),
            )
            insp_probs = vis_pr.probs
        except Exception:  # noqa: BLE001
            insp_probs = {top_insp: float(confs.get("combined_voting_rel") or 1.0)}
        _render_conservatism_visuals(
            pick_w,
            f"{rec['immediate_base']} + -{rec['affix'] or 'none'}",
            vis_bases,
            int(rec["n_syllables"]),
            top_insp,
            insp_probs,
            insp_chunks,
            insp_rem_rows,
        )

        insp_key_sfx = hashlib.md5(pick_w.lower().encode("utf-8")).hexdigest()[:8]
        with st.expander("Annotate / Verify this case (Linguist Verification Workflow)"):
            prev = case_store.get(pick_w.lower(), {})
            rev_key = f"revision_{insp_key_sfx}"
            st.session_state.setdefault(rev_key, verified.revision(verified.CASE_PATH))
            c_col1, c_col2 = st.columns(2)
            chk_opts = ["", "yes", "no", "uncertain"]
            rem_opts = ["", "yes", "partial", "no", "uncertain"]
            with c_col1:
                b_ok = st.selectbox("Immediate base relationship correct?", chk_opts,
                                    index=chk_opts.index(prev.get("base_correct", "")) if prev.get("base_correct", "") in chk_opts else 0,
                                    key=f"lv_base_ok_{insp_key_sfx}")
                r_ok = st.selectbox("Remote relatives morphologically relevant?", rem_opts,
                                    index=rem_opts.index(prev.get("remote_relatives_relevant", "")) if prev.get("remote_relatives_relevant", "") in rem_opts else 0,
                                    key=f"lv_rem_ok_{insp_key_sfx}")
                s_ok = st.selectbox("Relationship synchronically valid?", chk_opts,
                                    index=chk_opts.index(prev.get("synchronically_valid", "")) if prev.get("synchronically_valid", "") in chk_opts else 0,
                                    key=f"lv_sync_ok_{insp_key_sfx}")
            with c_col2:
                p_ok = st.selectbox("Phonological property correctly extracted?", chk_opts,
                                    index=chk_opts.index(prev.get("property_extracted_ok", "")) if prev.get("property_extracted_ok", "") in chk_opts else 0,
                                    key=f"lv_prop_ok_{insp_key_sfx}")
                o_ok = st.selectbox("Observed pronunciation reliable?", chk_opts,
                                    index=chk_opts.index(prev.get("observed_pron_reliable", "")) if prev.get("observed_pron_reliable", "") in chk_opts else 0,
                                    key=f"lv_obs_ok_{insp_key_sfx}")
                g_ok = st.selectbox("Genuinely illustrates competing explanations?", chk_opts,
                                    index=chk_opts.index(prev.get("genuine_competing_case", "")) if prev.get("genuine_competing_case", "") in chk_opts else 0,
                                    key=f"lv_gen_ok_{insp_key_sfx}")
            st_opts = list(verified.STATUS_LABELS.values())
            cur_lbl = verified.status_label(prev.get("status", "unreviewed"))
            sel_lbl = st.radio("Annotation status", st_opts,
                               index=st_opts.index(cur_lbl) if cur_lbl in st_opts else 0,
                               horizontal=True, key=f"lv_status_{insp_key_sfx}")
            rev_name = st.text_input("Linguist / reviewer ID", prev.get("reviewer", ""), key=f"lv_reviewer_{insp_key_sfx}")
            rev_note = st.text_area("Linguistic notes & per-relative verdicts", prev.get("notes", ""), key=f"lv_notes_{insp_key_sfx}")
            if st.button("Save linguist annotation", type="primary", key=f"lv_save_{insp_key_sfx}"):
                try:
                    total_saved = verified.save_cases([{
                        "target_word": pick_w,
                        "affix": rec["affix"],
                        "immediate_base": rec["immediate_base"],
                        "family_id": rec["family_id"],
                        "status": verified.normalize_status(sel_lbl),
                        "base_correct": b_ok,
                        "remote_relatives_relevant": r_ok,
                        "synchronically_valid": s_ok,
                        "property_extracted_ok": p_ok,
                        "observed_pron_reliable": o_ok,
                        "genuine_competing_case": g_ok,
                        "remote_verdicts": prev.get("remote_verdicts", ""),
                        "reviewer": rev_name,
                        "notes": rev_note,
                    }], expected=st.session_state[rev_key])
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
                    return
                st.session_state[rev_key] = verified.revision(verified.CASE_PATH)
                st.session_state["review_notice"] = f"Saved {pick_w} ({sel_lbl}). {total_saved} case reviews on file."
                st.session_state.pop("cons_live_payload", None)
                st.rerun()


# ---------- tab: discover ----------
def tab_discover():
    st.session_state.setdefault("disc_typed", "able, ive, ion, ity")
    md(ui.headline("Pattern Finder", "See which word endings follow the starting word vs. borrowing stress from relatives."))

    picked = st.multiselect("Select endings to scan", ENDINGS, default=["able", "ive"],
                            format_func=lambda e: "-" + e)
    typed = st.text_input("Or type endings (comma-separated)", key="disc_typed")
    endings = list(dict.fromkeys([e for e in (clean_ending(t) for t in typed.split(",")) if e] + list(picked)))
    if not endings:
        md(ui.note("info", "Pick or type at least one ending"))
        return
    targets = endings
    disc_mode = st.radio(
        "Evidence mode",
        ["Exploratory (all candidates, rejected excluded)", "Verified research (accepted relations only)"],
        horizontal=True,
        key="disc_mode",
    )
    disc_verified_only = disc_mode.startswith("Verified")
    vstore = verified.load()
    disc_key = (tuple(targets), lex.source, drop_amb, use_wikt_scan, disc_verified_only, verified.evidence_version())
    run_disc = st.button("Scan endings", type="primary", key="rundisc")
    disc_store = st.session_state.setdefault("disc_results", {})
    if run_disc or disc_key not in disc_store:
        if not run_disc:
            md(ui.note("info", "Ready to scan", "Click Scan endings to analyze dictionary patterns for the chosen endings."))
            return
        pbar = st.empty()
        summary, all_rows = [], []
        n_end = max(1, len(targets))
        for i, e in enumerate(targets):
            rows = discovery.scan_affix(
                lex, e, FEATURE,
                wikt=wikt if use_wikt_scan else None,
                morphy=morphy if use_wikt_scan else None,
                celex=celex if use_wikt_scan else None,
                verified_store=vstore,
                verified_only=disc_verified_only,
                progress=lambda f, msg, idx=i, end=e: _slot_md(
                    pbar, ui.progress_bar((idx + f) / n_end, f"Scanning -{end} ({idx + 1}/{n_end})", msg)
                ),
            )
            s_ = discovery.summarize(rows, drop_amb)
            local_backed = sum(1 for r in rows if r.base_evidence != "spelling" and not (drop_amb and r.ambiguous))
            summary.append({"Ending": "-" + e, "Words": s_["pairs"],
                            "Local base backed": local_backed,
                            "Remote voters backed": f"{s_['remote_backed']}/{s_['remote_total']}" if s_["remote_total"] else "0/0",
                            "Disagreements": s_["split"], "Copies base": s_["local"],
                            "Copies relative": s_["remote"], "Other": s_["neither"]})
            all_rows += [{"Ending": "-" + e, "New word": r.derivative, "Built from": r.base,
                          "Base evidence": r.base_evidence, "Base stress": r.base_value, "New stress": r.derived_value,
                          "Relatives": ", ".join(f"{w}:{v}[{r.remote_src.get(w, 'spelling')}]" for w, v in r.remote[:6]),
                          "Result": {"local": "copies base", "remote": "copies relative",
                                     "neither": "neither", "uninformative": "relatives agree"}[r.outcome],
                          "Unreliable": r.ambiguous} for r in rows]
        _slot_md(pbar, ui.progress_bar(1.0, "Scan complete", f"Scanned {len(targets)} endings"))
        _slot_clear(pbar)
        disc_store[disc_key] = (summary, all_rows)
    summary, all_rows = disc_store[disc_key]

    sum_df = pd.DataFrame(summary)
    if len(sum_df):
        md(ui.kpi_row([
            (f"{len(sum_df)}", "Endings scanned"),
            (f"{int(sum_df['Words'].sum()):,}", "Total words checked"),
            (f"{int(sum_df['Disagreements'].sum()):,}", "Disagreement cases"),
            (f"{int(sum_df['Copies relative'].sum()):,}", "Copied a relative"),
        ]))
    if len(sum_df) and sum_df["Disagreements"].sum() > 0:
        melt = sum_df.melt(id_vars=["Ending"], value_vars=["Copies base", "Copies relative", "Other"],
                           var_name="Outcome", value_name="Case count")
        ch = (alt.Chart(melt)
              .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
              .encode(y=alt.Y("Ending:N", title=""),
                      x=alt.X("Case count:Q", title="Disagreement words"),
                      color=alt.Color("Outcome:N", scale=alt.Scale(range=["#14A39B", "#D81610", "#7C89A6"])),
                      tooltip=["Ending", "Outcome", "Case count"])
              .properties(height=max(160, len(sum_df) * 34)))
        show_chart(ch)

    st.dataframe(sum_df, hide_index=True)

    if all_rows:
        with st.expander("Browse word-by-word table"):
            df = pd.DataFrame(all_rows)
            view = st.radio("Filter", ["Only disagreement cases", "All words"], horizontal=True)
            if view.startswith("Only"):
                df = df[df["Result"] != "relatives agree"]
            if st.checkbox("Only dictionary-backed bases", value=False, key="onlywikt"):
                df = df[df["Base evidence"] != "spelling"]
            if drop_amb:
                df = df[~df["Unreliable"]]
            st.dataframe(df.drop(columns=["Unreliable"]), hide_index=True)
            st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "wordkin_patterns.csv", "text/csv")


# ---------- tab: audio ----------
def _reference_word_for_speech(word: str):
    """Return (word, digits, n_syl, top_syl, source_note) for a single word or two-word compound/phrase."""
    w = word.strip().lower()
    parts = [t for t in w.replace("-", " ").split() if t]
    if len(parts) == 2:
        p1, p2 = pron.get(parts[0]), pron.get(parts[1])
        if p1 and p2:
            rel_kind, _ = compose.classify_merge(parts[0], parts[1], lex, wikt=wikt)
            d1 = [2 if x == 1 else x for x in p1.digits] if rel_kind == "phrase" else list(p1.digits)
            d2 = list(p2.digits) if rel_kind == "phrase" else [2 if x == 1 else x for x in p2.digits]
            digits = d1 + d2
            top = next((i for i, v in enumerate(digits, 1) if v == 1), 1)
            return w, digits, len(digits), top, f"{p1.source} + {p2.source} ({rel_kind})"
    p = pron.get(w)
    if w.isalpha():
        guide = pronounce_guide.build_sounds_like(w, lex=lex, wikt=wikt, pron=pron)
        p = Pron(w, guide.stress, guide.source, guide.ipa_word)
    if p:
        d = p.digits
        top = next((i for i, v in enumerate(d, 1) if v == 1), 1)
        return w, d, len(d), top, f"{p.source}"
    return w, [1], 1, 1, "Estimated"


def tab_audio():
    last = st.session_state.get("last_pred")
    saved_log = config.DATA_DIR / "speaker_results.csv"
    with st.expander("Optional local speaker log"):
        st.caption("Only measurements and the speaker details you enter are saved. Use anonymous IDs. "
                   "Audio is never stored in this file. On a shared server the file is shared.")
        persist = st.checkbox("Also keep future saved results on this computer", value=False, key="persist_log")
        if saved_log.is_file():
            st.download_button("Download local speaker log", saved_log.read_bytes(), saved_log.name, "text/csv")
    md(ui.headline("Speak & Check",
                   "Record yourself saying any English word. Audio stays local unless you opt in to speech-to-text recognition."))

    mic_col, up_col = st.columns([1, 1], gap="large")
    with mic_col:
        rec = st.audio_input("Record with your microphone", key="mic_rec") if hasattr(st, "audio_input") else None
    with up_col:
        up = st.file_uploader("Or upload a WAV recording", type=["wav"], key="wavup")
    st.caption("Use localhost or HTTPS and allow microphone access in your browser. "
               f"Record one word or upload a PCM WAV. Both allow up to {audio.MAX_SECONDS:g} seconds.")
    src = rec if rec is not None else up
    if rec is not None and up is not None:
        source = st.radio("Check which recording?", ["Microphone", "WAV upload"], horizontal=True)
        src = rec if source == "Microphone" else up

    allow_stt = not offline and st.checkbox(
        "Auto-detect spoken word using external speech recognition (sends audio clip to Google Speech API; leave unchecked to keep audio 100% local)",
        value=False,
        key="stt_consent",
    )

    st.session_state.setdefault("spk_target", "")
    heard = None
    raw_bytes = None
    speech_pbar = st.empty()
    if src is not None:
        raw_bytes = src.getvalue()
        try:
            x, sr = audio.read_wav_bytes(raw_bytes)
        except ValueError as exc:
            md(ui.note("warn", "Recording could not be read", str(exc)))
            return
        st.audio(raw_bytes, format="audio/wav")
        peak, problem = audio.check_recording(x, sr)
        if problem:
            md(ui.note("warn", "Check recording", problem))
            return
        origin = "Microphone" if src is rec else "WAV upload"
        st.caption(f"{origin} signal detected · {len(x)/sr:.2f} s · peak {peak:.0%} · {sr:,} Hz")
        h = hashlib.sha1(raw_bytes).hexdigest()
        if allow_stt:
            if st.session_state.get("_last_audio_hash") != h:
                _slot_md(speech_pbar, ui.progress_bar(0.35, "Listening to your audio...", "Recognizing spoken word"))
                heard = audio.transcribe_wav_bytes(raw_bytes)
                st.session_state["_last_audio_hash"] = h
                st.session_state["_last_heard"] = heard
                if heard:
                    st.session_state["_pending_sync_word"] = heard
                    _slot_md(speech_pbar, ui.progress_bar(1.0, f"Recognized \"{heard}\"", "Updating all tabs..."))
                    st.rerun()
            else:
                heard = st.session_state.get("_last_heard")
            if not heard:
                st.caption("Could not recognize a word. Type it below to check stress locally or record again.")
    _slot_clear(speech_pbar)

    typed_word = st.text_input(
        "Target word (synced across tabs, or type the word you said)",
        on_change=_on_speech_change,
        placeholder=(f"Type a word (or leave blank to check '{last['label']}')"
                     if last else "Type the word you are saying, e.g. hello or remediable"),
        key="spk_target",
    ).strip().lower()

    if heard:
        md(ui.note("ok", f"You said: \"{heard}\"",
                   "WordKin recognized this word and updated all tabs."))

    active_word = typed_word or heard
    selected = st.session_state.get("selected_reading")
    if not selected or selected.word.lower() != active_word:
        selected = None
    use_family_model = bool(last and not active_word)
    if last and active_word and active_word == last.get("word"):
        use_family_model = st.checkbox("Compare with the word-family prediction", value=False)
    if use_family_model:
        label = last["label"]
        probs = last["probs"]
        n_syl = last["n_new"]
        top_pred = max(probs, key=probs.get)
        ref_digits = None
        pred_source = "Word-family model prediction"
        relatives = last.get("relatives", [])
    elif active_word:
        if selected:
            ref_digits = selected.stress
            label, n_syl = active_word, len(ref_digits)
            top_pred = ref_digits.index(1) + 1
            pred_source = f"Word Explorer /{selected.ipa_word}/"
        else:
            label, ref_digits, n_syl, top_pred, pred_source = _reference_word_for_speech(active_word)
        probs = None
        pred_source = f"Dictionary / baseline reference ({pred_source})"
        relatives = families.build_family(active_word, lex, wikt, limit=8, mode="auto",
                                          known=pron.has, morphy=morphy, celex=celex).relatives
    else:
        label, probs, ref_digits, n_syl, top_pred, pred_source = "", None, None, 0, None, ""
        relatives = []

    word_for_syl = active_word or (last.get("word") if last else "") or label
    if use_family_model and last and last.get("syl_parts"):
        syl_parts = list(last["syl_parts"])
    elif selected and not use_family_model:
        syl_parts = list(selected.syllables)
    else:
        parts = [t for t in word_for_syl.replace("-", " ").split() if t]
        if len(parts) == 2 and n_syl:
            n1 = compose.part_syllables(parts[0], pron=pron)
            n2 = max(1, n_syl - n1)
            syl_parts = syllables.syllabify_word(parts[0], n1) + syllables.syllabify_word(parts[1], n2)
        else:
            syl_parts = syllables.syllabify_word(word_for_syl, n_syl) if n_syl else []

    if label:
        if use_family_model and probs is not None:
            md(ui.stress_strip(f"Expected stress for '{word_for_syl}' ({pred_source})", probs, n_syl, top_pred, syllables=syl_parts))
        elif ref_digits is not None:
            md(ui.stress_pattern(ref_digits, f"Reference stress for '{word_for_syl}' ({pred_source})", syllables=syl_parts))
        m_text = first_meaning(active_word) if active_word else None
        if m_text:
            st.caption(f"Meaning: {m_text}")

    if raw_bytes is None:
        md(ui.note("info", "Ready to listen",
                   "Press the microphone icon above and say a word clearly, or upload a WAV file."))
        return

    if not label:
        md(ui.note("warn", "No target word selected",
                   "Type the word you said in the box above (or enable speech recognition) to check your syllable stress."))
        return

    audio_pbar = st.empty()
    _slot_md(audio_pbar, ui.progress_bar(0.33, "Reading audio waveform...", "Decoding PCM samples"))
    if n_syl < 2:
        _slot_clear(audio_pbar)
        md(ui.note("info", f"'{label}' has 1 syllable", "Stress comparison applies to words with 2 or more syllables."))
        return

    _slot_md(audio_pbar, ui.progress_bar(0.70, f"Measuring {n_syl} syllables...", "Computing loudness, duration, and pitch"))
    res = audio.detect_stress(x, sr, n_syl)
    _slot_clear(audio_pbar)
    for w in res.warnings:
        md(ui.note("warn", w))
    if res.position is None:
        st.caption("Inconclusive. Record again before comparing stress.")
        return

    matched = (res.position == top_pred)
    det_chunk = syl_parts[res.position - 1].upper() if 1 <= res.position <= len(syl_parts) else f"Syllable {res.position}"
    exp_chunk = syl_parts[top_pred - 1].upper() if top_pred and 1 <= top_pred <= len(syl_parts) else f"Syllable {top_pred}"
    p_model = probs.get(res.position) if (use_family_model and probs) else None
    sub_msg = (
        f"Word-family model gave Syllable {res.position} a {p_model:.0%} probability; detector prominence margin {res.confidence:.1f}."
        if p_model is not None
        else f"Acoustic detector prominence margin: {res.confidence:.1f} (experimental pilot detector, not a probability)."
    )
    md(ui.verdict(
        f"{'Match!' if matched else 'Different stress:'} You stressed Syllable {res.position} \"{det_chunk}\" "
        f"(Reference: Syllable {top_pred} \"{exp_chunk}\")",
        sub_msg,
    ))

    c_left, c_right = st.columns([1, 1], gap="large")
    with c_left:
        md(ui.stress_strip("Audio detector prominence (pilot)", {res.position: 1.0}, n_syl, res.position, syllables=syl_parts))
    with c_right:
        sdf = (pd.DataFrame(res.syllables).rename(columns={
            "syllable": "Syllable", "energy_db": "Loudness (dB)", "duration_s": "Length (s)", "f0_hz": "Pitch (Hz)"
        }) if res.syllables else pd.DataFrame())
        if len(sdf):
            min_db = float(sdf["Loudness (dB)"].min())
            sdf["Relative Loudness (+dB)"] = (sdf["Loudness (dB)"] - min_db + 1.0).round(1)
            sdf["Part"] = [
                f"{int(s)}: {syl_parts[int(s) - 1]}" if 1 <= int(s) <= len(syl_parts) else f"Syl {int(s)}"
                for s in sdf["Syllable"]
            ]
            ch = (alt.Chart(sdf)
                  .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#14A39B")
                  .encode(x=alt.X("Part:N", sort=None, title="Syllable"),
                          y=alt.Y("Relative Loudness (+dB):Q", title="Relative Loudness (+dB)"),
                          tooltip=["Part", "Loudness (dB)", "Length (s)", "Pitch (Hz)"])
                  .properties(height=180))
            show_chart(ch)

    if not matched:
        alt_pos = lex.feature_set(word_for_syl, FEATURE) if word_for_syl in lex else set()
        reasons = audio.explain_difference(res, top_pred, word=word_for_syl,
                                           syl_parts=syl_parts, alt_positions=alt_pos)
        if reasons:
            st.markdown("#### Why might this difference happen?")
            for title, detail in reasons:
                md(f'<div class="vbx-meaning-card"><b>{ui.esc(title)}:</b> {ui.esc(detail)}</div>')

    with st.expander("Acoustic measurements & session log"):
        st.dataframe(sdf.round(2), hide_index=True)
        speaker = st.text_input("Speaker ID (anonymous)", "S01", key="spk")
        variety = st.text_input("Speaker variety / dialect (optional)", "", key="spk_var", placeholder="e.g. Indian English, US English")
        known = st.multiselect("Related words known", relatives, key="known")
        if st.button("Save result", key="savelog"):
            st.session_state.setdefault("log", []).append({
                "speaker": speaker, "variety": variety, "word": word_for_syl, "heard": heard or "",
                "stt_consent": bool(allow_stt), "detected": res.position,
                "reference_or_expected": top_pred, "source": pred_source,
                "confidence_margin": round(res.confidence, 2),
                "model_prob": round(p_model, 3) if p_model is not None else None,
                "known_relatives": ";".join(known),
            })
            if persist:
                saved_log.parent.mkdir(parents=True, exist_ok=True)
                row = st.session_state["log"][-1]
                with saved_log.open("a", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if stream.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                st.caption("Saved measurements in data/speaker_results.csv.")
        log = st.session_state.get("log", [])
        if log:
            ldf = pd.DataFrame(log)
            st.dataframe(ldf, hide_index=True)
            st.download_button("Download results (CSV)", ldf.to_csv(index=False).encode("utf-8"),
                               "wordkin_speaker_results.csv", "text/csv")


for tab, fn in zip(tabs, [tab_home, tab_lookup, tab_family, tab_compare, tab_conservatism, tab_discover, tab_audio]):
    if getattr(tab, "open", True) is not False:
        with tab:
            safe(fn)
