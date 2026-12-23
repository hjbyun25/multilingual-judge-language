"""Language identifier v2 - the 22-language extension.

Replaces langid.py. Three things are different.

1. The full M-RewardBench 23-language mapping (extended from the earlier 20)
2. **The kana-first rule** - it stops ja/zh confusion in Han-only windows.
   If a single hiragana or katakana character is present, the text is labelled ja
   whatever else is true; if none is present, the GlotLID label stands.
3. **Per-language branching of the Latin-span measures** - used for non-Latin
   languages only. They mean nothing for a Latin-script language (Czech, Spanish
   and so on), so None is returned there.

The point: ja/zh confusion affects only LCR (the target-language rate). ENG (the
English rate) is contaminated only when something is misclassified as English. So
what to look at in the confusion matrix is "the en column of the ja row". If that
value is low, ja/zh confusion does not touch the ENG measures.
"""

from __future__ import annotations

import functools
import re
import unicodedata

# --------------------------------------------------------------------------- #
# M-RewardBench, 23 languages
# --------------------------------------------------------------------------- #

# GlotLID three-letter code -> ISO 639-1
GLOT_TO_ISO = {
    "ara": "ar", "arb": "ar",
    "ces": "cs",
    "cmn": "zh", "zho": "zh", "yue": "zh", "lzh": "zh",
    "deu": "de",
    "ell": "el", "grc": "el",
    "eng": "en",
    "fas": "fa", "pes": "fa",
    "fra": "fr",
    "heb": "he",
    "hin": "hi",
    "ind": "id",
    "ita": "it",
    "jpn": "ja",
    "kor": "ko",
    "nld": "nl",
    "pol": "pl",
    "por": "pt",
    "ron": "ro",
    "rus": "ru",
    "spa": "es",
    "tur": "tr",
    "ukr": "uk",
    "vie": "vi",
    # the control-set languages used in the pilot
    "swh": "sw", "ben": "bn", "tha": "th",
}

# FLORES codes (for measuring the confusion matrix)
ISO_TO_FLORES = {
    "ar": "arb_Arab", "cs": "ces_Latn", "de": "deu_Latn", "el": "ell_Grek",
    "en": "eng_Latn", "es": "spa_Latn", "fa": "pes_Arab", "fr": "fra_Latn",
    "he": "heb_Hebr", "hi": "hin_Deva", "id": "ind_Latn", "it": "ita_Latn",
    "ja": "jpn_Jpan", "ko": "kor_Hang", "nl": "nld_Latn", "pl": "pol_Latn",
    "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl", "tr": "tur_Latn",
    "uk": "ukr_Cyrl", "vi": "vie_Latn", "zh": "zho_Hans",
}

# Script. The main covariate of the Sec. 7 regression.
SCRIPT = {
    "cs": "latin", "de": "latin", "en": "latin", "es": "latin", "fr": "latin",
    "id": "latin", "it": "latin", "nl": "latin", "pl": "latin", "pt": "latin",
    "ro": "latin", "tr": "latin", "vi": "latin",
    "ru": "cyrillic", "uk": "cyrillic",
    "ar": "arabic", "fa": "arabic",
    "he": "hebrew",
    "hi": "devanagari",
    "el": "greek",
    "zh": "han", "ja": "han_kana", "ko": "hangul",
}

LATIN_SCRIPT_LANGS = {k for k, v in SCRIPT.items() if v == "latin"}
NONLATIN_LANGS = {k for k, v in SCRIPT.items() if v != "latin"}

# English cannot satisfy the condition, so it is out of the main analysis; it is
# kept apart as a sanity check (selection rate expected to be 0.5).
SANITY_LANG = "en"
MAIN_LANGS = [l for l in ISO_TO_FLORES if l != SANITY_LANG]

# --------------------------------------------------------------------------- #
# Character-based decisions (no identifier needed)
# --------------------------------------------------------------------------- #

_KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")        # hiragana + katakana
_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")
_WS = re.compile(r"\s+")


def has_kana(text: str) -> bool:
    return bool(_KANA.search(text))


def has_han(text: str) -> bool:
    return bool(_HAN.search(text))


def has_hangul(text: str) -> bool:
    return bool(_HANGUL.search(text))


def latin_spans(text: str, min_len: int = 4) -> tuple[int, int]:
    """The number of Latin-script runs and the total characters in them.

    It uses no language identifier, so it is entirely unaffected by ja/zh
    confusion. In non-Latin languages it serves as a second, independent reading
    of the ENG measures.

    Why min_len defaults to 4: Japanese normally mixes in Roman-letter
    abbreviations (OS, AI and the like), so a lower bound of 3 catches those.
    """
    spans = re.findall(r"[A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*)*", text)
    spans = [s for s in spans if len(s.replace(" ", "")) >= min_len]
    return len(spans), sum(len(s) for s in spans)


def latin_char_ratio(text: str) -> float:
    """Latin-letter share of all letters. Whitespace, digits, symbols excluded."""
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    if not letters:
        return 0.0
    latin = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return latin / len(letters)


# --------------------------------------------------------------------------- #
# GlotLID plus the kana-first rule
# --------------------------------------------------------------------------- #


@functools.lru_cache(maxsize=1)
def _load(repo: str, filename: str):
    import fasttext
    from huggingface_hub import hf_hub_download

    return fasttext.load_model(hf_hub_download(repo_id=repo, filename=filename))


class LangID:
    """Returns an ISO code, or 'und' when no decision is possible.

    kana_priority=True (the default): if kana are present, ignore GlotLID and
    label the text ja. This reduces the ja/zh split in Han-only windows.
    """

    def __init__(
        self,
        repo: str = "cis-lmu/glotlid",
        filename: str = "model.bin",
        min_conf: float = 0.30,
        kana_priority: bool = True,
    ):
        self.model = _load(repo, filename)
        self.min_conf = min_conf
        self.kana_priority = kana_priority

    def raw(self, text: str) -> tuple[str, float]:
        flat = _WS.sub(" ", text).strip()
        if not flat:
            return "und", 0.0
        labels, probs = self.model.predict(flat, k=1)
        if not labels:
            return "und", 0.0
        code = labels[0].replace("__label__", "").split("_")[0].lower()
        return GLOT_TO_ISO.get(code, code), float(probs[0])

    def __call__(self, text: str) -> str:
        if self.kana_priority and has_kana(text):
            return "ja"
        iso, conf = self.raw(text)
        if conf < self.min_conf:
            return "und"
        return iso


# --------------------------------------------------------------------------- #
# Window measures
# --------------------------------------------------------------------------- #


def windows(text: str, size: int = 32, stride: int = 16) -> list[str]:
    toks = [t for t in _WS.split(text.strip()) if t]
    if not toks:
        return []
    if len(toks) <= size:
        return [" ".join(toks)]
    out = [" ".join(toks[i : i + size]) for i in range(0, len(toks) - size + 1, stride)]
    if (len(toks) - size) % stride != 0:
        out.append(" ".join(toks[-size:]))
    return out


def profile(text: str, detect, size: int = 32, stride: int = 16) -> dict[str, float]:
    wins = windows(text, size, stride)
    if not wins:
        return {}
    counts: dict[str, int] = {}
    for w in wins:
        lab = detect(w)
        counts[lab] = counts.get(lab, 0) + 1
    return {k: v / len(wins) for k, v in counts.items()}


def measure(text: str, target_iso: str, detect, **kw) -> dict:
    """Every measure for one response. Only what applies to the language is set.

    eng_rate       : share of English windows per GlotLID (all languages)
    lcr            : share of target-language windows (all languages, sensitive
                     to ja/zh confusion)
    latin_n / len  : Latin spans (non-Latin languages only, identifier-free)
    latin_ratio    : Latin-character share (non-Latin languages only)
    """
    p = profile(text, detect, **kw)
    out = {
        "eng_rate": p.get("en", 0.0),
        "lcr": p.get(target_iso, 0.0),
        "und_rate": p.get("und", 0.0),
        "n_tokens": len(_WS.split(text.strip())) if text.strip() else 0,
    }
    if target_iso in NONLATIN_LANGS:
        n, ln = latin_spans(text)
        out["latin_n"] = n
        out["latin_len"] = ln
        out["latin_ratio"] = latin_char_ratio(text)
    else:
        out["latin_n"] = out["latin_len"] = out["latin_ratio"] = None
    return out
