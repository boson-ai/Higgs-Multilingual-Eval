"""WER/CER metrics for Higgs-Multilingual-Eval.

Both metrics return ``(edits, ref_len)`` counts for one (reference, hypothesis)
pair. Aggregate corpus-level per language as ``sum(edits) / max(1, sum(ref_len))``,
then macro-average across languages.

Text normalization follows Omnilingual ASR's per-language scheme
(https://github.com/facebookresearch/omnilingual-asr), with benchmark-specific
entries added in ``utils/omnilingual/norm_config_module.py``.
"""

import re
import unicodedata

import jiwer
from unidecode import unidecode

from .omnilingual.norm_config_module import norm_config

_LANG_TO_ISO3 = {
    # ISO-639-1, one-to-one with the iso table
    "af": "afr", "am": "amh", "as": "asm", "ba": "bak", "be": "bel",
    "bg": "bul", "bn": "ben", "ca": "cat", "cs": "ces", "cy": "cym",
    "da": "dan", "de": "deu", "el": "ell", "en": "eng", "eo": "epo",
    "es": "spa", "eu": "eus", "fi": "fin", "fr": "fra", "ga": "gle",
    "gl": "glg", "gu": "guj", "ha": "hau", "he": "heb", "hi": "hin",
    "hr": "hrv", "ht": "hat", "hu": "hun", "hy": "hye", "id": "ind",
    "ig": "ibo", "is": "isl", "it": "ita", "ja": "jpn", "ka": "kat",
    "kk": "kaz", "km": "khm", "kn": "kan", "ko": "kor", "ky": "kir",
    "la": "lat", "lb": "ltz", "lg": "lug", "ln": "lin", "lt": "lit",
    "mi": "mri", "mk": "mkd", "ml": "mal", "mr": "mar", "mt": "mlt",
    "my": "mya", "nl": "nld", "ny": "nya", "oc": "oci", "pa": "pan",
    "pl": "pol", "pt": "por", "ro": "ron", "ru": "rus", "rw": "kin",
    "sd": "snd", "sk": "slk", "sl": "slv", "sn": "sna", "so": "som",
    "sv": "swe", "ta": "tam", "te": "tel", "tg": "tgk", "th": "tha",
    "tl": "tgl", "tr": "tur", "ug": "uig", "uk": "ukr", "ur": "urd",
    "vi": "vie", "wo": "wol", "xh": "xho", "yo": "yor", "zu": "zul",
    # Macrolanguage -> canonical individual member
    "ar": "arb", "az": "azj", "et": "ekk", "fa": "pes", "ff": "ful",
    "lv": "lvs", "mn": "khk", "ms": "zsm", "ne": "npi", "no": "nob",
    "om": "orm", "ps": "pus", "sq": "sqi", "sw": "swh", "uz": "uzn",
    "zh": "cmn",
    # Already ISO-639-3 (passthrough)
    "ast": "ast", "bs": "bos", "ceb": "ceb", "ckb": "ckb", "jw": "jav",
    "kab": "kab", "kam": "kam", "kea": "kea", "luo": "luo", "mhr": "mhr",
    "nso": "nso", "sr": "srp", "umb": "umb", "yue": "yue",
}

# Languages scored at character level for both metrics: most are written
# without spaces between words, and Korean and Amharic space words
# inconsistently, so word-level alignment is unreliable.
_CER_LANGS = {"am", "ja", "km", "ko", "my", "th", "yue", "zh"}


# Source: https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/workflows/dataprep/text_tools.py
def text_normalize(text, iso_code, lower_case=True, remove_numbers=True, remove_brackets=False):
    config = norm_config.get(iso_code, norm_config["*"])

    for field in ["lower_case", "punc_set", "del_set", "mapping", "digit_set", "unicode_norm"]:
        if field not in config:
            config[field] = norm_config["*"][field]

    text = unicodedata.normalize(config["unicode_norm"], text)

    if config["lower_case"] and lower_case:
        text = text.lower()

    text = re.sub(r"\([^\)]*\d[^\)]*\)", " ", text)
    if remove_brackets:
        text = re.sub(r"\([^\)]*\)", " ", text)

    for old, new in config["mapping"].items():
        text = re.sub(old, new, text)

    normalized_text = re.sub(r"[" + config["punc_set"] + "]", " ", text)
    normalized_text = re.sub(r"[" + config["del_set"] + "]", "", normalized_text)

    if remove_numbers:
        digits_pattern = "[" + config["digit_set"] + "]+"
        complete_digit_pattern = (
            r"^" + digits_pattern + r"(?=\s)|(?<=\s)"
            + digits_pattern + r"(?=\s)|(?<=\s)"
            + digits_pattern + "$"
        )
        normalized_text = re.sub(complete_digit_pattern, " ", normalized_text)

    if config["rm_diacritics"]:
        normalized_text = unidecode(normalized_text)

    return re.sub(r"\s+", " ", normalized_text).strip()


def _normalize(text: str, lang: str) -> str:
    iso3 = _LANG_TO_ISO3.get(lang, lang)
    return text_normalize(
        text, iso_code=iso3,
        lower_case=True, remove_numbers=False, remove_brackets=False,
    )


def _jiwer_components(ref: str, hyp: str) -> tuple[int, int]:
    """(edit_distance, ref_length) from jiwer's word alignment."""
    m = jiwer.process_words(ref, hyp)
    edits = m.substitutions + m.deletions + m.insertions
    ref_len = m.hits + m.substitutions + m.deletions
    return edits, ref_len


def calculate_wer(ref: str, hyp: str, lang: str) -> tuple[int, int]:
    """WER counts: word-level, or character-level for the languages in _CER_LANGS."""
    ref = _normalize(ref, lang)
    hyp = _normalize(hyp, lang)

    if lang.split("-")[0] in _CER_LANGS:
        # No reliable word boundaries -> character-level (strip all spaces).
        ref = " ".join(list(re.sub(r"\s+", "", ref)))
        hyp = " ".join(list(re.sub(r"\s+", "", hyp)))

    return _jiwer_components(ref, hyp)


def calculate_cer(ref: str, hyp: str, lang: str) -> tuple[int, int]:
    """Segmentation-invariant CER counts: character-level, all whitespace stripped."""
    def post(text: str) -> str:
        text = re.sub(r"\s+", "", _normalize(text, lang))
        return " ".join(list(text))

    ref = post(ref)
    hyp = post(hyp)

    return _jiwer_components(ref, hyp)
