"""Stylometric / statistical features.

These are cheap to compute (CPU, no model inference) and capture
distributional differences between human and machine writing that survive
domain shift better than learned encoders. Inspired by Stamatatos (2009)
and the stylometric components of recent SemEval-2024 task-8 submissions.

We avoid heavy linguistic resources (pymorphy3, razdel) for the core 10
features so this stays fast on the full CoAT (≈245k texts < 30 s on a CPU).
"""

from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np

# Cyrillic letters + Latin + digits — used for "is alphanumeric" tests.
_CYR = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
_LAT = string.ascii_letters
_ALNUM = set(_CYR + _LAT + string.digits)
_PUNCT = set(string.punctuation + "«»—–…„")
_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY")

_SENT_SPLIT = re.compile(r"[.!?]+\s+|\n+")
_WORD_SPLIT = re.compile(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z\-']*")

# A small Russian function-word list. Frequencies of these are known
# discriminators in Russian stylometry.
_FUNCTION_WORDS: tuple[str, ...] = (
    "и", "в", "не", "на", "я", "что", "он", "с", "по", "это", "она", "этот",
    "к", "но", "они", "мы", "как", "из", "у", "за", "вы", "так", "же", "от",
    "о", "то", "же", "бы", "был", "была", "были", "быть", "если", "только",
    "когда", "где", "уже", "ещё", "его", "её", "их",
)

FEATURE_NAMES: tuple[str, ...] = (
    "n_chars",
    "n_words",
    "n_sentences",
    "avg_word_len",
    "avg_sent_len_words",
    "type_token_ratio",
    "punct_ratio",
    "uppercase_ratio",
    "digit_ratio",
    "vowel_ratio",
    "burstiness",                # std/mean of sentence lengths in words
    "function_word_ratio",
    "hapax_ratio",               # share of words that appear exactly once
    "char_3gram_entropy",
)


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b else default


def _entropy(counts: dict[str, int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    p = np.fromiter(counts.values(), dtype=np.float64) / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _features_one(text: str) -> tuple[float, ...]:
    n_chars = len(text)
    if n_chars == 0:
        return tuple(0.0 for _ in FEATURE_NAMES)

    words = _WORD_SPLIT.findall(text)
    words_lower = [w.lower() for w in words]
    n_words = len(words)

    sentences = [s for s in _SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        sentences = [text]
    sent_word_counts = [
        len(_WORD_SPLIT.findall(s)) for s in sentences
    ]
    n_sentences = len(sentences)

    # Char-level
    n_punct = sum(1 for c in text if c in _PUNCT)
    n_upper = sum(1 for c in text if c.isupper())
    n_digit = sum(1 for c in text if c.isdigit())
    n_vowel = sum(1 for c in text if c in _VOWELS)

    # Word-level
    word_counts = Counter(words_lower)
    n_hapax = sum(1 for c in word_counts.values() if c == 1)
    n_function = sum(word_counts[w] for w in _FUNCTION_WORDS)
    avg_word_len = (
        np.mean([len(w) for w in words]) if words else 0.0
    )
    avg_sent_len = float(np.mean(sent_word_counts)) if sent_word_counts else 0.0
    sent_burst = (
        float(np.std(sent_word_counts)) /
        max(1.0, float(np.mean(sent_word_counts)))
    ) if sent_word_counts else 0.0

    # Char 3-gram entropy — proxy for "vocabulary spread" on character level.
    # Cheap because we just count, no smoothing.
    if n_chars >= 3:
        trigrams = Counter(text[i:i + 3] for i in range(n_chars - 2))
        c3_ent = _entropy(trigrams)
    else:
        c3_ent = 0.0

    return (
        float(n_chars),
        float(n_words),
        float(n_sentences),
        float(avg_word_len),
        float(avg_sent_len),
        _safe_div(len(set(words_lower)), n_words),
        _safe_div(n_punct, n_chars),
        _safe_div(n_upper, n_chars),
        _safe_div(n_digit, n_chars),
        _safe_div(n_vowel, n_chars),
        float(sent_burst),
        _safe_div(n_function, max(1, n_words)),
        _safe_div(n_hapax, max(1, n_words)),
        float(c3_ent),
    )


def compute_features(texts: list[str]) -> np.ndarray:
    """Compute stylometric features for a list of texts.

    Returns:
        Array of shape ``(len(texts), len(FEATURE_NAMES))``.
    """
    rows = [_features_one(t) for t in texts]
    return np.asarray(rows, dtype=np.float32)
