from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, List


_WORD_RE = re.compile(r"\b[\w'-]+\b", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def tokenize_simple(text: str) -> List[str]:
    return _WORD_RE.findall(normalize_text(text))


def jaccard_overlap(a: str, b: str) -> float:
    ta = set(tokenize_simple(a))
    tb = set(tokenize_simple(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def exact_match(a: str, b: str) -> bool:
    return normalize_text(a) == normalize_text(b)


def top_keywords(texts: Iterable[str], k: int = 10) -> List[str]:
    counts = Counter()
    for text in texts:
        for tok in tokenize_simple(text):
            if len(tok) <= 2:
                continue
            counts[tok] += 1
    return [w for w, _ in counts.most_common(k)]


def truncate_text(text: str, max_chars: int = 300) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."