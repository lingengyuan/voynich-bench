"""Currier A/B dialect and Davis (2020) Scribes 1-5 stratification analysis."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from voynich_bench.metrics import compute_all_metrics

SECTION_NAMES: dict[str, str] = {
    "H": "Herbal",
    "B": "Biological",
    "S": "Stars / Recipes",
    "P": "Pharmaceutical",
    "Z": "Zodiac",
    "A": "Astronomical",
    "C": "Cosmological",
    "T": "Text-only",
}


def _js_divergence_bits(words_a: Sequence[str], words_b: Sequence[str]) -> float:
    """Jensen-Shannon divergence (base-2 bits) between two token distributions."""
    ca = Counter(words_a)
    cb = Counter(words_b)
    na = sum(ca.values())
    nb = sum(cb.values())
    if na == 0 or nb == 0:
        return 0.0
    vocab = set(ca) | set(cb)
    js = 0.0
    for w in vocab:
        pa = ca[w] / na
        pb = cb[w] / nb
        m = 0.5 * (pa + pb)
        if pa > 0.0:
            js += 0.5 * pa * math.log2(pa / m)
        if pb > 0.0:
            js += 0.5 * pb * math.log2(pb / m)
    return float(js)


def _unsupervised_currier_svd_accuracy(
    folios: Mapping[str, Sequence[str]],
    folio_meta: Mapping[str, Mapping[str, str]],
    min_tokens: int = 60,
) -> dict[str, Any]:
    """Classify Currier A/B folios by the sign of the first TF-IDF SVD component."""
    fids: list[str] = []
    labels: list[str] = []
    doc_counts: list[Counter[str]] = []

    for fid, words in folios.items():
        lang = folio_meta.get(fid, {}).get("L", "")
        if lang not in ("A", "B") or len(words) < min_tokens:
            continue
        fids.append(fid)
        labels.append(lang)
        doc_counts.append(Counter(words))

    n_docs = len(fids)
    if n_docs < 2:
        return {"n_folios": n_docs, "correct": 0, "accuracy": 0.0, "min_tokens": min_tokens}

    df: Counter[str] = Counter()
    for c in doc_counts:
        for w in c:
            df[w] += 1
    vocab = sorted(w for w, cnt in df.items() if cnt >= 2)
    if not vocab:
        return {"n_folios": n_docs, "correct": 0, "accuracy": 0.0, "min_tokens": min_tokens}

    w2i = {w: i for i, w in enumerate(vocab)}
    mat = np.zeros((n_docs, len(vocab)), dtype=float)
    for row, c in enumerate(doc_counts):
        tot = float(sum(c.values()))
        for w, cnt in c.items():
            idx = w2i.get(w)
            if idx is not None:
                idf = math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0
                mat[row, idx] = (cnt / tot) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    mat /= norms
    mat -= mat.mean(axis=0, keepdims=True)

    u, _, _ = np.linalg.svd(mat, full_matrices=False)
    pc1 = u[:, 0]

    acc_pos = sum(1 for val, lbl in zip(pc1, labels) if (val >= 0.0 and lbl == "A") or (val < 0.0 and lbl == "B"))
    acc_neg = n_docs - acc_pos
    correct = max(acc_pos, acc_neg)
    return {
        "n_folios": n_docs,
        "correct": int(correct),
        "accuracy": float(correct / n_docs),
        "min_tokens": min_tokens,
    }


def _collect_group(
    parsed: Mapping[str, Any],
    meta_key: str,
    target_value: str,
) -> tuple[list[str], list[str], list[list[str]], Counter[str], Counter[str]]:
    folios: Mapping[str, list[str]] = parsed["folios"]
    folio_lines: Mapping[str, list[list[str]]] = parsed.get("folio_lines", {})
    folio_meta: Mapping[str, dict[str, str]] = parsed["folio_meta"]

    fids: list[str] = []
    words: list[str] = []
    lines: list[list[str]] = []
    currier_dist: Counter[str] = Counter()
    section_dist: Counter[str] = Counter()

    for fid, fwords in folios.items():
        meta = folio_meta.get(fid, {})
        if meta.get(meta_key) != target_value:
            continue
        fids.append(fid)
        words.extend(fwords)
        if fid in folio_lines:
            lines.extend(folio_lines[fid])
        currier_dist[meta.get("L", "?")] += 1
        section_dist[meta.get("I", "?")] += 1

    return fids, words, lines, currier_dist, section_dist


def compute_stratification(parsed: Mapping[str, Any], seed: int = 42) -> dict[str, Any]:
    """Compute Currier A/B, Davis (2020) Scribes 1-5, and thematic section breakdowns."""
    currier_dialects: dict[str, Any] = {}
    dialect_words: dict[str, list[str]] = {}

    for dialect in ("A", "B"):
        fids, words, lines, _, sec_dist = _collect_group(parsed, "L", dialect)
        if not words:
            continue
        dialect_words[dialect] = words
        currier_dialects[dialect] = {
            "folio_count": len(fids),
            "tokens": len(words),
            "types": len(set(words)),
            "sections": dict(sec_dist.most_common()),
            "metrics": compute_all_metrics(words, lines=lines or None, seed=seed),
        }

    words_a = dialect_words.get("A", [])
    words_b = dialect_words.get("B", [])
    set_a, set_b = set(words_a), set(words_b)
    union = set_a | set_b
    currier_divergence = {
        "jensen_shannon_bits": _js_divergence_bits(words_a, words_b),
        "vocab_jaccard": float(len(set_a & set_b) / len(union)) if union else 0.0,
        "shared_types": len(set_a & set_b),
        "unsupervised_svd": _unsupervised_currier_svd_accuracy(
            parsed["folios"], parsed["folio_meta"], min_tokens=60
        ),
    }

    scribes: dict[str, Any] = {}
    for scribe_id in ("1", "2", "3", "4", "5"):
        fids, words, lines, currier_dist, sec_dist = _collect_group(parsed, "H", scribe_id)
        if not words:
            continue
        scribes[f"scribe_{scribe_id}"] = {
            "hand_id": scribe_id,
            "folio_count": len(fids),
            "tokens": len(words),
            "types": len(set(words)),
            "currier_folios": dict(currier_dist.most_common()),
            "sections": dict(sec_dist.most_common()),
            "metrics": compute_all_metrics(words, lines=lines or None, seed=seed),
        }

    sections: dict[str, Any] = {}
    for sec_code, sec_label in SECTION_NAMES.items():
        fids, words, lines, currier_dist, _ = _collect_group(parsed, "I", sec_code)
        if not words:
            continue
        sections[sec_code] = {
            "label": sec_label,
            "folio_count": len(fids),
            "tokens": len(words),
            "types": len(set(words)),
            "currier_folios": dict(currier_dist.most_common()),
            "metrics": compute_all_metrics(words, lines=lines or None, seed=seed),
        }

    return {
        "currier_dialects": currier_dialects,
        "currier_divergence": currier_divergence,
        "scribes": scribes,
        "sections": sections,
    }
