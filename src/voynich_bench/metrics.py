"""Alphabet-agnostic forensic metrics and Voynich scoring engine."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

CORE_TOLERANCES: dict[str, tuple[Any, ...]] = {
    "h2_cond": ("abs", 0.25),
    "h3_cond": ("abs", 0.25),
    "zipf_alpha": ("abs", 0.20),
    "heaps_beta": ("abs", 0.12),
    "word_len_cv": ("abs", 0.10),
    "pos_rigidity": ("abs", 0.10),
    "adj_exact_rep_pct": ("abs", 0.50),
    "adj_quasi_rep_pct": ("abs", 1.50),
    "line_end_enrichment": ("min", 3.0, 1.0),
    "excess_page_mi": ("abs", 0.12),
}

V2_TOLERANCES: dict[str, tuple[Any, ...]] = {
    **CORE_TOLERANCES,
    "zipf_len_freq_corr": ("abs", 0.15),
    "word_len_skew": ("abs", 0.25),
    "excess_boundary_mi": ("abs", 0.05),
    "line_start_enrichment": ("min", 3.0, 1.0),
}


def _entropy_from_counts(counts: Counter[Any], total: int) -> float:
    if total <= 0:
        return 0.0
    inv = 1.0 / total
    return -sum((c * inv) * math.log2(c * inv) for c in counts.values() if c > 0)


def _char_entropies(words: Sequence[str]) -> tuple[float, float, float]:
    seq = " ".join(words)
    n = len(seq)
    if n == 0:
        return 0.0, 0.0, 0.0

    c1 = Counter(seq)
    h1 = _entropy_from_counts(c1, n)

    if n < 2:
        return h1, 0.0, 0.0

    bigrams = Counter(zip(seq[:-1], seq[1:]))
    n2 = n - 1
    h_bi_joint = _entropy_from_counts(bigrams, n2)
    c1_prev = Counter(seq[:-1])
    h1_prev = _entropy_from_counts(c1_prev, n2)
    h2 = max(0.0, h_bi_joint - h1_prev)

    if n < 3:
        return h1, h2, 0.0

    trigrams = Counter(zip(seq[:-2], seq[1:-1], seq[2:]))
    n3 = n - 2
    h_tri_joint = _entropy_from_counts(trigrams, n3)
    bi_prev = Counter(zip(seq[:-2], seq[1:-1]))
    h_bi_prev = _entropy_from_counts(bi_prev, n3)
    h3 = max(0.0, h_tri_joint - h_bi_prev)

    return h1, h2, h3


def _zipf_alpha(words: Sequence[str]) -> float:
    counts = np.array(sorted(Counter(words).values(), reverse=True), dtype=float)
    v = len(counts)
    if v < 2:
        return 0.0
    ranks = np.arange(1, v + 1, dtype=float)
    lo = 9 if v >= 12 else 0
    hi = min(1000, v)
    slope, _ = np.polyfit(np.log10(ranks[lo:hi]), np.log10(counts[lo:hi]), 1)
    return float(slope)


def _rankdata(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr)
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def _zipf_len_freq_corr(words: Sequence[str]) -> float:
    counts = Counter(words)
    items = [(len(w), cnt) for w, cnt in counts.items() if cnt >= 2]
    if len(items) < 5:
        return 0.0
    lens = np.array([x[0] for x in items], dtype=float)
    freqs = np.array([x[1] for x in items], dtype=float)
    if float(np.std(lens)) == 0.0 or float(np.std(freqs)) == 0.0:
        return 0.0
    rl = _rankdata(lens)
    rf = _rankdata(freqs)
    corr = float(np.corrcoef(rl, rf)[0, 1])
    return 0.0 if math.isnan(corr) else corr


def _heaps_beta(words: Sequence[str], n_checkpoints: int = 20) -> float:
    n = len(words)
    if n < 2:
        return 0.0
    checkpoints = sorted({max(1, int(round(n * k / n_checkpoints))) for k in range(1, n_checkpoints + 1)})
    if len(checkpoints) < 2:
        return 0.0

    seen: set[str] = set()
    ns: list[float] = []
    vs: list[float] = []
    prev = 0
    for cp in checkpoints:
        seen.update(words[prev:cp])
        prev = cp
        ns.append(float(cp))
        vs.append(float(len(seen)))

    beta, _ = np.polyfit(np.log10(ns), np.log10(vs), 1)
    return float(beta)


def _pos_rigidity(words: Sequence[str]) -> float:
    pos_c: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for w in words:
        if not w:
            continue
        if len(w) == 1:
            pos_c[w[0]][0] += 1
        else:
            pos_c[w[0]][0] += 1
            pos_c[w[-1]][2] += 1
            for ch in w[1:-1]:
                pos_c[ch][1] += 1

    tot_chars = sum(s + m + e for s, m, e in pos_c.values())
    if tot_chars == 0:
        return 0.0

    max_ent = math.log2(3.0)
    weighted_ent = 0.0
    for s, m, e in pos_c.values():
        t = s + m + e
        ent = -sum((x / t) * math.log2(x / t) for x in (s, m, e) if x > 0)
        weighted_ent += (t / tot_chars) * (ent / max_ent)
    return float(1.0 - weighted_ent)


def _edit_dist_is_1(w1: str, w2: str) -> bool:
    if w1 == w2:
        return False
    l1, l2 = len(w1), len(w2)
    if abs(l1 - l2) > 1:
        return False
    if l1 == l2:
        diffs = 0
        for a, b in zip(w1, w2):
            if a != b:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    if l1 > l2:
        w1, w2 = w2, w1
        l1, l2 = l2, l1
    i = j = diffs = 0
    while i < l1 and j < l2:
        if w1[i] == w2[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _line_boundary_enrichment(
    words: Sequence[str],
    lines: Sequence[Sequence[str]] | None,
    position: str,
    min_count: int = 50,
) -> float:
    if lines is None:
        lines = [words[i : i + 8] for i in range(0, len(words), 8)]

    bound_counts: Counter[str] = Counter()
    in_counts: Counter[str] = Counter()
    bound_tot = 0
    in_tot = 0

    for ln in lines:
        if not ln:
            continue
        last_idx = len(ln) - 1
        for i, w in enumerate(ln):
            if not w:
                continue
            if position == "end":
                ch = w[-1]
                is_bound = i == last_idx
            else:
                ch = w[0]
                is_bound = i == 0
            if is_bound:
                bound_counts[ch] += 1
                bound_tot += 1
            else:
                in_counts[ch] += 1
                in_tot += 1

    if bound_tot == 0 or in_tot == 0:
        return 1.0

    max_ratio = 0.0
    found = False
    for ch, cnt in bound_counts.items():
        if cnt < min_count:
            continue
        found = True
        p_bound = cnt / bound_tot
        p_in = in_counts[ch] / in_tot if in_counts[ch] > 0 else 0.5 / in_tot
        ratio = p_bound / p_in
        if ratio > max_ratio:
            max_ratio = ratio

    return float(max_ratio) if found else 1.0


def _line_end_enrichment(
    words: Sequence[str],
    lines: Sequence[Sequence[str]] | None = None,
    min_end_count: int = 50,
) -> float:
    return _line_boundary_enrichment(words, lines, position="end", min_count=min_end_count)


def _line_start_enrichment(
    words: Sequence[str],
    lines: Sequence[Sequence[str]] | None = None,
    min_start_count: int = 50,
) -> float:
    return _line_boundary_enrichment(words, lines, position="start", min_count=min_start_count)


def _page_mi(words: Sequence[str], k_pages: int) -> float:
    sz = len(words) // k_pages
    if sz == 0:
        return 0.0
    trimmed = words[: sz * k_pages]
    total = len(trimmed)
    word_tot = Counter(trimmed)
    p_page = 1.0 / k_pages
    mi = 0.0
    for p in range(k_pages):
        chunk = trimmed[p * sz : (p + 1) * sz]
        pc = Counter(chunk)
        for w, cnt in pc.items():
            p_wp = cnt / total
            p_w = word_tot[w] / total
            mi += p_wp * math.log2(p_wp / (p_w * p_page))
    return float(mi)


def _excess_page_mi(
    words: Sequence[str],
    max_words: int = 20000,
    k_pages: int = 50,
    n_shuffles: int = 5,
    seed: int = 42,
) -> float:
    sub = list(words[:max_words])
    if len(sub) < k_pages:
        return 0.0
    mi_real = _page_mi(sub, k_pages)
    rng = np.random.default_rng(seed)
    null_vals: list[float] = []
    shuf = list(sub)
    for _ in range(n_shuffles):
        rng.shuffle(shuf)
        null_vals.append(_page_mi(shuf, k_pages))
    return float(mi_real - float(np.mean(null_vals)))


def _boundary_char_mi(words: Sequence[str]) -> float:
    if len(words) < 2:
        return 0.0
    pairs = Counter((a[-1], b[0]) for a, b in zip(words[:-1], words[1:]) if a and b)
    total = sum(pairs.values())
    if total == 0:
        return 0.0
    end_c: Counter[str] = Counter()
    start_c: Counter[str] = Counter()
    for (e, s), cnt in pairs.items():
        end_c[e] += cnt
        start_c[s] += cnt
    mi = 0.0
    for (e, s), cnt in pairs.items():
        p_es = cnt / total
        mi += p_es * math.log2(p_es / ((end_c[e] / total) * (start_c[s] / total)))
    return float(mi)


def _excess_boundary_mi(
    words: Sequence[str],
    n_shuffles: int = 5,
    seed: int = 42,
) -> float:
    if len(words) < 4:
        return 0.0
    real = _boundary_char_mi(words)
    rng = np.random.default_rng(seed)
    shuf = list(words)
    null_vals: list[float] = []
    for _ in range(n_shuffles):
        rng.shuffle(shuf)
        null_vals.append(_boundary_char_mi(shuf))
    return float(real - float(np.mean(null_vals)))


def compute_all_metrics(
    words: Sequence[str],
    lines: Sequence[Sequence[str]] | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Compute all 16 alphabet-agnostic forensic metrics on a tokenized corpus."""
    word_list = [w for w in words if w]
    if not word_list:
        raise ValueError("Cannot compute metrics on an empty corpus.")

    h1, h2, h3 = _char_entropies(word_list)
    zipf = _zipf_alpha(word_list)
    zipf_len_corr = _zipf_len_freq_corr(word_list)
    heaps = _heaps_beta(word_list, n_checkpoints=20)

    lens = np.array([len(w) for w in word_list], dtype=float)
    len_mean = float(np.mean(lens))
    len_std = float(np.std(lens))
    len_cv = float(len_std / len_mean) if len_mean > 0 else 0.0
    len_skew = float(np.mean(((lens - len_mean) / len_std) ** 3)) if len_std > 0 else 0.0

    rigidity = _pos_rigidity(word_list)

    n_pairs = max(len(word_list) - 1, 1)
    exact_cnt = sum(1 for a, b in zip(word_list[:-1], word_list[1:]) if a == b)
    quasi_cnt = sum(1 for a, b in zip(word_list[:-1], word_list[1:]) if _edit_dist_is_1(a, b))
    adj_exact_pct = float(exact_cnt / n_pairs * 100.0)
    adj_quasi_pct = float(quasi_cnt / n_pairs * 100.0)

    line_enr = _line_end_enrichment(word_list, lines=lines, min_end_count=50)
    line_start_enr = _line_start_enrichment(word_list, lines=lines, min_start_count=50)
    ex_mi = _excess_page_mi(word_list, max_words=20000, k_pages=50, n_shuffles=5, seed=seed)
    ex_bound_mi = _excess_boundary_mi(word_list, n_shuffles=5, seed=seed)

    return {
        "h1_char": h1,
        "h2_cond": h2,
        "h3_cond": h3,
        "zipf_alpha": zipf,
        "zipf_len_freq_corr": zipf_len_corr,
        "heaps_beta": heaps,
        "word_len_mean": len_mean,
        "word_len_cv": len_cv,
        "word_len_skew": len_skew,
        "pos_rigidity": rigidity,
        "adj_exact_rep_pct": adj_exact_pct,
        "adj_quasi_rep_pct": adj_quasi_pct,
        "line_end_enrichment": line_enr,
        "line_start_enrichment": line_start_enr,
        "excess_page_mi": ex_mi,
        "excess_boundary_mi": ex_bound_mi,
    }


def score_against_voynich(
    candidate_metrics: dict[str, float],
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Score a candidate corpus against Voynich across the selected constraint suite."""
    active_tolerances = CORE_TOLERANCES if tolerances is None else tolerances
    tests: dict[str, dict[str, Any]] = {}
    sq_dists: list[float] = []
    passed_count = 0

    for key, spec in active_tolerances.items():
        cand_val = float(candidate_metrics[key])
        voy_val = float(voynich_metrics[key])
        diff = cand_val - voy_val

        if spec[0] == "abs":
            tol = float(spec[1])
            passed = abs(diff) <= tol
            norm_dist = abs(diff) / tol
            rule = f"±{tol}"
        elif spec[0] == "min":
            threshold = float(spec[1])
            scale = float(spec[2])
            passed = cand_val >= threshold
            norm_dist = 0.0 if passed else (threshold - cand_val) / scale
            rule = f">={threshold}"
        else:
            raise ValueError(f"Unsupported tolerance spec: {spec}")

        if passed:
            passed_count += 1
        sq_dists.append(norm_dist * norm_dist)

        tests[key] = {
            "candidate": cand_val,
            "voynich": voy_val,
            "diff": diff,
            "rule": rule,
            "passed": passed,
            "norm_distance": float(norm_dist),
        }

    total_tests = len(active_tolerances)
    survival_score = float(100.0 * passed_count / total_tests)
    z_distance = float(math.sqrt(sum(sq_dists) / total_tests))

    return {
        "tests": tests,
        "passed_count": passed_count,
        "total_tests": total_tests,
        "survival_score": survival_score,
        "z_distance": z_distance,
    }
