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


def _entropy_from_array(counts: np.ndarray, total: int) -> float:
    if total <= 0:
        return 0.0
    nz = counts[counts > 0].astype(np.float64)
    if nz.size == 0:
        return 0.0
    p = nz / float(total)
    return float(-np.sum(p * np.log2(p)))


def _char_entropies(words: Sequence[str]) -> tuple[float, float, float]:
    seq = " ".join(words)
    n = len(seq)
    if n == 0:
        return 0.0, 0.0, 0.0

    if seq.isascii():
        arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
        present = np.zeros(128, dtype=np.int32)
        present[arr] = 1
        lut = np.cumsum(present) - 1
        k = int(present.sum())
        inv = lut[arr].astype(np.int64)
    else:
        raw = np.frombuffer(seq.encode("utf-32-le"), dtype=np.uint32)
        uniq, inv = np.unique(raw, return_inverse=True)
        k = int(len(uniq))
        inv = inv.astype(np.int64)

    h1 = _entropy_from_array(np.bincount(inv, minlength=k), n)
    if n < 2:
        return h1, 0.0, 0.0

    n2 = n - 1
    bi = inv[:-1] * k + inv[1:]
    if k * k <= 200_000:
        h_bi_joint = _entropy_from_array(np.bincount(bi, minlength=k * k), n2)
    else:
        _, c_bi = np.unique(bi, return_counts=True)
        h_bi_joint = _entropy_from_array(c_bi, n2)
    h1_prev = _entropy_from_array(np.bincount(inv[:-1], minlength=k), n2)
    h2 = max(0.0, h_bi_joint - h1_prev)

    if n < 3:
        return h1, h2, 0.0

    n3 = n - 2
    tri = bi[:-1] * k + inv[2:]
    if k * k * k <= 500_000:
        h_tri_joint = _entropy_from_array(np.bincount(tri, minlength=k * k * k), n3)
        h_bi_prev = _entropy_from_array(np.bincount(bi[:-1], minlength=k * k), n3)
    else:
        _, c_tri = np.unique(tri, return_counts=True)
        h_tri_joint = _entropy_from_array(c_tri, n3)
        _, c_bip = np.unique(bi[:-1], return_counts=True)
        h_bi_prev = _entropy_from_array(c_bip, n3)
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


def _mi_from_int_pairs(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> float:
    """Compute plug-in mutual information (bits) for integer-encoded pair arrays."""
    n = int(a.size)
    if n == 0 or na <= 0 or nb <= 0:
        return 0.0
    if na * nb <= 250_000:
        counts = np.bincount(a.astype(np.int64) * nb + b.astype(np.int64), minlength=na * nb).reshape(na, nb)
        ca = counts.sum(axis=1)
        cb = counts.sum(axis=0)
        ii, jj = np.nonzero(counts)
        cij = counts[ii, jj].astype(np.float64)
        denom = ca[ii].astype(np.float64) * cb[jj].astype(np.float64)
        return float(np.sum(cij * np.log2((cij * float(n)) / denom)) / float(n))
    ca = np.bincount(a, minlength=na).astype(np.float64)
    cb = np.bincount(b, minlength=nb).astype(np.float64)
    keys = a.astype(np.int64) * nb + b.astype(np.int64)
    uk, cnts = np.unique(keys, return_counts=True)
    ua = uk // nb
    ub = uk % nb
    cij = cnts.astype(np.float64)
    return float(np.sum(cij * np.log2((cij * float(n)) / (ca[ua] * cb[ub]))) / float(n))


def _encode_word_ids(words: Sequence[str]) -> tuple[np.ndarray, int]:
    vocab: dict[str, int] = {}
    ids = np.empty(len(words), dtype=np.int32)
    for idx, w in enumerate(words):
        wid = vocab.get(w)
        if wid is None:
            wid = len(vocab)
            vocab[w] = wid
        ids[idx] = wid
    return ids, len(vocab)


def _encode_boundary_chars(words: Sequence[str]) -> tuple[np.ndarray, np.ndarray, int]:
    chars = sorted({c for w in words if w for c in (w[0], w[-1])})
    c2i = {c: i for i, c in enumerate(chars)}
    n = len(words)
    ends = np.full(n, -1, dtype=np.int32)
    starts = np.full(n, -1, dtype=np.int32)
    for i, w in enumerate(words):
        if w:
            ends[i] = c2i[w[-1]]
            starts[i] = c2i[w[0]]
    return ends, starts, len(chars)


def _page_mi_from_ids(
    ids: np.ndarray,
    word_tot: np.ndarray,
    vocab_size: int,
    sz: int,
    k_pages: int,
    page_ids: np.ndarray | None = None,
) -> float:
    total = float(sz * k_pages)
    if total <= 0 or vocab_size <= 0:
        return 0.0
    if page_ids is None:
        page_ids = np.repeat(np.arange(k_pages, dtype=np.int32), sz)
    if k_pages * vocab_size <= 2_000_000:
        joint = np.bincount(page_ids * vocab_size + ids, minlength=k_pages * vocab_size)
        nz = np.nonzero(joint)[0]
        c = joint[nz].astype(np.float64)
        w_idx = nz % vocab_size
    else:
        keys = page_ids.astype(np.int64) * vocab_size + ids.astype(np.int64)
        uk, cnts = np.unique(keys, return_counts=True)
        c = cnts.astype(np.float64)
        w_idx = uk % vocab_size
    return float(np.sum(c * np.log2((c * float(k_pages)) / word_tot[w_idx])) / total)


def _folio_mi_from_ids(
    word_ids: np.ndarray,
    folio_ids: np.ndarray,
    vocab_size: int,
    n_folios: int,
    word_tot: np.ndarray | None = None,
    folio_tot: np.ndarray | None = None,
) -> float:
    total = float(len(word_ids))
    if total <= 0 or vocab_size <= 0 or n_folios <= 0:
        return 0.0
    if word_tot is None:
        word_tot = np.bincount(word_ids, minlength=vocab_size).astype(np.float64)
    if folio_tot is None:
        folio_tot = np.bincount(folio_ids, minlength=n_folios).astype(np.float64)
    keys = folio_ids.astype(np.int64) * vocab_size + word_ids.astype(np.int64)
    uk, cnts = np.unique(keys, return_counts=True)
    uf = uk // vocab_size
    uw = uk % vocab_size
    c = cnts.astype(np.float64)
    return float(np.sum(c * np.log2((c * total) / (word_tot[uw] * folio_tot[uf]))) / total)


def _page_mi(words: Sequence[str], k_pages: int) -> float:
    sz = len(words) // k_pages
    if sz == 0:
        return 0.0
    trimmed = words[: sz * k_pages]
    ids, vocab_size = _encode_word_ids(trimmed)
    word_tot = np.bincount(ids, minlength=vocab_size).astype(np.float64)
    return _page_mi_from_ids(ids, word_tot, vocab_size, sz, k_pages)


def _excess_page_mi(
    words: Sequence[str],
    max_words: int = 20000,
    k_pages: int = 50,
    n_shuffles: int = 5,
    seed: int = 42,
) -> float:
    sub = words[:max_words]
    sz = len(sub) // k_pages
    if sz == 0:
        return 0.0
    ids, vocab_size = _encode_word_ids(sub)
    trimmed_len = sz * k_pages
    word_tot = np.bincount(ids[:trimmed_len], minlength=vocab_size).astype(np.float64)
    page_ids = np.repeat(np.arange(k_pages, dtype=np.int32), sz)
    mi_real = _page_mi_from_ids(ids[:trimmed_len], word_tot, vocab_size, sz, k_pages, page_ids=page_ids)
    rng = np.random.default_rng(seed)
    shuf = ids.copy()
    null_vals: list[float] = []
    full_eq = trimmed_len == len(ids)
    for _ in range(n_shuffles):
        rng.shuffle(shuf)
        if full_eq:
            null_vals.append(_page_mi_from_ids(shuf, word_tot, vocab_size, sz, k_pages, page_ids=page_ids))
        else:
            t_shuf = shuf[:trimmed_len]
            wt = np.bincount(t_shuf, minlength=vocab_size).astype(np.float64)
            null_vals.append(_page_mi_from_ids(t_shuf, wt, vocab_size, sz, k_pages, page_ids=page_ids))
    return float(mi_real - float(np.mean(null_vals)))


def _boundary_char_mi(words: Sequence[str]) -> float:
    if len(words) < 2:
        return 0.0
    ends, starts, k = _encode_boundary_chars(words)
    if k == 0:
        return 0.0
    a = ends[:-1]
    b = starts[1:]
    valid = (a >= 0) & (b >= 0)
    if not np.all(valid):
        a = a[valid]
        b = b[valid]
    return _mi_from_int_pairs(a, b, k, k)


def _excess_boundary_mi(
    words: Sequence[str],
    n_shuffles: int = 5,
    seed: int = 42,
) -> float:
    if len(words) < 4:
        return 0.0
    ends, starts, k = _encode_boundary_chars(words)
    if k == 0:
        return 0.0
    valid_all = (ends >= 0) & (starts >= 0)
    has_empty = not bool(np.all(valid_all))

    def _calc(e_arr: np.ndarray, s_arr: np.ndarray) -> float:
        a = e_arr[:-1]
        b = s_arr[1:]
        if has_empty:
            mask = (a >= 0) & (b >= 0)
            a = a[mask]
            b = b[mask]
        return _mi_from_int_pairs(a, b, k, k)

    real = _calc(ends, starts)
    rng = np.random.default_rng(seed)
    perm = np.arange(len(words), dtype=np.int32)
    null_vals: list[float] = []
    for _ in range(n_shuffles):
        rng.shuffle(perm)
        null_vals.append(_calc(ends[perm], starts[perm]))
    return float(real - float(np.mean(null_vals)))


def compute_all_metrics(
    words: Sequence[str],
    lines: Sequence[Sequence[str]] | None = None,
    seed: int = 42,
    skip_page_mi: bool = False,
) -> dict[str, float]:
    """Compute all 16 alphabet-agnostic forensic metrics on a tokenized corpus."""
    word_list = [w for w in words if w]
    if not word_list:
        raise ValueError("Cannot compute metrics on an empty corpus.")

    h1, h2, h3 = _char_entropies(word_list)
    zipf = 0.0 if skip_page_mi else _zipf_alpha(word_list)
    zipf_len_corr = _zipf_len_freq_corr(word_list)
    heaps = 0.0 if skip_page_mi else _heaps_beta(word_list, n_checkpoints=20)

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
    ex_mi = 0.0 if skip_page_mi else _excess_page_mi(word_list, max_words=20000, k_pages=50, n_shuffles=5, seed=seed)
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
