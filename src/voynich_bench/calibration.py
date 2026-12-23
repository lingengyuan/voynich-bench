"""Empirical calibration (quire jackknife, block bootstrap, half-sampling, hierarchical permutation tests) and EVA sensitivity."""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np

from voynich_bench.metrics import (
    V2_TOLERANCES,
    _encode_boundary_chars,
    _encode_word_ids,
    _folio_mi_from_ids,
    _mi_from_int_pairs,
    _page_mi_from_ids,
    compute_all_metrics,
    score_against_voynich,
)
from voynich_bench.parser import collapse_eva_digraphs, collapse_eva_lines

_ORDER_INVARIANT_METRICS = (
    "h1_char",
    "h2_cond",
    "h3_cond",
    "zipf_len_freq_corr",
    "word_len_mean",
    "word_len_cv",
    "word_len_skew",
    "pos_rigidity",
    "adj_exact_rep_pct",
    "adj_quasi_rep_pct",
    "line_end_enrichment",
    "line_start_enrichment",
    "excess_boundary_mi",
)

_PERM_CHUNK_SIZE = 500
_RESAMPLE_CHUNK_SIZE = 25

# Worker-local read-only state initialized once per worker process
_WORKER_STATE: dict[str, Any] = {}


def _set_single_thread_blas() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _init_worker(state: dict[str, Any]) -> None:
    _set_single_thread_blas()
    _WORKER_STATE.clear()
    _WORKER_STATE.update(state)


def _child_uint32_seeds(seed: int, n: int, salt: int = 0) -> list[int]:
    ss = np.random.SeedSequence([int(seed), int(salt)])
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in ss.spawn(n)]


def _summarize_resamples(
    samples: Mapping[str, Sequence[float]],
    full_metrics: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        ci95_lo, ci95_hi = (float(x) for x in np.percentile(arr, [2.5, 97.5]))
        ci99_lo, ci99_hi = (float(x) for x in np.percentile(arr, [0.5, 99.5]))
        full_val = float(full_metrics[k])
        bias = mean - full_val
        in_ci95 = bool(ci95_lo <= full_val <= ci95_hi)

        # Split-half convergence diagnostic (first 50% vs second 50% of replicates)
        drift_pct = 0.0
        width = ci95_hi - ci95_lo
        if len(arr) >= 20 and width > 0.0:
            mid = len(arr) // 2
            lo1, hi1 = np.percentile(arr[:mid], [2.5, 97.5])
            lo2, hi2 = np.percentile(arr[mid : 2 * mid], [2.5, 97.5])
            drift_pct = float(max(abs(lo1 - lo2), abs(hi1 - hi2)) / width * 100.0)

        out[k] = {
            "mean": mean,
            "std": std,
            "bias_vs_full": float(bias),
            "full_in_ci95": in_ci95,
            "ci95_low": ci95_lo,
            "ci95_high": ci95_hi,
            "ci99_low": ci99_lo,
            "ci99_high": ci99_hi,
            "split_half_ci95_drift_pct": round(drift_pct, 3),
        }
    return out


def _perm_summary(observed: float, nulls: np.ndarray) -> dict[str, float]:
    n_perm = int(len(nulls))
    null_mean = float(nulls.mean()) if n_perm > 0 else 0.0
    null_std = float(nulls.std(ddof=1)) if n_perm > 1 else 0.0
    excess = float(observed - null_mean)
    z_score = float(excess / null_std) if null_std > 0.0 else 0.0
    exceed = int(np.sum(nulls >= observed))
    p_value = float((exceed + 1) / (n_perm + 1))
    return {
        "observed_raw_mi": float(observed),
        "null_mean": null_mean,
        "null_std": null_std,
        "excess_mi": excess,
        "z_score": z_score,
        "exceed_count": exceed,
        "p_value": p_value,
        "n_permutations": n_perm,
    }


def _run_page_mi_perm_chunk(args: tuple[int, int]) -> np.ndarray:
    chunk_len, chunk_seed = args
    st = _WORKER_STATE
    ids: np.ndarray = st["ids"]
    word_tot: np.ndarray = st["word_tot"]
    vocab_size: int = st["vocab_size"]
    sz: int = st["sz"]
    k_pages: int = st["k_pages"]
    page_ids: np.ndarray = st["page_ids"]
    trimmed_len = sz * k_pages
    full_eq = trimmed_len == len(ids)

    rng = np.random.default_rng(chunk_seed)
    shuf = ids.copy()
    out = np.empty(chunk_len, dtype=np.float64)
    for i in range(chunk_len):
        rng.shuffle(shuf)
        if full_eq:
            out[i] = _page_mi_from_ids(shuf, word_tot, vocab_size, sz, k_pages, page_ids=page_ids)
        else:
            t_shuf = shuf[:trimmed_len]
            wt = np.bincount(t_shuf, minlength=vocab_size).astype(np.float64)
            out[i] = _page_mi_from_ids(t_shuf, wt, vocab_size, sz, k_pages, page_ids=page_ids)
    return out


def _run_boundary_mi_perm_chunk(args: tuple[int, int, str]) -> np.ndarray:
    chunk_len, chunk_seed, mode = args
    st = _WORKER_STATE
    ends: np.ndarray = st["ends"]
    starts: np.ndarray = st["starts"]
    k: int = st["k"]
    n = len(ends)
    rng = np.random.default_rng(chunk_seed)
    out = np.empty(chunk_len, dtype=np.float64)

    if mode == "within_line_only":
        ln_ends: list[np.ndarray] = st["ln_ends"]
        ln_starts: list[np.ndarray] = st["ln_starts"]
        total_pairs = sum(len(ea) - 1 for ea in ln_ends)
        a_buf = np.empty(total_pairs, dtype=np.int32)
        b_buf = np.empty(total_pairs, dtype=np.int32)
        for it in range(chunk_len):
            pos = 0
            for ea, sa in zip(ln_ends, ln_starts):
                m = len(ea)
                perm = rng.permutation(m)
                step = m - 1
                a_buf[pos : pos + step] = ea[perm[:-1]]
                b_buf[pos : pos + step] = sa[perm[1:]]
                pos += step
            out[it] = _mi_from_int_pairs(a_buf, b_buf, k, k)
        return out

    base_idx = np.arange(n, dtype=np.int32)
    if mode == "global":
        p = base_idx.copy()
        for it in range(chunk_len):
            rng.shuffle(p)
            out[it] = _mi_from_int_pairs(ends[p[:-1]], starts[p[1:]], k, k)
    elif mode == "within_currier":
        groups: list[np.ndarray] = st["currier_groups"]
        for it in range(chunk_len):
            p = base_idx.copy()
            for grp in groups:
                sh = grp.copy()
                rng.shuffle(sh)
                p[grp] = sh
            out[it] = _mi_from_int_pairs(ends[p[:-1]], starts[p[1:]], k, k)
    elif mode == "within_folio":
        slices: list[tuple[int, int]] = st["folio_slices"]
        for it in range(chunk_len):
            p = base_idx.copy()
            for lo, hi in slices:
                if hi - lo > 1:
                    rng.shuffle(p[lo:hi])
            out[it] = _mi_from_int_pairs(ends[p[:-1]], starts[p[1:]], k, k)
    elif mode == "within_line":
        slices = st["line_slices"]
        for it in range(chunk_len):
            p = base_idx.copy()
            for lo, hi in slices:
                if hi - lo > 1:
                    rng.shuffle(p[lo:hi])
            out[it] = _mi_from_int_pairs(ends[p[:-1]], starts[p[1:]], k, k)
    else:
        raise ValueError(f"Unsupported boundary permutation mode: {mode}")
    return out


def _run_folio_mi_perm_chunk(args: tuple[int, int, str]) -> np.ndarray:
    chunk_len, chunk_seed, mode = args
    st = _WORKER_STATE
    wids: np.ndarray = st["all_wids"]
    fids: np.ndarray = st["all_fids"]
    vocab_size: int = st["V_all"]
    n_folios: int = st["n_folios"]
    word_tot: np.ndarray = st["word_tot_all"]
    folio_tot: np.ndarray = st["folio_tot_all"]
    rng = np.random.default_rng(chunk_seed)
    out = np.empty(chunk_len, dtype=np.float64)

    if mode == "global":
        w = wids.copy()
        for it in range(chunk_len):
            rng.shuffle(w)
            out[it] = _folio_mi_from_ids(w, fids, vocab_size, n_folios, word_tot=word_tot, folio_tot=folio_tot)
    elif mode == "within_currier":
        groups: list[np.ndarray] = st["currier_groups"]
        for it in range(chunk_len):
            w = wids.copy()
            for grp in groups:
                sub = w[grp]
                rng.shuffle(sub)
                w[grp] = sub
            out[it] = _folio_mi_from_ids(w, fids, vocab_size, n_folios, word_tot=word_tot, folio_tot=folio_tot)
    elif mode == "within_section":
        groups = st["section_groups"]
        for it in range(chunk_len):
            w = wids.copy()
            for grp in groups:
                sub = w[grp]
                rng.shuffle(sub)
                w[grp] = sub
            out[it] = _folio_mi_from_ids(w, fids, vocab_size, n_folios, word_tot=word_tot, folio_tot=folio_tot)
    else:
        raise ValueError(f"Unsupported folio MI permutation mode: {mode}")
    return out


def _run_resample_chunk(args: tuple[str, list[int]]) -> list[dict[str, float]]:
    mode, rep_seeds = args
    st = _WORKER_STATE
    folios: dict[str, list[str]] = st["folios"]
    folio_lines: dict[str, list[list[str]]] = st["folio_lines"]
    ordered_fids: list[str] = st["ordered_fids"]
    quire_keys: list[str] = st["quire_keys"]
    quires_map: dict[str, list[str]] = st["quires_map"]
    n_f = len(ordered_fids)
    n_q = len(quire_keys)

    results: list[dict[str, float]] = []
    for rep_seed in rep_seeds:
        rng = np.random.default_rng(rep_seed)
        if mode == "folio_bootstrap":
            chosen = rng.integers(0, n_f, size=n_f)
            sel_fids = [ordered_fids[int(idx)] for idx in chosen]
        elif mode == "folio_half":
            m = max(1, n_f // 2)
            chosen = rng.choice(n_f, size=m, replace=False)
            sel_fids = [ordered_fids[int(idx)] for idx in chosen]
        elif mode == "quire_half":
            mq = max(1, n_q // 2)
            chosen_q = rng.choice(n_q, size=mq, replace=False)
            sel_fids = [fid for qi in chosen_q for fid in quires_map[quire_keys[int(qi)]]]
        else:
            raise ValueError(f"Unsupported resample mode: {mode}")

        b_words: list[str] = []
        b_lines: list[list[str]] = []
        for fid in sel_fids:
            b_words.extend(folios[fid])
            b_lines.extend(folio_lines.get(fid, []))

        bm = compute_all_metrics(b_words, lines=b_lines or None, seed=int(rep_seed), skip_page_mi=True)
        results.append({k: float(bm[k]) for k in _ORDER_INVARIANT_METRICS})
    return results


def _execute_chunks(
    fn: Any,
    tasks: Sequence[Any],
    state: dict[str, Any],
    workers: int,
) -> list[Any]:
    w = max(1, int(workers))
    if w == 1 or len(tasks) <= 1:
        _init_worker(state)
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=w, initializer=_init_worker, initargs=(state,)) as pool:
        return list(pool.map(fn, tasks))


def _make_perm_chunks(n_permutations: int, seed: int, salt: int) -> list[tuple[int, int]]:
    n_p = max(0, int(n_permutations))
    if n_p == 0:
        return []
    lengths: list[int] = []
    rem = n_p
    while rem > 0:
        c = min(_PERM_CHUNK_SIZE, rem)
        lengths.append(c)
        rem -= c
    seeds = _child_uint32_seeds(seed, len(lengths), salt=salt)
    return list(zip(lengths, seeds))


def _permutation_test_page_mi(
    words: Sequence[str],
    max_words: int = 20000,
    k_pages: int = 50,
    n_permutations: int = 50,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, float]:
    sub = words[:max_words]
    sz = len(sub) // k_pages
    if sz == 0:
        return _perm_summary(0.0, np.zeros(n_permutations, dtype=np.float64))
    ids, vocab_size = _encode_word_ids(sub)
    trimmed_len = sz * k_pages
    word_tot = np.bincount(ids[:trimmed_len], minlength=vocab_size).astype(np.float64)
    page_ids = np.repeat(np.arange(k_pages, dtype=np.int32), sz)
    observed = _page_mi_from_ids(ids[:trimmed_len], word_tot, vocab_size, sz, k_pages, page_ids=page_ids)

    state = {
        "ids": ids,
        "word_tot": word_tot,
        "vocab_size": vocab_size,
        "sz": sz,
        "k_pages": k_pages,
        "page_ids": page_ids,
    }
    tasks = _make_perm_chunks(n_permutations, seed=seed, salt=101)
    chunks = _execute_chunks(_run_page_mi_perm_chunk, tasks, state, workers=workers)
    nulls = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    return _perm_summary(observed, nulls)


def _permutation_test_boundary_mi(
    words: Sequence[str],
    n_permutations: int = 50,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, float]:
    word_list = [w for w in words if w]
    ends, starts, k = _encode_boundary_chars(word_list)
    observed = _mi_from_int_pairs(ends[:-1], starts[1:], k, k) if len(word_list) >= 2 and k > 0 else 0.0
    state = {"ends": ends, "starts": starts, "k": k}
    base_chunks = _make_perm_chunks(n_permutations, seed=seed, salt=202)
    tasks = [(clen, cseed, "global") for clen, cseed in base_chunks]
    chunks = _execute_chunks(_run_boundary_mi_perm_chunk, tasks, state, workers=workers)
    nulls = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    return _perm_summary(observed, nulls)


def _run_hierarchical_permutations(
    parsed: Mapping[str, Any],
    ordered_fids: Sequence[str],
    n_permutations: int,
    seed: int,
    workers: int,
) -> dict[str, dict[str, float]]:
    folios: Mapping[str, list[str]] = parsed["folios"]
    folio_meta: Mapping[str, dict[str, str]] = parsed["folio_meta"]
    lines: Sequence[Sequence[str]] = parsed["lines"]
    word_list = [w for w in parsed["words"] if w]

    ends, starts, k = _encode_boundary_chars(word_list)
    obs_bmi_all = _mi_from_int_pairs(ends[:-1], starts[1:], k, k) if len(word_list) >= 2 and k > 0 else 0.0

    # Build character index map for within-line-only pairs
    chars = sorted({c for w in word_list for c in (w[0], w[-1])})
    c2i = {c: i for i, c in enumerate(chars)}
    ln_ends = [np.array([c2i[w[-1]] for w in ln if w], dtype=np.int32) for ln in lines if len([w for w in ln if w]) >= 2]
    ln_starts = [np.array([c2i[w[0]] for w in ln if w], dtype=np.int32) for ln in lines if len([w for w in ln if w]) >= 2]
    wl_a = np.concatenate([ea[:-1] for ea in ln_ends]) if ln_ends else np.empty(0, dtype=np.int32)
    wl_b = np.concatenate([sa[1:] for sa in ln_starts]) if ln_starts else np.empty(0, dtype=np.int32)
    obs_wl_only = _mi_from_int_pairs(wl_a, wl_b, k, k)

    folio_slices: list[tuple[int, int]] = []
    currier_map: dict[str, list[int]] = {}
    section_map: dict[str, list[int]] = {}
    all_fids = np.empty(len(word_list), dtype=np.int32)
    pos = 0
    for fi, fid in enumerate(ordered_fids):
        n_w = len([w for w in folios[fid] if w])
        folio_slices.append((pos, pos + n_w))
        all_fids[pos : pos + n_w] = fi
        meta = folio_meta.get(fid, {})
        currier_map.setdefault(meta.get("L", "?"), []).extend(range(pos, pos + n_w))
        section_map.setdefault(meta.get("I", "?"), []).extend(range(pos, pos + n_w))
        pos += n_w

    currier_groups = [np.array(idxs, dtype=np.int32) for idxs in currier_map.values()]
    section_groups = [np.array(idxs, dtype=np.int32) for idxs in section_map.values()]

    line_slices: list[tuple[int, int]] = []
    pos = 0
    for ln in lines:
        n_w = len([w for w in ln if w])
        line_slices.append((pos, pos + n_w))
        pos += n_w

    bmi_state = {
        "ends": ends,
        "starts": starts,
        "k": k,
        "currier_groups": currier_groups,
        "folio_slices": folio_slices,
        "line_slices": line_slices,
        "ln_ends": ln_ends,
        "ln_starts": ln_starts,
    }

    out: dict[str, dict[str, float]] = {}
    for idx, (key, mode, obs) in enumerate(
        [
            ("boundary_mi_within_currier", "within_currier", obs_bmi_all),
            ("boundary_mi_within_folio", "within_folio", obs_bmi_all),
            ("boundary_mi_within_line", "within_line", obs_bmi_all),
            ("boundary_mi_within_line_only", "within_line_only", obs_wl_only),
        ]
    ):
        base_chunks = _make_perm_chunks(n_permutations, seed=seed, salt=300 + idx)
        tasks = [(clen, cseed, mode) for clen, cseed in base_chunks]
        chunks = _execute_chunks(_run_boundary_mi_perm_chunk, tasks, bmi_state, workers=workers)
        nulls = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
        out[key] = _perm_summary(obs, nulls)

    # Full-manuscript 227-folio MI hierarchical permutations
    all_wids, vocab_all = _encode_word_ids(word_list)
    n_folios = len(ordered_fids)
    word_tot_all = np.bincount(all_wids, minlength=vocab_all).astype(np.float64)
    folio_tot_all = np.bincount(all_fids, minlength=n_folios).astype(np.float64)
    obs_folio_mi = _folio_mi_from_ids(
        all_wids, all_fids, vocab_all, n_folios, word_tot=word_tot_all, folio_tot=folio_tot_all
    )
    fmi_state = {
        "all_wids": all_wids,
        "all_fids": all_fids,
        "V_all": vocab_all,
        "n_folios": n_folios,
        "word_tot_all": word_tot_all,
        "folio_tot_all": folio_tot_all,
        "currier_groups": currier_groups,
        "section_groups": section_groups,
    }
    for idx, (key, mode) in enumerate(
        [
            ("folio_mi_227_global", "global"),
            ("folio_mi_227_within_currier", "within_currier"),
            ("folio_mi_227_within_section", "within_section"),
        ]
    ):
        base_chunks = _make_perm_chunks(n_permutations, seed=seed, salt=400 + idx)
        tasks = [(clen, cseed, mode) for clen, cseed in base_chunks]
        chunks = _execute_chunks(_run_folio_mi_perm_chunk, tasks, fmi_state, workers=workers)
        nulls = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
        out[key] = _perm_summary(obs_folio_mi, nulls)

    return out


def compute_voynich_calibration(
    parsed: Mapping[str, Any],
    n_bootstrap: int = 50,
    n_permutations: int = 50,
    seed: int = 42,
    workers: int = 1,
    n_subsamples: int | None = None,
    n_stratified_permutations: int | None = None,
) -> dict[str, Any]:
    """Calibrate V2 tolerances against quire jackknife, block bootstrap, half-sampling, and hierarchical permutation nulls."""
    full_metrics = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=seed)

    folios: dict[str, list[str]] = {fid: ws for fid, ws in parsed["folios"].items() if ws}
    folio_lines: dict[str, list[list[str]]] = dict(parsed["folio_lines"])
    folio_meta: Mapping[str, dict[str, str]] = parsed["folio_meta"]

    ordered_fids = list(folios.keys())
    quires_map: dict[str, list[str]] = {}
    for fid in ordered_fids:
        q = folio_meta.get(fid, {}).get("Q", "?")
        quires_map.setdefault(q, []).append(fid)
    quires = sorted(quires_map.keys())

    # 1. Leave-one-quire-out jackknife
    jack_samples: dict[str, list[float]] = {k: [] for k in full_metrics}
    for drop_q in quires:
        j_words: list[str] = []
        j_lines: list[list[str]] = []
        for fid in ordered_fids:
            if folio_meta.get(fid, {}).get("Q", "?") == drop_q:
                continue
            j_words.extend(folios[fid])
            j_lines.extend(folio_lines.get(fid, []))
        jm = compute_all_metrics(j_words, lines=j_lines or None, seed=seed)
        for k, v in jm.items():
            jack_samples[k].append(float(v))

    n_q = len(quires)
    n_f = len(ordered_fids)
    jackknife: dict[str, dict[str, float]] = {}
    for k, vals in jack_samples.items():
        arr = np.array(vals, dtype=float)
        mean_v = float(arr.mean())
        se = float(math.sqrt(((n_q - 1) / n_q) * float(np.sum((arr - mean_v) ** 2)))) if n_q > 1 else 0.0
        jackknife[k] = {
            "full": float(full_metrics[k]),
            "jack_mean": mean_v,
            "jack_se": se,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    # 2. Resampling: legacy folio bootstrap + unbiased folio & quire half-sampling (m = n/2 without replacement)
    n_sub = int(n_bootstrap) if n_subsamples is None else int(n_subsamples)
    resample_state = {
        "folios": folios,
        "folio_lines": folio_lines,
        "ordered_fids": ordered_fids,
        "quire_keys": quires,
        "quires_map": quires_map,
    }

    def _run_resampler(mode: str, n_reps: int, salt: int) -> dict[str, dict[str, float]]:
        rep_seeds = _child_uint32_seeds(seed, n_reps, salt=salt)
        tasks = [
            (mode, rep_seeds[i : i + _RESAMPLE_CHUNK_SIZE])
            for i in range(0, n_reps, _RESAMPLE_CHUNK_SIZE)
        ]
        chunks = _execute_chunks(_run_resample_chunk, tasks, resample_state, workers=workers)
        samples: dict[str, list[float]] = {k: [] for k in _ORDER_INVARIANT_METRICS}
        for chunk in chunks:
            for rec in chunk:
                for k in _ORDER_INVARIANT_METRICS:
                    samples[k].append(rec[k])
        return _summarize_resamples(samples, full_metrics)

    bootstrap = _run_resampler("folio_bootstrap", n_bootstrap, salt=501)
    subsample_folio_half = _run_resampler("folio_half", n_sub, salt=502)
    subsample_quire_half = _run_resampler("quire_half", n_sub, salt=503)

    # 3. Legacy global permutation tests + hierarchical stratified permutation tests
    perm_page = _permutation_test_page_mi(
        parsed["words"], n_permutations=n_permutations, seed=seed, workers=workers
    )
    perm_bound = _permutation_test_boundary_mi(
        parsed["words"], n_permutations=n_permutations, seed=seed, workers=workers
    )
    n_strat_p = min(int(n_permutations), 10000) if n_stratified_permutations is None else int(n_stratified_permutations)
    hierarchical_perms = _run_hierarchical_permutations(
        parsed, ordered_fids=ordered_fids, n_permutations=n_strat_p, seed=seed, workers=workers
    )

    tolerance_audit: dict[str, dict[str, Any]] = {}
    for k, spec in V2_TOLERANCES.items():
        se = jackknife[k]["jack_se"]
        boot_std = bootstrap[k]["std"] if k in bootstrap else None
        fh_std = subsample_folio_half[k]["std"] if k in subsample_folio_half else None
        qh_std = subsample_quire_half[k]["std"] if k in subsample_quire_half else None
        entry: dict[str, Any] = {
            "voynich_value": float(full_metrics[k]),
            "rule": f"±{spec[1]}" if spec[0] == "abs" else f">={spec[1]}",
            "jackknife_se": se,
            "bootstrap_std": boot_std,
            "folio_half_std": fh_std,
            "quire_half_std": qh_std,
        }
        if spec[0] == "abs" and se > 0:
            entry["tol_over_jack_se"] = round(float(spec[1]) / se, 2)
        tolerance_audit[k] = entry

    return {
        "config": {
            "n_quires": n_q,
            "n_folios": n_f,
            "n_bootstrap": int(n_bootstrap),
            "n_subsamples": n_sub,
            "folio_half_m": max(1, n_f // 2),
            "quire_half_m": max(1, n_q // 2),
            "n_permutations": int(n_permutations),
            "n_stratified_permutations": n_strat_p,
            "seed": int(seed),
            "workers": int(workers),
            "rng_scheme": "SeedSequence",
        },
        "jackknife": jackknife,
        "bootstrap": bootstrap,
        "subsample_folio_half": subsample_folio_half,
        "subsample_quire_half": subsample_quire_half,
        "permutation_tests": {
            "excess_page_mi": perm_page,
            "excess_boundary_mi": perm_bound,
        },
        "hierarchical_permutation_tests": hierarchical_perms,
        "tolerance_audit": tolerance_audit,
    }


def compute_transcription_sensitivity(
    parsed_voynich: Mapping[str, Any],
    eva_contenders: Mapping[str, tuple[list[str], list[list[str]]]],
    natural_baselines: Mapping[str, dict[str, float]],
    seed: int = 42,
) -> dict[str, Any]:
    """Compare raw EVA against single-glyph collapsed EVA to rule out transliteration artifacts."""
    raw_voy_m = compute_all_metrics(parsed_voynich["words"], lines=parsed_voynich["lines"], seed=seed)
    col_voy_lines = collapse_eva_lines(parsed_voynich["lines"])
    col_voy_words = [w for ln in col_voy_lines for w in ln]
    col_voy_m = compute_all_metrics(col_voy_words, lines=col_voy_lines, seed=seed)

    contender_comparison: dict[str, Any] = {}
    for name, (words, lines) in eva_contenders.items():
        raw_m = compute_all_metrics(words, lines=lines, seed=seed)
        col_lines = collapse_eva_lines(lines)
        col_words = collapse_eva_digraphs(words)
        col_m = compute_all_metrics(col_words, lines=col_lines, seed=seed)
        contender_comparison[name] = {
            "eva_metrics": raw_m,
            "collapsed_metrics": col_m,
            "eva_v2_score": score_against_voynich(raw_m, raw_voy_m, tolerances=V2_TOLERANCES),
            "collapsed_v2_score": score_against_voynich(col_m, col_voy_m, tolerances=V2_TOLERANCES),
        }

    natural_vs_collapsed: dict[str, Any] = {}
    for name, nat_m in natural_baselines.items():
        natural_vs_collapsed[name] = {
            "h2_gap_vs_eva": float(nat_m["h2_cond"] - raw_voy_m["h2_cond"]),
            "h2_gap_vs_collapsed": float(nat_m["h2_cond"] - col_voy_m["h2_cond"]),
            "v2_score_against_collapsed": score_against_voynich(nat_m, col_voy_m, tolerances=V2_TOLERANCES),
        }

    return {
        "voynich_eva": raw_voy_m,
        "voynich_single_glyph": col_voy_m,
        "delta_h2_bits": float(col_voy_m["h2_cond"] - raw_voy_m["h2_cond"]),
        "delta_rigidity": float(col_voy_m["pos_rigidity"] - raw_voy_m["pos_rigidity"]),
        "eva_contenders": contender_comparison,
        "natural_vs_collapsed": natural_vs_collapsed,
    }
