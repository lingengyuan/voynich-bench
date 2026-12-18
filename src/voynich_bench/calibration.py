"""Empirical calibration (quire jackknife, block bootstrap, permutation tests) and EVA sensitivity."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from voynich_bench.metrics import (
    V2_TOLERANCES,
    _boundary_char_mi,
    _page_mi,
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


def _run_permutation_test(
    words: Sequence[str],
    stat_fn: Any,
    n_permutations: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    observed = float(stat_fn(words))
    rng = np.random.default_rng(seed)
    shuf = list(words)
    nulls = []
    for _ in range(n_permutations):
        rng.shuffle(shuf)
        nulls.append(float(stat_fn(shuf)))
    arr = np.array(nulls, dtype=float)
    null_mean = float(arr.mean())
    null_std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    excess = observed - null_mean
    z_score = float(excess / null_std) if null_std > 0 else 0.0
    exceed = int(np.sum(arr >= observed))
    p_value = float((exceed + 1) / (n_permutations + 1))
    return {
        "observed_raw_mi": observed,
        "null_mean": null_mean,
        "null_std": null_std,
        "excess_mi": float(excess),
        "z_score": z_score,
        "p_value": p_value,
        "n_permutations": int(n_permutations),
    }


def _permutation_test_page_mi(
    words: Sequence[str],
    max_words: int = 20000,
    k_pages: int = 50,
    n_permutations: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    return _run_permutation_test(
        list(words[:max_words]),
        lambda ws: _page_mi(ws, k_pages),
        n_permutations=n_permutations,
        seed=seed,
    )


def _permutation_test_boundary_mi(
    words: Sequence[str],
    n_permutations: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    return _run_permutation_test(
        words,
        _boundary_char_mi,
        n_permutations=n_permutations,
        seed=seed,
    )


def compute_voynich_calibration(
    parsed: Mapping[str, Any],
    n_bootstrap: int = 50,
    n_permutations: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Calibrate V2 tolerances against quire jackknife, folio bootstrap, and permutation nulls."""
    full_metrics = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=seed)

    folios: Mapping[str, list[str]] = parsed["folios"]
    folio_lines: Mapping[str, list[list[str]]] = parsed["folio_lines"]
    folio_meta: Mapping[str, dict[str, str]] = parsed["folio_meta"]

    ordered_fids = [fid for fid, ws in folios.items() if ws]
    quires = sorted({folio_meta.get(fid, {}).get("Q", "?") for fid in ordered_fids})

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

    rng = np.random.default_rng(seed)
    boot_samples: dict[str, list[float]] = {k: [] for k in _ORDER_INVARIANT_METRICS}
    n_f = len(ordered_fids)
    for b in range(n_bootstrap):
        chosen = rng.integers(0, n_f, size=n_f)
        b_words: list[str] = []
        b_lines: list[list[str]] = []
        for idx in chosen:
            fid = ordered_fids[int(idx)]
            b_words.extend(folios[fid])
            b_lines.extend(folio_lines.get(fid, []))
        bm = compute_all_metrics(b_words, lines=b_lines or None, seed=seed + b)
        for k in _ORDER_INVARIANT_METRICS:
            boot_samples[k].append(float(bm[k]))

    bootstrap: dict[str, dict[str, float]] = {}
    for k, vals in boot_samples.items():
        arr = np.array(vals, dtype=float)
        bootstrap[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    perm_page = _permutation_test_page_mi(parsed["words"], n_permutations=n_permutations, seed=seed)
    perm_bound = _permutation_test_boundary_mi(parsed["words"], n_permutations=n_permutations, seed=seed)

    tolerance_audit: dict[str, dict[str, Any]] = {}
    for k, spec in V2_TOLERANCES.items():
        se = jackknife[k]["jack_se"]
        boot_std = bootstrap[k]["std"] if k in bootstrap else None
        entry: dict[str, Any] = {
            "voynich_value": float(full_metrics[k]),
            "rule": f"±{spec[1]}" if spec[0] == "abs" else f">={spec[1]}",
            "jackknife_se": se,
            "bootstrap_std": boot_std,
        }
        if spec[0] == "abs" and se > 0:
            entry["tol_over_jack_se"] = round(float(spec[1]) / se, 2)
        tolerance_audit[k] = entry

    return {
        "config": {
            "n_quires": n_q,
            "n_folios": n_f,
            "n_bootstrap": n_bootstrap,
            "n_permutations": n_permutations,
            "seed": seed,
        },
        "jackknife": jackknife,
        "bootstrap": bootstrap,
        "permutation_tests": {
            "excess_page_mi": perm_page,
            "excess_boundary_mi": perm_bound,
        },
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
