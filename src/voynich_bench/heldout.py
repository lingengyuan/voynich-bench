"""Blind held-out out-of-benchmark forensic audit for voynich-bench."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

import numpy as np

from voynich_bench.generators import TARGET_WORDS, gen_chained_markov_grille
from voynich_bench.metrics import V2_TOLERANCES, compute_all_metrics, score_against_voynich


def _pair_mi(pairs: Sequence[tuple[str, str]]) -> float:
    if not pairs:
        return 0.0
    counts = Counter(pairs)
    total = sum(counts.values())
    ce: Counter[str] = Counter()
    cs: Counter[str] = Counter()
    for (a, b), cnt in counts.items():
        ce[a] += cnt
        cs[b] += cnt
    return float(
        sum((cnt / total) * math.log2((cnt / total) / ((ce[a] / total) * (cs[b] / total))) for (a, b), cnt in counts.items())
    )


def compute_heldout_audit(
    words: Sequence[str],
    lines: Sequence[Sequence[str]],
    seed: int = 42,
    n_shuffles: int = 5,
) -> dict[str, float]:
    """Compute 5 blind held-out forensic signatures never used during benchmark optimization."""
    within: list[tuple[str, str]] = []
    cross: list[tuple[str, str]] = []
    for li, ln in enumerate(lines):
        for i in range(len(ln) - 1):
            if ln[i] and ln[i + 1]:
                within.append((ln[i][-1], ln[i + 1][0]))
        if li + 1 < len(lines) and ln and lines[li + 1] and ln[-1] and lines[li + 1][0]:
            cross.append((ln[-1][-1], lines[li + 1][0][0]))

    within_bmi = _pair_mi(within)
    cross_bmi = _pair_mi(cross)
    reset_ratio = float(within_bmi / max(cross_bmi, 1e-6))

    wb_real = _pair_mi(list(zip(words[:-1], words[1:])))
    rng = np.random.default_rng(seed)
    shuf = list(words)
    wb_nulls = []
    for _ in range(n_shuffles):
        rng.shuffle(shuf)
        wb_nulls.append(_pair_mi(list(zip(shuf[:-1], shuf[1:]))))
    excess_wb_mi = float(wb_real - float(np.mean(wb_nulls)))

    lens = np.array([len(w) for w in words], dtype=float)
    len_ac1 = float(np.corrcoef(lens[:-1], lens[1:])[0, 1]) if len(lens) > 2 and float(lens.std()) > 0 else 0.0

    init_lens = [len(ln[0]) for ln in lines if len(ln) >= 2]
    final_lens = [len(ln[-1]) for ln in lines if len(ln) >= 2]
    line_len_ratio = float(np.mean(init_lens) / np.mean(final_lens)) if init_lens and final_lens else 1.0

    wc = Counter(words)
    hapax_pct = float(sum(1 for cnt in wc.values() if cnt == 1) / max(len(wc), 1) * 100.0)

    return {
        "within_line_bmi": within_bmi,
        "cross_line_bmi": cross_bmi,
        "bmi_line_reset_ratio": reset_ratio,
        "excess_word_bigram_mi": excess_wb_mi,
        "word_len_lag1_autocorr": len_ac1,
        "line_init_final_len_ratio": line_len_ratio,
        "hapax_legomena_pct": hapax_pct,
    }


def evaluate_chained_grille_multiseed(
    voynich_metrics: dict[str, float],
    seeds: Sequence[int] = tuple(range(10)),
    n_words: int = TARGET_WORDS,
) -> dict[str, Any]:
    """Measure multi-seed stability of the 15th-century Chained Markov-Slot Grille on v2."""
    runs: list[dict[str, Any]] = []
    passed_vals: list[int] = []
    z_vals: list[float] = []
    for s in seeds:
        ws, ls = gen_chained_markov_grille(n_words=n_words, seed=int(s))
        m = compute_all_metrics(ws, lines=ls, seed=int(s))
        sc = score_against_voynich(m, voynich_metrics, tolerances=V2_TOLERANCES)
        p_cnt = int(sc["passed_count"])
        z = float(sc["z_distance"])
        passed_vals.append(p_cnt)
        z_vals.append(z)
        runs.append({
            "seed": int(s),
            "passed_count": p_cnt,
            "z_distance": round(z, 4),
            "failed_tests": [k for k, v in sc["tests"].items() if not v["passed"]],
        })

    p_arr = np.array(passed_vals, dtype=float)
    z_arr = np.array(z_vals, dtype=float)
    perfect_count = int(sum(1 for x in passed_vals if x == len(V2_TOLERANCES)))
    return {
        "n_seeds": len(seeds),
        "total_tests": len(V2_TOLERANCES),
        "perfect_14_count": perfect_count,
        "passed_mean": round(float(p_arr.mean()), 3),
        "passed_std": round(float(p_arr.std(ddof=1)) if len(p_arr) > 1 else 0.0, 3),
        "passed_min": int(p_arr.min()),
        "passed_max": int(p_arr.max()),
        "z_mean": round(float(z_arr.mean()), 4),
        "z_std": round(float(z_arr.std(ddof=1)) if len(z_arr) > 1 else 0.0, 4),
        "runs": runs,
    }
