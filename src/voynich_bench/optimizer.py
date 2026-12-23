"""Adversarial Evolutionary Generator and Naibbe Stress Tests for voynich-bench.

Optimizes an interpretable medieval text generator against both the v1 (10-test)
and v2 (14-test) forensic suites, runs multi-seed generalization checks, and
executes targeted ablations and Naibbe cipher stress tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from voynich_bench.generators import (
    DEFAULT_WORDS_PER_LINE,
    TARGET_WORDS,
    _chunk_lines,
    gen_naibbe_cipher,
)
from voynich_bench.metrics import (
    CORE_TOLERANCES,
    V2_TOLERANCES,
    compute_all_metrics,
    score_against_voynich,
)
from voynich_bench.parser import parse_plain_text, parse_voynich_ivtff

_EVA_CHARS = list("oeyhacdklrstnqipfgmb")
_PREFIXES = [
    "", "q", "qo", "o", "ch", "sh", "d", "s", "ok", "ot",
    "cth", "cph", "y", "k", "t", "f", "p", "l",
]
_CORES = [
    "e", "ee", "a", "ai", "aii", "o", "eo", "k", "t", "ch",
    "sh", "ol", "or", "al", "ar", "ke", "te", "che", "she", "oke",
]
_MEDIALS = [
    "", "", "", "e", "o", "a", "k", "t", "ch", "sh", "ee", "ai", "ol", "or",
]
_NON_M_SUFFIXES = [
    "y", "dy", "n", "in", "iin", "l", "r", "s", "ey", "hy",
    "ky", "ty", "ly", "ry", "al", "ol", "ar", "or", "",
]
_START_MUT_CHARS = list("qocsdktpyfl")
_MID_MUT_CHARS = list("eoaihktcdrls")
_END_MUT_CHARS = list("ynlrsd")

PARAM_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "n_sections": (1, 10, True),
    "zipf_s": (1.0, 2.5, False),
    "slot_rigidity_p": (0.50, 0.99, False),
    "copy_prob": (0.0, 0.45, False),
    "mutate_prob": (0.05, 0.95, False),
    "exact_rep_prob": (0.0, 0.03, False),
    "line_end_m_prob": (0.0, 0.25, False),
    "novel_word_rate": (0.01, 0.30, False),
    "repeat_suppression_p": (0.0, 0.99, False),
}


@dataclass
class MedievalParams:
    """Nine interpretable, historically plausible knobs for medieval text synthesis."""

    n_sections: int = 2
    zipf_s: float = 2.0
    slot_rigidity_p: float = 0.91
    copy_prob: float = 0.08
    mutate_prob: float = 0.72
    exact_rep_prob: float = 0.008
    line_end_m_prob: float = 0.14
    novel_word_rate: float = 0.16
    repeat_suppression_p: float = 0.92

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_sections"] = int(d["n_sections"])
        for k, v in d.items():
            if k != "n_sections":
                d[k] = round(float(v), 6)
        return d

    @classmethod
    def random(cls, rng: np.random.Generator) -> MedievalParams:
        vals: dict[str, Any] = {}
        for name, (lo, hi, is_int) in PARAM_BOUNDS.items():
            if is_int:
                vals[name] = int(rng.integers(int(lo), int(hi) + 1))
            else:
                vals[name] = float(rng.uniform(lo, hi))
        return cls(**vals)

    def mutated(self, rng: np.random.Generator, scale: float = 0.18) -> MedievalParams:
        vals = asdict(self)
        for name, (lo, hi, is_int) in PARAM_BOUNDS.items():
            span = hi - lo
            if is_int:
                if rng.random() < 0.65:
                    delta = int(round(rng.normal(0.0, max(0.8, span * scale))))
                    if delta == 0 and rng.random() < 0.5:
                        delta = int(rng.choice([-1, 1]))
                    vals[name] = int(np.clip(vals[name] + delta, int(lo), int(hi)))
            else:
                if rng.random() < 0.75:
                    vals[name] = float(np.clip(vals[name] + rng.normal(0.0, span * scale), lo, hi))
        return MedievalParams(**vals)


class ParameterizedMedievalGenerator:
    """Interpretable medieval hoax/cipher generator with 9 behavioral mechanisms."""

    def __init__(self, params: MedievalParams) -> None:
        self.params = params

    def _random_char_word(self, rng: np.random.Generator) -> str:
        length = int(rng.integers(2, 9))
        idx = rng.integers(0, len(_EVA_CHARS), size=length)
        return "".join(_EVA_CHARS[i] for i in idx)

    def _sample_slot_word(
        self,
        rng: np.random.Generator,
        pw: np.ndarray,
        cw: np.ndarray,
        mw: np.ndarray,
        sw: np.ndarray,
    ) -> str:
        p = _PREFIXES[int(rng.choice(len(_PREFIXES), p=pw))]
        c = _CORES[int(rng.choice(len(_CORES), p=cw))]
        m = _MEDIALS[int(rng.choice(len(_MEDIALS), p=mw))] if rng.random() < 0.40 else ""
        s = _NON_M_SUFFIXES[int(rng.choice(len(_NON_M_SUFFIXES), p=sw))]
        w = p + c + m + s
        if len(w) < 2:
            w = w + "l" if w else "ol"
        return w

    def _mutate_edit_dist_1(self, word: str, rng: np.random.Generator, rigid: bool) -> str:
        n = len(word)
        if n == 0:
            return "ol"
        op = rng.random()
        if op < 0.70 or n <= 2:
            pos = int(rng.integers(0, n))
            if rigid:
                if pos == 0:
                    pool = _START_MUT_CHARS
                elif pos == n - 1:
                    pool = _END_MUT_CHARS
                else:
                    pool = _MID_MUT_CHARS
            else:
                pool = _EVA_CHARS
            orig = word[pos]
            ch = pool[int(rng.integers(0, len(pool)))]
            if ch == orig:
                ch = pool[(pool.index(ch) + 1) % len(pool)]
            return word[:pos] + ch + word[pos + 1 :]
        if op < 0.85 and n < 9:
            pos = int(rng.integers(1, n)) if rigid and n >= 2 else int(rng.integers(0, n + 1))
            pool = _MID_MUT_CHARS if rigid else _EVA_CHARS
            ch = pool[int(rng.integers(0, len(pool)))]
            return word[:pos] + ch + word[pos:]
        pos = int(rng.integers(1, n - 1)) if rigid and n >= 3 else int(rng.integers(0, n))
        return word[:pos] + word[pos + 1 :]

    def generate(
        self,
        n_words: int = TARGET_WORDS,
        seed: int = 42,
        words_per_line: int = DEFAULT_WORDS_PER_LINE,
    ) -> tuple[list[str], list[list[str]]]:
        """Generate `n_words` tokens and line groupings deterministically."""
        rng = np.random.default_rng(seed)
        p = self.params
        n_sec = max(1, int(p.n_sections))
        rigid_p = float(np.clip(p.slot_rigidity_p, 0.0, 1.0))

        section_slot_weights: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(n_sec):
            pw = rng.dirichlet(np.full(len(_PREFIXES), 0.35))
            cw = rng.dirichlet(np.full(len(_CORES), 0.35))
            mw = rng.dirichlet(np.full(len(_MEDIALS), 0.50))
            sw = rng.dirichlet(np.full(len(_NON_M_SUFFIXES), 0.40))
            section_slot_weights.append((pw, cw, mw, sw))

        shared_pw = np.full(len(_PREFIXES), 1.0 / len(_PREFIXES))
        shared_cw = np.full(len(_CORES), 1.0 / len(_CORES))
        shared_mw = np.full(len(_MEDIALS), 1.0 / len(_MEDIALS))
        shared_sw = np.full(len(_NON_M_SUFFIXES), 1.0 / len(_NON_M_SUFFIXES))

        shared_core: list[str] = []
        seen_shared: set[str] = set()
        while len(shared_core) < 40:
            w = (
                self._sample_slot_word(rng, shared_pw, shared_cw, shared_mw, shared_sw)
                if rng.random() < rigid_p
                else self._random_char_word(rng)
            )
            if w not in seen_shared:
                seen_shared.add(w)
                shared_core.append(w)

        lexicon_size = 420
        ranks = np.arange(1, lexicon_size + 1, dtype=float)
        zipf_weights = 1.0 / ((ranks + 2.5) ** float(p.zipf_s))
        zipf_probs = zipf_weights / zipf_weights.sum()
        zipf_cdf = np.cumsum(zipf_probs)
        zipf_cdf[-1] = 1.0

        section_lexicons: list[list[str]] = []
        for sec in range(n_sec):
            pw, cw, mw, sw = section_slot_weights[sec]
            sec_words: list[str] = []
            seen_sec: set[str] = set()
            shared_idx = 0
            while len(sec_words) < lexicon_size:
                if shared_idx < len(shared_core) and (len(sec_words) % 6 == 0):
                    w = shared_core[shared_idx]
                    shared_idx += 1
                    if w not in seen_sec:
                        seen_sec.add(w)
                        sec_words.append(w)
                        continue
                w = (
                    self._sample_slot_word(rng, pw, cw, mw, sw)
                    if rng.random() < rigid_p
                    else self._random_char_word(rng)
                )
                if w not in seen_sec:
                    seen_sec.add(w)
                    sec_words.append(w)
            section_lexicons.append(sec_words)

        mi_window = min(n_words, 20000)
        sec_block_len = max(1, mi_window // n_sec)

        words: list[str] = []
        exact_p = float(p.exact_rep_prob)
        copy_p = float(p.copy_prob)
        mut_p = float(p.mutate_prob)
        novel_p = float(p.novel_word_rate)
        line_m_p = float(p.line_end_m_prob)
        suppress_p = float(np.clip(p.repeat_suppression_p, 0.0, 1.0))
        wpl = max(1, int(words_per_line))

        u_action = rng.random(n_words)
        u_copy_near = rng.random(n_words)
        u_mut = rng.random(n_words)
        u_zipf = rng.random(n_words)
        u_rigid = rng.random(n_words)
        u_line_m = rng.random(n_words)
        u_suppress = rng.random(n_words)

        for t in range(n_words):
            sec = (t // sec_block_len) % n_sec
            pw, cw, mw, sw = section_slot_weights[sec]
            lex = section_lexicons[sec]

            r = u_action[t]
            intentional_exact = False
            if t > 0 and r < exact_p:
                w = words[t - 1]
                intentional_exact = True
            elif t > 0 and r < exact_p + copy_p:
                if u_copy_near[t] < 0.48:
                    src = words[t - 1]
                else:
                    win = min(t, 24)
                    offset = min(win - 1, int(rng.exponential(scale=5.0)))
                    src = words[t - 1 - offset]
                if u_mut[t] < mut_p:
                    w = self._mutate_edit_dist_1(src, rng, rigid=(u_rigid[t] < rigid_p))
                else:
                    w = src
            elif r < exact_p + copy_p + novel_p:
                if u_rigid[t] < rigid_p:
                    w = self._sample_slot_word(rng, pw, cw, mw, sw)
                else:
                    w = self._random_char_word(rng)
            else:
                if u_rigid[t] < rigid_p:
                    idx = int(np.searchsorted(zipf_cdf, u_zipf[t]))
                    if idx >= lexicon_size:
                        idx = lexicon_size - 1
                    w = lex[idx]
                else:
                    w = self._random_char_word(rng)

            if (
                not intentional_exact
                and t > 0
                and w == words[t - 1]
                and suppress_p > 0.0
                and u_suppress[t] < suppress_p
            ):
                alt_idx = int(np.searchsorted(zipf_cdf, rng.random()))
                if alt_idx >= lexicon_size:
                    alt_idx = lexicon_size - 1
                if lex[alt_idx] == words[t - 1]:
                    alt_idx = (alt_idx + 1) % lexicon_size
                w = lex[alt_idx]

            if line_m_p > 0.0 and ((t + 1) % wpl == 0) and (u_line_m[t] < line_m_p):
                w = (w[:-1] + "m") if len(w) >= 2 else (w + "m")

            words.append(w)

        return words, _chunk_lines(words, words_per_line=wpl)


def _evaluate_params(
    params: MedievalParams,
    voynich_metrics: dict[str, float],
    n_words: int,
    seed: int,
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
) -> tuple[dict[str, float], dict[str, Any], list[str]]:
    gen = ParameterizedMedievalGenerator(params)
    words, lines = gen.generate(n_words=n_words, seed=seed)
    metrics = compute_all_metrics(words, lines=lines, seed=seed)
    score = score_against_voynich(metrics, voynich_metrics, tolerances=tolerances)
    return metrics, score, words


_OPT_WORKER_STATE: dict[str, Any] = {}


def _set_single_thread_blas() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _init_opt_worker(state: dict[str, Any]) -> None:
    _set_single_thread_blas()
    _OPT_WORKER_STATE.clear()
    _OPT_WORKER_STATE.update(state)


def _rank_key(score: dict[str, Any]) -> tuple[int, float]:
    return (-int(score["passed_count"]), float(score["z_distance"]))


def _bounded_pass_loss(
    metrics: Mapping[str, float],
    voynich_metrics: Mapping[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
) -> float:
    """Smooth bounded surrogate loss capped at <1.0 per constraint so unreachable constraints cannot hijack search."""
    soft_fail = 0.0
    z_sq: list[float] = []
    for k, spec in tolerances.items():
        cv = float(metrics[k])
        vv = float(voynich_metrics[k])
        if spec[0] == "abs":
            d = abs(cv - vv) / float(spec[1])
            z_sq.append(d * d)
            over = max(0.0, d - 1.0)
        else:
            d = max(0.0, (float(spec[1]) - cv) / float(spec[2]))
            z_sq.append(d * d)
            over = d
        soft_fail += 1.0 - math.exp(-2.0 * over)
    z = math.sqrt(sum(z_sq) / max(len(z_sq), 1))
    return float(soft_fail + 0.10 * z)


def _eval_seed_worker(seed_int: int) -> dict[str, Any]:
    st = _OPT_WORKER_STATE
    params: MedievalParams = st["params"]
    voynich_metrics: dict[str, float] = st["voynich_metrics"]
    tolerances: dict[str, tuple[Any, ...]] = st["tolerances"]
    n_words: int = st["n_words"]
    _, sc, _ = _evaluate_params(params, voynich_metrics, n_words=n_words, seed=int(seed_int), tolerances=tolerances)
    return {
        "seed": int(seed_int),
        "passed_count": int(sc["passed_count"]),
        "z_distance": round(float(sc["z_distance"]), 4),
        "failed_tests": [k for k, v in sc["tests"].items() if not v["passed"]],
    }


def evaluate_multi_seed(
    params: MedievalParams,
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]],
    n_words: int = TARGET_WORDS,
    seeds: Sequence[int] = tuple(range(10)),
    workers: int = 1,
    include_runs: bool = True,
) -> dict[str, Any]:
    """Evaluate a fixed genome across multiple independent seeds to measure generalization."""
    seed_list = [int(s) for s in seeds]
    state = {
        "params": params,
        "voynich_metrics": voynich_metrics,
        "tolerances": dict(tolerances),
        "n_words": int(n_words),
    }
    w = max(1, int(workers))
    if w == 1 or len(seed_list) <= 1:
        _init_opt_worker(state)
        runs = [_eval_seed_worker(s) for s in seed_list]
    else:
        with ProcessPoolExecutor(max_workers=w, initializer=_init_opt_worker, initargs=(state,)) as pool:
            runs = list(pool.map(_eval_seed_worker, seed_list, chunksize=4))

    passed_list = [r["passed_count"] for r in runs]
    z_list = [r["z_distance"] for r in runs]
    p_arr = np.array(passed_list, dtype=float)
    z_arr = np.array(z_list, dtype=float)
    n_s = len(seed_list)
    fail_counter: Counter[str] = Counter()
    hist: Counter[int] = Counter(passed_list)
    for r in runs:
        for k in r["failed_tests"]:
            fail_counter[k] += 1

    ci_p_lo, ci_p_hi = (float(x) for x in np.percentile(p_arr, [2.5, 97.5])) if n_s > 0 else (0.0, 0.0)
    ci_z_lo, ci_z_hi = (float(x) for x in np.percentile(z_arr, [2.5, 97.5])) if n_s > 0 else (0.0, 0.0)
    out: dict[str, Any] = {
        "n_seeds": n_s,
        "total_tests": len(tolerances),
        "passed_mean": round(float(p_arr.mean()), 4),
        "passed_std": round(float(p_arr.std(ddof=1)) if n_s > 1 else 0.0, 4),
        "passed_ci95_low": round(ci_p_lo, 4),
        "passed_ci95_high": round(ci_p_hi, 4),
        "passed_min": int(p_arr.min()) if n_s > 0 else 0,
        "passed_max": int(p_arr.max()) if n_s > 0 else 0,
        "z_mean": round(float(z_arr.mean()), 4),
        "z_std": round(float(z_arr.std(ddof=1)) if n_s > 1 else 0.0, 4),
        "z_ci95_low": round(ci_z_lo, 4),
        "z_ci95_high": round(ci_z_hi, 4),
        "pass_histogram": {str(k): int(v) for k, v in sorted(hist.items())},
        "failure_breakdown": {
            k: {"fail_count": int(cnt), "fail_rate": round(float(cnt / max(n_s, 1)), 6)}
            for k, cnt in fail_counter.most_common()
        },
    }
    if include_runs:
        out["runs"] = runs
    return out


def _ablation_specs(best_params: MedievalParams) -> dict[str, tuple[str, MedievalParams]]:
    return {
        "no_repeat_suppression": (
            "Turn OFF immediate repeat suppression (repeat_suppression_p=0.0)",
            MedievalParams(**{**asdict(best_params), "repeat_suppression_p": 0.0}),
        ),
        "no_line_end_rule": (
            "Turn OFF line-end glyph rule (line_end_m_prob=0.0)",
            MedievalParams(**{**asdict(best_params), "line_end_m_prob": 0.0}),
        ),
        "no_self_citation": (
            "Turn OFF self-citation lookback (copy_prob=0.0)",
            MedievalParams(**{**asdict(best_params), "copy_prob": 0.0}),
        ),
        "no_multisection": (
            "Turn OFF multi-section switching (n_sections=1)",
            MedievalParams(**{**asdict(best_params), "n_sections": 1}),
        ),
        "no_slot_rigidity": (
            "Turn OFF slot rigidity -> random chars (slot_rigidity_p=0.0)",
            MedievalParams(**{**asdict(best_params), "slot_rigidity_p": 0.0}),
        ),
    }


def run_ablations(
    best_params: MedievalParams,
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
    n_words: int = TARGET_WORDS,
    seed: int = 42,
) -> dict[str, Any]:
    """Run targeted mechanism ablations on the evolved genome (single seed)."""
    results: dict[str, Any] = {}
    for key, (desc, ablated_params) in _ablation_specs(best_params).items():
        metrics, score, words = _evaluate_params(
            ablated_params, voynich_metrics, n_words=n_words, seed=seed, tolerances=tolerances
        )
        failed = [k for k, v in score["tests"].items() if not v["passed"]]
        results[key] = {
            "description": desc,
            "params": ablated_params.to_dict(),
            "metrics": metrics,
            "score": score,
            "passed_count": int(score["passed_count"]),
            "survival_score": float(score["survival_score"]),
            "z_distance": float(score["z_distance"]),
            "failed_tests": failed,
            "sample_text": " ".join(words[:25]),
        }
    return results


def run_ablations_multiseed(
    best_params: MedievalParams,
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
    n_words: int = TARGET_WORDS,
    seeds: Sequence[int] = tuple(range(20000, 20200)),
    workers: int = 1,
) -> dict[str, Any]:
    """Run targeted mechanism ablations across multiple independent seeds."""
    results: dict[str, Any] = {}
    for key, (desc, ablated_params) in _ablation_specs(best_params).items():
        ms = evaluate_multi_seed(
            ablated_params,
            voynich_metrics,
            tolerances=tolerances,
            n_words=n_words,
            seeds=seeds,
            workers=workers,
            include_runs=False,
        )
        results[key] = {
            "description": desc,
            "params": ablated_params.to_dict(),
            **ms,
        }
    return results


def _run_single_restart_worker(args: tuple[int, int]) -> dict[str, Any]:
    restart_idx, restart_seed = args
    st = _OPT_WORKER_STATE
    voynich_metrics: dict[str, float] = st["voynich_metrics"]
    tolerances: dict[str, tuple[Any, ...]] = st["tolerances"]
    n_generations: int = st["n_generations"]
    pop_size: int = st["pop_size"]
    crn_k: int = st["crn_k"]
    sigma_floor: float = st["sigma_floor"]
    search_words: int = st["search_words"]
    val_seeds: list[int] = st["val_seeds"]

    rng = np.random.default_rng(restart_seed)
    population: list[MedievalParams] = [MedievalParams()]
    while len(population) < pop_size:
        population.append(MedievalParams.random(rng))

    trajectory: list[dict[str, Any]] = []
    elites: list[tuple[MedievalParams, float, float, float]] = []

    for gen in range(n_generations):
        ss = np.random.SeedSequence([restart_seed, gen, 919])
        crn_seeds = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(crn_k)]
        cands = ([e[0] for e in elites] if gen > 0 else []) + population

        evaluated: list[tuple[MedievalParams, float, float, float]] = []
        for cand in cands:
            losses: list[float] = []
            passed_vals: list[int] = []
            z_vals: list[float] = []
            for s in crn_seeds:
                m, sc, _ = _evaluate_params(cand, voynich_metrics, n_words=search_words, seed=s, tolerances=tolerances)
                losses.append(_bounded_pass_loss(m, voynich_metrics, tolerances=tolerances))
                passed_vals.append(int(sc["passed_count"]))
                z_vals.append(float(sc["z_distance"]))
            evaluated.append(
                (cand, float(np.mean(losses)), float(np.mean(passed_vals)), float(np.mean(z_vals)))
            )

        evaluated.sort(key=lambda item: (item[1], item[3]))
        elites = evaluated[:3]
        best_p, best_loss, best_pass, best_z = elites[0]
        sigma = max(sigma_floor, 0.20 * (0.88 ** gen))

        trajectory.append(
            {
                "generation": gen,
                "best_loss": round(best_loss, 6),
                "best_z_distance": round(best_z, 6),
                "best_passed_count": round(best_pass, 4),
                "best_survival_score": round(100.0 * best_pass / len(tolerances), 4),
                "sigma": round(sigma, 5),
                "params": best_p.to_dict(),
            }
        )

        n_offspring = max(1, pop_size - len(elites))
        n_explore = min(max(2, pop_size // 6), n_offspring)
        n_mutate = n_offspring - n_explore
        next_pop: list[MedievalParams] = []
        for i in range(n_mutate):
            parent = elites[i % len(elites)][0]
            next_pop.append(parent.mutated(rng, scale=sigma))
        for _ in range(n_explore):
            next_pop.append(MedievalParams.random(rng))
        population = next_pop

    best_params = elites[0][0]
    val_losses: list[float] = []
    val_passed: list[int] = []
    val_z: list[float] = []
    for vs in val_seeds:
        vm, vsc, _ = _evaluate_params(best_params, voynich_metrics, n_words=TARGET_WORDS, seed=vs, tolerances=tolerances)
        val_losses.append(_bounded_pass_loss(vm, voynich_metrics, tolerances=tolerances))
        val_passed.append(int(vsc["passed_count"]))
        val_z.append(float(vsc["z_distance"]))

    return {
        "restart_idx": int(restart_idx),
        "restart_seed": int(restart_seed),
        "params": best_params.to_dict(),
        "train_final_loss": round(float(elites[0][1]), 6),
        "train_final_passed_mean": round(float(elites[0][2]), 4),
        "train_final_z_mean": round(float(elites[0][3]), 4),
        "val_loss_mean": round(float(np.mean(val_losses)), 6),
        "val_passed_mean": round(float(np.mean(val_passed)), 4),
        "val_passed_max": int(max(val_passed)),
        "val_z_mean": round(float(np.mean(val_z)), 4),
        "trajectory": trajectory,
    }


def run_adversarial_evolution(
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
    n_generations: int = 25,
    pop_size: int = 20,
    seed: int = 42,
    search_words: int = 20000,
    full_words: int = TARGET_WORDS,
    eval_seeds: Sequence[int] = tuple(range(10000, 10010)),
    n_restarts: int = 1,
    crn_k: int = 3,
    sigma_floor: float = 0.04,
    ablation_seeds: Sequence[int] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run CRN multi-restart elitist evolution with bounded saturated loss, unseen validation selection, and generalization checks."""
    t_start = time.perf_counter()
    ss = np.random.SeedSequence([int(seed), len(tolerances), 777])
    restart_seeds = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(int(n_restarts))]
    val_seeds = list(range(50000, 50010))

    state = {
        "voynich_metrics": voynich_metrics,
        "tolerances": dict(tolerances),
        "n_generations": int(n_generations),
        "pop_size": int(pop_size),
        "crn_k": int(crn_k),
        "sigma_floor": float(sigma_floor),
        "search_words": int(search_words),
        "val_seeds": val_seeds,
    }
    tasks = list(enumerate(restart_seeds))
    w = max(1, int(workers))
    if w == 1 or len(tasks) <= 1:
        _init_opt_worker(state)
        restart_results = [_run_single_restart_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=w, initializer=_init_opt_worker, initargs=(state,)) as pool:
            restart_results = list(pool.map(_run_single_restart_worker, tasks))

    # Select winner on independent validation seeds (never seen during search)
    ranked_restarts = sorted(
        restart_results,
        key=lambda r: (r["val_loss_mean"], -r["val_passed_mean"], r["val_z_mean"]),
    )
    winner = ranked_restarts[0]
    best_params = MedievalParams(**winner["params"])

    full_metrics, full_score, full_words_list = _evaluate_params(
        best_params, voynich_metrics, n_words=full_words, seed=seed, tolerances=tolerances
    )
    v1_score = score_against_voynich(full_metrics, voynich_metrics, tolerances=CORE_TOLERANCES)
    multi_seed = evaluate_multi_seed(
        best_params,
        voynich_metrics,
        tolerances=tolerances,
        n_words=full_words,
        seeds=eval_seeds,
        workers=workers,
        include_runs=(len(eval_seeds) <= 200),
    )
    ablation = run_ablations(best_params, voynich_metrics, tolerances=tolerances, n_words=full_words, seed=seed)
    ablation_ms = (
        run_ablations_multiseed(
            best_params,
            voynich_metrics,
            tolerances=tolerances,
            n_words=full_words,
            seeds=ablation_seeds,
            workers=workers,
        )
        if ablation_seeds is not None and len(ablation_seeds) > 0
        else None
    )
    elapsed = time.perf_counter() - t_start

    val_maxes = [r["val_passed_max"] for r in restart_results]
    val_means = [r["val_passed_mean"] for r in restart_results]
    val_zs = [r["val_z_mean"] for r in restart_results]
    multi_restart_summary = {
        "n_restarts": int(n_restarts),
        "crn_k": int(crn_k),
        "sigma_floor": float(sigma_floor),
        "objective": "bounded_saturated_loss",
        "val_seeds": val_seeds,
        "selected_restart_idx": int(winner["restart_idx"]),
        "val_passed_mean_across_restarts": round(float(np.mean(val_means)), 4),
        "val_passed_max_across_restarts": int(max(val_maxes)),
        "val_z_mean_across_restarts": round(float(np.mean(val_zs)), 4),
        "restarts": [
            {k: v for k, v in r.items() if k != "trajectory"}
            for r in restart_results
        ],
    }

    payload: dict[str, Any] = {
        "voynich_reference": voynich_metrics,
        "config": {
            "n_tests": len(tolerances),
            "n_restarts": int(n_restarts),
            "n_generations": int(n_generations),
            "pop_size": int(pop_size),
            "crn_k": int(crn_k),
            "sigma_floor": float(sigma_floor),
            "seed": int(seed),
            "search_words": int(search_words),
            "full_words": int(full_words),
            "n_eval_seeds": len(eval_seeds),
            "workers": int(workers),
            "elapsed_seconds": round(elapsed, 2),
        },
        "trajectory": winner["trajectory"],
        "best_evolved_full": {
            "metrics": full_metrics,
            "score": full_score,
            "v1_score": v1_score,
            "params": best_params.to_dict(),
            "sample_text": " ".join(full_words_list[:25]),
        },
        "multi_seed": multi_seed,
        "ablation": ablation,
        "multi_restart_summary": multi_restart_summary,
    }
    if ablation_ms is not None:
        payload["ablation_multiseed"] = ablation_ms
    return payload


def _naibbe_seed_worker(args: tuple[str, int]) -> dict[str, Any]:
    key, seed_int = args
    st = _OPT_WORKER_STATE
    src_words, n_sec, line_m = st["specs"][key]
    voynich_metrics: dict[str, float] = st["voynich_metrics"]
    words, lines = gen_naibbe_cipher(
        src_words,
        seed=int(seed_int),
        use_78_card_deck=True,
        unambiguous=True,
        n_words=TARGET_WORDS,
        section_decks=n_sec,
        line_end_m_prob=line_m,
    )
    m = compute_all_metrics(words, lines=lines, seed=int(seed_int))
    v1_sc = score_against_voynich(m, voynich_metrics, tolerances=CORE_TOLERANCES)
    v2_sc = score_against_voynich(m, voynich_metrics, tolerances=V2_TOLERANCES)
    return {
        "v1_passed": int(v1_sc["passed_count"]),
        "v2_passed": int(v2_sc["passed_count"]),
        "v2_z_distance": float(v2_sc["z_distance"]),
        "excess_page_mi": float(m["excess_page_mi"]),
        "excess_boundary_mi": float(m["excess_boundary_mi"]),
        "h2_cond": float(m["h2_cond"]),
        "pos_rigidity": float(m["pos_rigidity"]),
        "v2_failed": [k for k, v in v2_sc["tests"].items() if not v["passed"]],
    }


def run_naibbe_stress_test(
    latin_words: Sequence[str],
    italian_words: Sequence[str],
    voynich_metrics: dict[str, float],
    seed: int = 42,
    n_seeds: int = 1,
    workers: int = 1,
) -> dict[str, Any]:
    """Stress-test Greshko's Naibbe cipher under section-switched decks and line-end rules (single-seed + multi-seed)."""
    specs = [
        ("naibbe_vanilla_latin", "Latin (Vanilla 78-card)", latin_words, 1, 0.0),
        ("naibbe_vanilla_italian", "Italian (Vanilla 78-card)", italian_words, 1, 0.0),
        ("naibbe_2sec_latin", "Latin (2-Section Deck Shift)", latin_words, 2, 0.0),
        ("naibbe_2sec_italian", "Italian (2-Section Deck Shift)", italian_words, 2, 0.0),
        ("naibbe_5sec_italian", "Italian (5-Section Deck Shift)", italian_words, 5, 0.0),
        ("naibbe_2sec_lineend_italian", "Italian (2-Section + Line-End 'm')", italian_words, 2, 0.14),
    ]
    out: dict[str, Any] = {}
    for key, label, src, n_sec, line_m in specs:
        words, lines = gen_naibbe_cipher(
            src,
            seed=seed,
            use_78_card_deck=True,
            unambiguous=True,
            n_words=TARGET_WORDS,
            section_decks=n_sec,
            line_end_m_prob=line_m,
        )
        m = compute_all_metrics(words, lines=lines, seed=seed)
        v1_sc = score_against_voynich(m, voynich_metrics, tolerances=CORE_TOLERANCES)
        v2_sc = score_against_voynich(m, voynich_metrics, tolerances=V2_TOLERANCES)
        out[key] = {
            "label": label,
            "section_decks": n_sec,
            "line_end_m_prob": line_m,
            "tokens": len(words),
            "types": len(set(words)),
            "metrics": m,
            "v1_score": v1_sc,
            "v2_score": v2_sc,
            "v2_failed": [k for k, v in v2_sc["tests"].items() if not v["passed"]],
        }

    payload: dict[str, Any] = {
        "seed": int(seed),
        "voynich_reference": voynich_metrics,
        "variants": out,
    }

    if int(n_seeds) > 1:
        spec_map = {k: (list(src), n_sec, line_m) for k, _, src, n_sec, line_m in specs}
        state = {"specs": spec_map, "voynich_metrics": voynich_metrics}
        tasks = [(k, s) for k, _, _, _, _ in specs for s in range(int(n_seeds))]
        w = max(1, int(workers))
        if w == 1 or len(tasks) <= 1:
            _init_opt_worker(state)
            flat = [_naibbe_seed_worker(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=w, initializer=_init_opt_worker, initargs=(state,)) as pool:
                flat = list(pool.map(_naibbe_seed_worker, tasks, chunksize=8))

        summary: dict[str, Any] = {}
        step = int(n_seeds)
        stat_keys = ("v1_passed", "v2_passed", "v2_z_distance", "excess_page_mi", "excess_boundary_mi", "h2_cond", "pos_rigidity")
        for idx, (key, label, _, n_sec, line_m) in enumerate(specs):
            recs = flat[idx * step : (idx + 1) * step]
            stats: dict[str, dict[str, float]] = {}
            for sk in stat_keys:
                arr = np.array([float(r[sk]) for r in recs], dtype=np.float64)
                lo, hi = np.percentile(arr, [2.5, 97.5])
                stats[sk] = {
                    "mean": round(float(arr.mean()), 5),
                    "std": round(float(arr.std(ddof=1)) if step > 1 else 0.0, 5),
                    "ci95_low": round(float(lo), 5),
                    "ci95_high": round(float(hi), 5),
                    "min": round(float(arr.min()), 5),
                    "max": round(float(arr.max()), 5),
                }
            fc: Counter[str] = Counter()
            for r in recs:
                for fk in r["v2_failed"]:
                    fc[fk] += 1
            summary[key] = {
                "label": label,
                "n_seeds": step,
                "section_decks": n_sec,
                "line_end_m_prob": line_m,
                "stats": stats,
                "failure_breakdown": {
                    fk: {"fail_count": int(cnt), "fail_rate": round(float(cnt / step), 6)}
                    for fk, cnt in fc.most_common()
                },
            }
        payload["multi_seed_summary"] = {
            "n_seeds": step,
            "variants": summary,
        }

    return payload


def _find_corpus(filename: str) -> Path:
    candidates = [
        Path("data/corpora") / filename,
        Path(__file__).resolve().parents[2] / "data/corpora" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not locate data/corpora/{filename}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run adversarial evolution and Naibbe stress tests.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--restarts", type=int, default=12)
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--crn-k", type=int, default=3)
    parser.add_argument("--eval-seeds", type=int, default=1000)
    parser.add_argument("--ablation-seeds", type=int, default=200)
    parser.add_argument("--naibbe-seeds", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    voy_parsed = parse_voynich_ivtff(_find_corpus("voynich_ZL3b-n.txt"))
    voy_metrics = compute_all_metrics(voy_parsed["words"], lines=voy_parsed["lines"], seed=args.seed)

    eval_seed_range = tuple(range(10000, 10000 + args.eval_seeds))
    ablation_seed_range = tuple(range(20000, 20000 + args.ablation_seeds))

    v1_redteam = run_adversarial_evolution(
        voy_metrics,
        tolerances=CORE_TOLERANCES,
        n_generations=min(args.generations, 15),
        pop_size=min(args.pop_size, 16),
        seed=args.seed,
        n_restarts=min(args.restarts, 4),
        crn_k=args.crn_k,
        eval_seeds=eval_seed_range[: min(200, len(eval_seed_range))],
        workers=args.workers,
    )
    v2_redteam = run_adversarial_evolution(
        voy_metrics,
        tolerances=V2_TOLERANCES,
        n_generations=args.generations,
        pop_size=args.pop_size,
        seed=args.seed,
        n_restarts=args.restarts,
        crn_k=args.crn_k,
        eval_seeds=eval_seed_range,
        ablation_seeds=ablation_seed_range,
        workers=args.workers,
    )

    payload = {
        **v2_redteam,
        "v1_redteam_breakthrough": {
            "config": v1_redteam["config"],
            "best_evolved_full": v1_redteam["best_evolved_full"],
            "multi_seed": v1_redteam["multi_seed"],
        },
    }

    out_path = Path("results/adversarial_evolution.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    latin_w = parse_plain_text(_find_corpus("latin.txt"), max_words=TARGET_WORDS)["words"]
    italian_w = parse_plain_text(_find_corpus("italian.txt"), max_words=TARGET_WORDS)["words"]
    naibbe_stress = run_naibbe_stress_test(
        latin_w,
        italian_w,
        voy_metrics,
        seed=args.seed,
        n_seeds=args.naibbe_seeds,
        workers=args.workers,
    )
    naibbe_path = Path("results/naibbe_stress_test.json")
    naibbe_path.write_text(json.dumps(naibbe_stress, indent=2) + "\n", encoding="utf-8")

    v1_best = v1_redteam["best_evolved_full"]["score"]
    v1_ms = v1_redteam["multi_seed"]
    print(
        f"=== Stage 1: Red-Team vs v1 (10-test) ===\n"
        f"Best(seed={args.seed}): {v1_best['passed_count']}/10 (z={v1_best['z_distance']:.4f}) | "
        f"{v1_ms['n_seeds']}-seed: {v1_ms['passed_mean']:.2f}±{v1_ms['passed_std']:.2f}/10 "
        f"(min={v1_ms['passed_min']}, max={v1_ms['passed_max']}, z={v1_ms['z_mean']:.3f})"
    )

    v2_best = v2_redteam["best_evolved_full"]["score"]
    v2_ms = v2_redteam["multi_seed"]
    print(
        f"\n=== Stage 2: Red-Team vs v2 (14-test, {args.restarts} restarts) ===\n"
        f"Best(seed={args.seed}): {v2_best['passed_count']}/14 (z={v2_best['z_distance']:.4f}) | "
        f"{v2_ms['n_seeds']}-seed: {v2_ms['passed_mean']:.2f}±{v2_ms['passed_std']:.2f}/14 "
        f"(min={v2_ms['passed_min']}, max={v2_ms['passed_max']}, z={v2_ms['z_mean']:.3f})"
    )
    print(f"Saved {out_path} and {naibbe_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
