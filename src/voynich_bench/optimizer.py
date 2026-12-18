"""Adversarial Evolutionary Generator and Naibbe Stress Tests for voynich-bench.

Optimizes an interpretable medieval text generator against both the v1 (10-test)
and v2 (14-test) forensic suites, runs multi-seed generalization checks, and
executes targeted ablations and Naibbe cipher stress tests.
"""

from __future__ import annotations

import json
import time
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


def _rank_key(score: dict[str, Any]) -> tuple[int, float]:
    return (-int(score["passed_count"]), float(score["z_distance"]))


def evaluate_multi_seed(
    params: MedievalParams,
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]],
    n_words: int = TARGET_WORDS,
    seeds: Sequence[int] = tuple(range(10)),
) -> dict[str, Any]:
    """Evaluate a fixed genome across multiple independent seeds to measure generalization."""
    runs: list[dict[str, Any]] = []
    passed_list: list[int] = []
    z_list: list[float] = []
    for s in seeds:
        _, sc, _ = _evaluate_params(params, voynich_metrics, n_words=n_words, seed=int(s), tolerances=tolerances)
        passed = int(sc["passed_count"])
        z = float(sc["z_distance"])
        failed = [k for k, v in sc["tests"].items() if not v["passed"]]
        passed_list.append(passed)
        z_list.append(z)
        runs.append({"seed": int(s), "passed_count": passed, "z_distance": round(z, 4), "failed_tests": failed})

    p_arr = np.array(passed_list, dtype=float)
    z_arr = np.array(z_list, dtype=float)
    return {
        "n_seeds": len(seeds),
        "total_tests": len(tolerances),
        "passed_mean": round(float(p_arr.mean()), 3),
        "passed_std": round(float(p_arr.std(ddof=1)) if len(p_arr) > 1 else 0.0, 3),
        "passed_min": int(p_arr.min()),
        "passed_max": int(p_arr.max()),
        "z_mean": round(float(z_arr.mean()), 4),
        "z_std": round(float(z_arr.std(ddof=1)) if len(z_arr) > 1 else 0.0, 4),
        "runs": runs,
    }


def run_ablations(
    best_params: MedievalParams,
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
    n_words: int = TARGET_WORDS,
    seed: int = 42,
) -> dict[str, Any]:
    """Run targeted mechanism ablations on the evolved genome."""
    ablation_specs: dict[str, tuple[str, MedievalParams]] = {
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

    results: dict[str, Any] = {}
    for key, (desc, ablated_params) in ablation_specs.items():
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


def run_adversarial_evolution(
    voynich_metrics: dict[str, float],
    tolerances: Mapping[str, tuple[Any, ...]] = V2_TOLERANCES,
    n_generations: int = 12,
    pop_size: int = 12,
    seed: int = 42,
    search_words: int = 20000,
    full_words: int = TARGET_WORDS,
    eval_seeds: Sequence[int] = tuple(range(10)),
) -> dict[str, Any]:
    """Run elitist evolutionary strategy with multi-seed verification and ablations."""
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    population: list[MedievalParams] = [MedievalParams()]
    while len(population) < pop_size:
        population.append(MedievalParams.random(rng))

    trajectory: list[dict[str, Any]] = []
    elites: list[tuple[MedievalParams, dict[str, float], dict[str, Any]]] = []

    for gen in range(n_generations):
        evaluated: list[tuple[MedievalParams, dict[str, float], dict[str, Any]]] = []
        if gen == 0:
            to_eval = population
        else:
            evaluated.extend(elites)
            to_eval = population

        for cand in to_eval:
            metrics, score, _ = _evaluate_params(
                cand, voynich_metrics, n_words=search_words, seed=seed, tolerances=tolerances
            )
            evaluated.append((cand, metrics, score))

        evaluated.sort(key=lambda item: _rank_key(item[2]))
        elites = evaluated[:3]
        best_p, _, best_sc = elites[0]

        trajectory.append(
            {
                "generation": gen,
                "best_z_distance": round(float(best_sc["z_distance"]), 6),
                "best_passed_count": int(best_sc["passed_count"]),
                "best_survival_score": float(best_sc["survival_score"]),
                "params": best_p.to_dict(),
            }
        )

        n_offspring = max(1, pop_size - len(elites))
        n_explore = min(2, n_offspring)
        n_mutate = n_offspring - n_explore
        sigma = 0.22 * (0.86 ** gen)

        next_pop: list[MedievalParams] = []
        for i in range(n_mutate):
            parent = elites[i % len(elites)][0]
            next_pop.append(parent.mutated(rng, scale=sigma))
        for _ in range(n_explore):
            next_pop.append(MedievalParams.random(rng))
        population = next_pop

    best_params = elites[0][0]
    full_metrics, full_score, full_words_list = _evaluate_params(
        best_params, voynich_metrics, n_words=full_words, seed=seed, tolerances=tolerances
    )
    v1_score = score_against_voynich(full_metrics, voynich_metrics, tolerances=CORE_TOLERANCES)
    multi_seed = evaluate_multi_seed(best_params, voynich_metrics, tolerances=tolerances, n_words=full_words, seeds=eval_seeds)
    ablation = run_ablations(best_params, voynich_metrics, tolerances=tolerances, n_words=full_words, seed=seed)
    elapsed = time.perf_counter() - t_start

    return {
        "voynich_reference": voynich_metrics,
        "config": {
            "n_tests": len(tolerances),
            "n_generations": n_generations,
            "pop_size": pop_size,
            "seed": seed,
            "search_words": search_words,
            "full_words": full_words,
            "elapsed_seconds": round(elapsed, 2),
        },
        "trajectory": trajectory,
        "best_evolved_full": {
            "metrics": full_metrics,
            "score": full_score,
            "v1_score": v1_score,
            "params": best_params.to_dict(),
            "sample_text": " ".join(full_words_list[:25]),
        },
        "multi_seed": multi_seed,
        "ablation": ablation,
    }


def run_naibbe_stress_test(
    latin_words: Sequence[str],
    italian_words: Sequence[str],
    voynich_metrics: dict[str, float],
    seed: int = 42,
) -> dict[str, Any]:
    """Stress-test Greshko's Naibbe cipher under section-switched decks and line-end rules."""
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
    return {"seed": seed, "voynich_reference": voynich_metrics, "variants": out}


def _find_corpus(filename: str) -> Path:
    candidates = [
        Path("data/corpora") / filename,
        Path(__file__).resolve().parents[2] / "data/corpora" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not locate data/corpora/{filename}")


def main() -> int:
    voy_parsed = parse_voynich_ivtff(_find_corpus("voynich_ZL3b-n.txt"))
    voy_metrics = compute_all_metrics(voy_parsed["words"], lines=voy_parsed["lines"], seed=42)

    v1_redteam = run_adversarial_evolution(
        voy_metrics,
        tolerances=CORE_TOLERANCES,
        n_generations=12,
        pop_size=12,
        seed=42,
    )
    v2_redteam = run_adversarial_evolution(
        voy_metrics,
        tolerances=V2_TOLERANCES,
        n_generations=12,
        pop_size=12,
        seed=42,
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
    naibbe_stress = run_naibbe_stress_test(latin_w, italian_w, voy_metrics, seed=42)
    naibbe_path = Path("results/naibbe_stress_test.json")
    naibbe_path.write_text(json.dumps(naibbe_stress, indent=2) + "\n", encoding="utf-8")

    v1_best = v1_redteam["best_evolved_full"]["score"]
    v1_ms = v1_redteam["multi_seed"]
    print(
        f"=== Stage 1: Red-Team vs v1 (10-test) ===\n"
        f"Best: {v1_best['passed_count']}/10 (z={v1_best['z_distance']:.4f}) | "
        f"10-seed: {v1_ms['passed_mean']:.2f}±{v1_ms['passed_std']:.2f}/10 (min={v1_ms['passed_min']}, max={v1_ms['passed_max']}, z={v1_ms['z_mean']:.3f})"
    )

    v2_best = v2_redteam["best_evolved_full"]["score"]
    v2_ms = v2_redteam["multi_seed"]
    print(
        f"\n=== Stage 2: Red-Team vs v2 (14-test) ===\n"
        f"Best: {v2_best['passed_count']}/14 (z={v2_best['z_distance']:.4f}) | "
        f"10-seed: {v2_ms['passed_mean']:.2f}±{v2_ms['passed_std']:.2f}/14 (min={v2_ms['passed_min']}, max={v2_ms['passed_max']}, z={v2_ms['z_mean']:.3f})"
    )
    for k, v in v2_best["tests"].items():
        status = "PASS" if v["passed"] else "FAIL"
        print(f"  {k:<22} cand={v['candidate']:7.3f}  voy={v['voynich']:7.3f}  rule={v['rule']:<6}  [{status}]")

    print("\n=== v2 Ablations ===")
    for name, ab in v2_redteam["ablation"].items():
        print(f"  {name:<22} {ab['passed_count']:2d}/14 | z={ab['z_distance']:.3f} | failed={ab['failed_tests']}")

    print("\n=== Naibbe Stress Test (v1 / v2) ===")
    for k, v in naibbe_stress["variants"].items():
        print(
            f"  {v['label']:<36} v1={v['v1_score']['passed_count']:2d}/10 (z={v['v1_score']['z_distance']:.2f}) | "
            f"v2={v['v2_score']['passed_count']:2d}/14 (z={v['v2_score']['z_distance']:.2f}) | "
            f"ExMI={v['metrics']['excess_page_mi']:.3f} BoundMI={v['metrics']['excess_boundary_mi']:.4f}"
        )

    print(f"\nSaved {out_path} and {naibbe_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
