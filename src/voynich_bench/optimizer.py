"""Adversarial Evolutionary Generator for voynich-bench.

Optimizes an 8-parameter interpretable medieval text generator against the
10 core forensic tests of the Voynich Manuscript, then runs targeted ablations
to identify which structural mechanisms are strictly necessary to survive.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voynich_bench.generators import DEFAULT_WORDS_PER_LINE, TARGET_WORDS, _chunk_lines
from voynich_bench.metrics import compute_all_metrics, score_against_voynich
from voynich_bench.parser import parse_voynich_ivtff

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
}


@dataclass
class MedievalParams:
    """Eight interpretable, historically plausible knobs for medieval text synthesis."""

    n_sections: int = 6
    zipf_s: float = 1.35
    slot_rigidity_p: float = 0.88
    copy_prob: float = 0.14
    mutate_prob: float = 0.65
    exact_rep_prob: float = 0.006
    line_end_m_prob: float = 0.08
    novel_word_rate: float = 0.14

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
    """Interpretable medieval hoax/cipher generator combining:
    - Multi-section vocabulary tables (Dirichlet-differentiated slot preferences)
    - Zipf-Mandelbrot rank-frequency concentration
    - Prefix+Core(+Medial)+Suffix positional slot grammar with tunable rigidity
    - Timm-style recency-weighted self-citation and edit-distance-1 mutation
    - Explicit immediate exact repetition
    - Explicit line-end glyph substitution rule ('m')
    - Ongoing novel slot-legal word generation (Heaps' law vocabulary growth)
    """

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
        wpl = max(1, int(words_per_line))

        u_action = rng.random(n_words)
        u_copy_near = rng.random(n_words)
        u_mut = rng.random(n_words)
        u_zipf = rng.random(n_words)
        u_rigid = rng.random(n_words)
        u_line_m = rng.random(n_words)

        for t in range(n_words):
            sec = (t // sec_block_len) % n_sec
            pw, cw, mw, sw = section_slot_weights[sec]
            lex = section_lexicons[sec]

            r = u_action[t]
            if t > 0 and r < exact_p:
                w = words[t - 1]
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

            if line_m_p > 0.0 and ((t + 1) % wpl == 0) and (u_line_m[t] < line_m_p):
                w = (w[:-1] + "m") if len(w) >= 2 else (w + "m")

            words.append(w)

        return words, _chunk_lines(words, words_per_line=wpl)


def _evaluate_params(
    params: MedievalParams,
    voynich_metrics: dict[str, float],
    n_words: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, Any], list[str]]:
    gen = ParameterizedMedievalGenerator(params)
    words, lines = gen.generate(n_words=n_words, seed=seed)
    metrics = compute_all_metrics(words, lines=lines, seed=seed)
    score = score_against_voynich(metrics, voynich_metrics)
    return metrics, score, words


def _rank_key(score: dict[str, Any]) -> tuple[int, float]:
    return (-int(score["passed_count"]), float(score["z_distance"]))


def run_ablations(
    best_params: MedievalParams,
    voynich_metrics: dict[str, float],
    n_words: int = TARGET_WORDS,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 4 targeted ablations on the best evolved genome to isolate necessary mechanisms."""
    ablation_specs: dict[str, tuple[str, MedievalParams]] = {
        "no_multisection": (
            "Turn OFF multi-section switching (n_sections=1)",
            MedievalParams(**{**asdict(best_params), "n_sections": 1}),
        ),
        "no_self_citation": (
            "Turn OFF self-citation lookback (copy_prob=0.0)",
            MedievalParams(**{**asdict(best_params), "copy_prob": 0.0}),
        ),
        "no_line_end_rule": (
            "Turn OFF line-end glyph rule (line_end_m_prob=0.0)",
            MedievalParams(**{**asdict(best_params), "line_end_m_prob": 0.0}),
        ),
        "no_slot_rigidity": (
            "Turn OFF slot rigidity -> random chars (slot_rigidity_p=0.0)",
            MedievalParams(**{**asdict(best_params), "slot_rigidity_p": 0.0}),
        ),
    }

    results: dict[str, Any] = {}
    for key, (desc, ablated_params) in ablation_specs.items():
        metrics, score, words = _evaluate_params(
            ablated_params, voynich_metrics, n_words=n_words, seed=seed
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
    n_generations: int = 12,
    pop_size: int = 12,
    seed: int = 42,
    search_words: int = 20000,
    full_words: int = TARGET_WORDS,
) -> dict[str, Any]:
    """Run elitist evolutionary strategy (top-3 elites + Gaussian mutation + exploration)."""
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

        for idx, cand in enumerate(to_eval):
            metrics, score, _ = _evaluate_params(
                cand, voynich_metrics, n_words=search_words, seed=seed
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
        best_params, voynich_metrics, n_words=full_words, seed=seed
    )

    ablation = run_ablations(best_params, voynich_metrics, n_words=full_words, seed=seed)

    elapsed = time.perf_counter() - t_start

    return {
        "voynich_reference": voynich_metrics,
        "config": {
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
            "params": best_params.to_dict(),
            "sample_text": " ".join(full_words_list[:25]),
        },
        "ablation": ablation,
    }


def _find_voynich_path() -> Path:
    candidates = [
        Path("data/corpora/voynich_ZL3b-n.txt"),
        Path(__file__).resolve().parents[2] / "data/corpora/voynich_ZL3b-n.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not locate data/corpora/voynich_ZL3b-n.txt")


def main() -> int:
    voy_path = _find_voynich_path()
    voy_parsed = parse_voynich_ivtff(voy_path)
    voy_metrics = compute_all_metrics(voy_parsed["words"], lines=voy_parsed["lines"], seed=42)

    result = run_adversarial_evolution(
        voy_metrics,
        n_generations=12,
        pop_size=12,
        seed=42,
    )

    out_path = Path("results/adversarial_evolution.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("=== Adversarial Evolutionary Trajectory ===")
    for row in result["trajectory"]:
        print(
            f"Gen {row['generation']:2d}: pass={row['best_passed_count']:2d}/10 "
            f"({row['best_survival_score']:5.1f}%) | z={row['best_z_distance']:.4f} | "
            f"sec={row['params']['n_sections']} zipf={row['params']['zipf_s']:.2f} "
            f"rig={row['params']['slot_rigidity_p']:.2f} copy={row['params']['copy_prob']:.2f} "
            f"mut={row['params']['mutate_prob']:.2f} ex={row['params']['exact_rep_prob']:.4f} "
            f"endM={row['params']['line_end_m_prob']:.2f} nov={row['params']['novel_word_rate']:.2f}"
        )

    best = result["best_evolved_full"]
    sc = best["score"]
    full_n = result["config"]["full_words"]
    print(
        f"\n=== Best Evolved Full ({full_n:,} words) ===\n"
        f"Score: {sc['passed_count']}/{sc['total_tests']} ({sc['survival_score']:.1f}%) | "
        f"z_distance={sc['z_distance']:.4f} | elapsed={result['config']['elapsed_seconds']}s"
    )
    print(f"Sample (25 words): {best['sample_text']}")
    for k, v in sc["tests"].items():
        status = "PASS" if v["passed"] else "FAIL"
        print(
            f"  {k:<22} cand={v['candidate']:7.3f}  voy={v['voynich']:7.3f}  "
            f"rule={v['rule']:<6}  norm_d={v['norm_distance']:.3f}  [{status}]"
        )

    print(f"\n=== Ablation Study ({full_n:,} words) ===")
    for name, ab in result["ablation"].items():
        print(
            f"  {name:<18} pass={ab['passed_count']:2d}/10 ({ab['survival_score']:5.1f}%) "
            f"| z={ab['z_distance']:.4f} | failed={ab['failed_tests']}"
        )

    print(f"\nSaved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
