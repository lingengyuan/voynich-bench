#!/usr/bin/env python3
"""Resumable, deterministic multi-core orchestrator for voynich-bench v0.5.0 large-scale audit."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

from voynich_bench.calibration import compute_transcription_sensitivity, compute_voynich_calibration
from voynich_bench.generators import (
    TARGET_WORDS,
    gen_chained_markov_grille,
    gen_morph_shorthand_cipher,
    gen_morph_shorthand_finnish,
    gen_naibbe_cipher,
)
from voynich_bench.heldout import (
    compute_heldout_audit,
    compute_voynich_heldout_confounders,
    evaluate_chained_grille_multiseed,
    evaluate_generator_heldout_multiseed,
)
from voynich_bench.metrics import CORE_TOLERANCES, V2_TOLERANCES, compute_all_metrics, score_against_voynich
from voynich_bench.optimizer import run_adversarial_evolution, run_naibbe_stress_test
from voynich_bench.parser import parse_plain_text, parse_voynich_ivtff


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_valid_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _run_stage_calibrate(
    voy_parsed: dict[str, Any],
    corpora_dir: Path,
    results_dir: Path,
    ckpt_dir: Path,
    cfg: dict[str, Any],
    workers: int,
    resume: bool,
) -> dict[str, Any]:
    ckpt = ckpt_dir / "calibrate_stage.json"
    if resume:
        cached = _load_valid_json(ckpt)
        if cached and cached.get("config", {}).get("n_permutations") == cfg["n_permutations"] and cached.get("config", {}).get("n_bootstrap") == cfg["n_bootstrap"]:
            print(f"[calibrate] resuming from valid checkpoint {ckpt}")
            _atomic_write_json(results_dir / "calibration_bootstrap.json", cached)
            return cached

    t0 = time.perf_counter()
    calib = compute_voynich_calibration(
        voy_parsed,
        n_bootstrap=cfg["n_bootstrap"],
        n_subsamples=cfg["n_subsamples"],
        n_permutations=cfg["n_permutations"],
        n_stratified_permutations=cfg["n_stratified_permutations"],
        seed=cfg["seed"],
        workers=workers,
    )
    calib["execution_meta"] = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "workers": int(workers),
        "mode": cfg["mode"],
    }
    _atomic_write_json(ckpt, calib)
    _atomic_write_json(results_dir / "calibration_bootstrap.json", calib)

    # Also refresh transcription sensitivity for completeness
    eva_contenders: dict[str, tuple[list[str], list[list[str]]]] = {}
    natural_baselines: dict[str, dict[str, float]] = {}
    voy_path = (corpora_dir / "voynich_ZL3b-n.txt").resolve()
    for txt in sorted(corpora_dir.glob("*.txt")):
        if txt.resolve() == voy_path:
            continue
        p = parse_plain_text(txt, max_words=TARGET_WORDS)
        natural_baselines[txt.stem] = compute_all_metrics(p["words"], lines=p["lines"], seed=cfg["seed"])
        if txt.stem == "latin":
            eva_contenders["naibbe_cipher_latin"] = gen_naibbe_cipher(p["words"], seed=cfg["seed"])
        elif txt.stem == "italian":
            eva_contenders["naibbe_cipher_italian"] = gen_naibbe_cipher(p["words"], seed=cfg["seed"])
    sens = compute_transcription_sensitivity(
        voy_parsed, eva_contenders=eva_contenders, natural_baselines=natural_baselines, seed=cfg["seed"]
    )
    _atomic_write_json(results_dir / "transcription_sensitivity.json", sens)

    p_pg = calib["permutation_tests"]["excess_page_mi"]
    p_bd = calib["permutation_tests"]["excess_boundary_mi"]
    outside_fh = [k for k, v in calib["subsample_folio_half"].items() if not v["full_in_ci95"]]
    outside_qh = [k for k, v in calib["subsample_quire_half"].items() if not v["full_in_ci95"]]
    print(
        f"[calibrate] done in {calib['execution_meta']['elapsed_seconds']}s | "
        f"PageMI p={p_pg['p_value']:.2e} (z={p_pg['z_score']:.1f}) | "
        f"BoundMI p={p_bd['p_value']:.2e} (z={p_bd['z_score']:.1f}) | "
        f"outside CI95: folio_half={len(outside_fh)}/13 quire_half={len(outside_qh)}/13"
    )
    return calib


def _run_stage_audit(
    voy_parsed: dict[str, Any],
    voy_metrics: dict[str, float],
    corpora_dir: Path,
    results_dir: Path,
    ckpt_dir: Path,
    cfg: dict[str, Any],
    workers: int,
    resume: bool,
) -> dict[str, Any]:
    ckpt_sys = ckpt_dir / "audit_systems.json"
    ckpt_cg = ckpt_dir / "audit_chained_ms.json"
    ckpt_conf = ckpt_dir / "audit_voynich_conf.json"
    ckpt_gen = ckpt_dir / "audit_gen_ms.json"

    t0 = time.perf_counter()
    lat = parse_plain_text(corpora_dir / "latin.txt", max_words=TARGET_WORDS)
    ita = parse_plain_text(corpora_dir / "italian.txt", max_words=TARGET_WORDS)
    fin = parse_plain_text(corpora_dir / "finnish.txt", max_words=TARGET_WORDS)
    eng = parse_plain_text(corpora_dir / "english_herbal.txt", max_words=TARGET_WORDS)
    zhw = parse_plain_text(corpora_dir / "mandarin_pinyin_words.txt", max_words=TARGET_WORDS)

    systems = _load_valid_json(ckpt_sys) if resume else None
    if not systems or systems.get("voynich_ZL3b-n", {}).get("heldout", {}).get("n_shuffles") != cfg["n_shuffles"]:
        seed = cfg["seed"]
        hoax_w, hoax_l = gen_chained_markov_grille(n_words=TARGET_WORDS, seed=seed)
        ciph_fin_w, ciph_fin_l = gen_morph_shorthand_finnish(fin["words"], seed=seed)
        ciph_lat_w, ciph_lat_l = gen_morph_shorthand_cipher(lat["words"], seed=seed)
        nb_ita_w, nb_ita_l = gen_naibbe_cipher(ita["words"], seed=seed)
        cases = [
            ("voynich_ZL3b-n", "Voynich MS (Real)", voy_parsed["words"], voy_parsed["lines"]),
            ("chained_markov_grille", "Chained Markov-Slot Grille", hoax_w, hoax_l),
            ("morph_shorthand_finnish", "Morph Shorthand (Finnish)", ciph_fin_w, ciph_fin_l),
            ("morph_shorthand_latin", "Morph Shorthand (Latin)", ciph_lat_w, ciph_lat_l),
            ("naibbe_cipher_italian", "Naibbe Cipher (Italian)", nb_ita_w, nb_ita_l),
            ("latin", "Latin (Caesar+Virgil)", lat["words"], lat["lines"]),
            ("italian", "Italian (Divina Commedia)", ita["words"], ita["lines"]),
            ("finnish", "Finnish (Kalevala)", fin["words"], fin["lines"]),
            ("english_herbal", "English (Culpeper Herbal)", eng["words"], eng["lines"]),
            ("mandarin_pinyin_words", "Mandarin Pinyin (Words)", zhw["words"], zhw["lines"]),
        ]
        systems = {}
        for key, label, ws, ls in cases:
            m = compute_all_metrics(ws, lines=ls, seed=seed)
            sc = score_against_voynich(m, voy_metrics, tolerances=V2_TOLERANCES)
            h = compute_heldout_audit(ws, ls, seed=seed, n_shuffles=cfg["n_shuffles"], workers=workers)
            systems[key] = {
                "label": label,
                "v2_passed": sc["passed_count"],
                "v2_total": sc["total_tests"],
                "v2_z_distance": sc["z_distance"],
                "heldout": h,
            }
        _atomic_write_json(ckpt_sys, systems)
        print(f"[audit] systems ({len(systems)} x {cfg['n_shuffles']} shuffles) checkpointed")
    else:
        print(f"[audit] resumed systems from {ckpt_sys}")

    chained_ms = _load_valid_json(ckpt_cg) if resume else None
    if not chained_ms or chained_ms.get("n_seeds") != cfg["chained_seeds"]:
        chained_ms = evaluate_chained_grille_multiseed(
            voy_metrics, seeds=tuple(range(cfg["chained_seeds"])), n_words=TARGET_WORDS, workers=workers
        )
        _atomic_write_json(ckpt_cg, chained_ms)
        print(
            f"[audit] chained_grille {chained_ms['n_seeds']}-seed checkpointed: "
            f"14/14={chained_ms['perfect_14_count']}/{chained_ms['n_seeds']} "
            f"({chained_ms['perfect_14_rate']*100:.2f}%, 95% CI [{chained_ms['perfect_14_ci95_low']*100:.2f}%, {chained_ms['perfect_14_ci95_high']*100:.2f}%])"
        )
    else:
        print(f"[audit] resumed chained_ms from {ckpt_cg}")

    voy_conf = _load_valid_json(ckpt_conf) if resume else None
    if not voy_conf or voy_conf.get("n_subsamples") != cfg["voynich_heldout_subsamples"]:
        voy_conf = compute_voynich_heldout_confounders(
            voy_parsed, n_subsamples=cfg["voynich_heldout_subsamples"], seed=cfg["seed"], workers=workers
        )
        _atomic_write_json(ckpt_conf, voy_conf)
        print(f"[audit] voynich confounders ({cfg['voynich_heldout_subsamples']} half-samples) checkpointed")
    else:
        print(f"[audit] resumed voynich_confounders from {ckpt_conf}")

    gen_ms = _load_valid_json(ckpt_gen) if resume else None
    if not gen_ms or gen_ms.get("chained_markov_grille", {}).get("n_seeds") != cfg["gen_heldout_seeds"]:
        gen_ms = evaluate_generator_heldout_multiseed(
            lat["words"],
            ita["words"],
            fin["words"],
            n_seeds=cfg["gen_heldout_seeds"],
            n_shuffles=min(cfg["n_shuffles"], 30),
            n_words=TARGET_WORDS,
            workers=workers,
        )
        _atomic_write_json(ckpt_gen, gen_ms)
        print(f"[audit] generator held-out multiseed (4 x {cfg['gen_heldout_seeds']} seeds) checkpointed")
    else:
        print(f"[audit] resumed generator_multiseed_heldout from {ckpt_gen}")

    payload = {
        "seed": cfg["seed"],
        "n_shuffles": cfg["n_shuffles"],
        "execution_meta": {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "workers": int(workers),
            "mode": cfg["mode"],
        },
        "chained_grille_multiseed": chained_ms,
        "voynich_confounders": voy_conf,
        "generator_multiseed_heldout": gen_ms,
        "systems": systems,
    }
    _atomic_write_json(results_dir / "heldout_audit.json", payload)
    print(f"[audit] complete in {payload['execution_meta']['elapsed_seconds']}s")
    return payload


def _run_stage_optimizer(
    voy_metrics: dict[str, float],
    results_dir: Path,
    ckpt_dir: Path,
    cfg: dict[str, Any],
    workers: int,
    resume: bool,
) -> dict[str, Any]:
    ckpt_v1 = ckpt_dir / "opt_v1.json"
    ckpt_v2 = ckpt_dir / "opt_v2.json"
    t0 = time.perf_counter()

    eval_seeds = tuple(range(10000, 10000 + cfg["opt_eval_seeds"]))
    ablation_seeds = tuple(range(20000, 20000 + cfg["opt_ablation_seeds"]))

    v1 = _load_valid_json(ckpt_v1) if resume else None
    if not v1 or v1.get("config", {}).get("n_restarts") != cfg["opt_v1_restarts"]:
        v1 = run_adversarial_evolution(
            voy_metrics,
            tolerances=CORE_TOLERANCES,
            n_generations=cfg["opt_v1_generations"],
            pop_size=cfg["opt_v1_pop_size"],
            seed=cfg["seed"],
            n_restarts=cfg["opt_v1_restarts"],
            crn_k=cfg["opt_crn_k"],
            eval_seeds=eval_seeds[: min(200, len(eval_seeds))],
            workers=workers,
        )
        _atomic_write_json(ckpt_v1, v1)
        print(
            f"[optimizer:v1] done: best(seed=42)={v1['best_evolved_full']['score']['passed_count']}/10 | "
            f"{v1['multi_seed']['n_seeds']}-seed mean={v1['multi_seed']['passed_mean']:.2f}/10 (max={v1['multi_seed']['passed_max']})"
        )
    else:
        print(f"[optimizer:v1] resumed from {ckpt_v1}")

    v2 = _load_valid_json(ckpt_v2) if resume else None
    if not v2 or v2.get("config", {}).get("n_restarts") != cfg["opt_restarts"] or v2.get("config", {}).get("n_eval_seeds") != cfg["opt_eval_seeds"]:
        v2 = run_adversarial_evolution(
            voy_metrics,
            tolerances=V2_TOLERANCES,
            n_generations=cfg["opt_generations"],
            pop_size=cfg["opt_pop_size"],
            seed=cfg["seed"],
            n_restarts=cfg["opt_restarts"],
            crn_k=cfg["opt_crn_k"],
            eval_seeds=eval_seeds,
            ablation_seeds=ablation_seeds,
            workers=workers,
        )
        _atomic_write_json(ckpt_v2, v2)
        ms = v2["multi_seed"]
        print(
            f"[optimizer:v2] done in {v2['config']['elapsed_seconds']}s: "
            f"best(seed=42)={v2['best_evolved_full']['score']['passed_count']}/14 | "
            f"{ms['n_seeds']}-seed mean={ms['passed_mean']:.2f}±{ms['passed_std']:.2f}/14 "
            f"(min={ms['passed_min']}, max={ms['passed_max']}, z={ms['z_mean']:.3f})"
        )
    else:
        print(f"[optimizer:v2] resumed from {ckpt_v2}")

    payload = {
        **v2,
        "execution_meta": {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "workers": int(workers),
            "mode": cfg["mode"],
        },
        "v1_redteam_breakthrough": {
            "config": v1["config"],
            "best_evolved_full": v1["best_evolved_full"],
            "multi_seed": v1["multi_seed"],
        },
    }
    _atomic_write_json(results_dir / "adversarial_evolution.json", payload)
    return payload


def _run_stage_naibbe(
    voy_metrics: dict[str, float],
    corpora_dir: Path,
    results_dir: Path,
    ckpt_dir: Path,
    cfg: dict[str, Any],
    workers: int,
    resume: bool,
) -> dict[str, Any]:
    ckpt = ckpt_dir / "naibbe_stage.json"
    if resume:
        cached = _load_valid_json(ckpt)
        if cached and cached.get("multi_seed_summary", {}).get("n_seeds") == cfg["naibbe_seeds"]:
            print(f"[naibbe] resumed from {ckpt}")
            _atomic_write_json(results_dir / "naibbe_stress_test.json", cached)
            return cached

    t0 = time.perf_counter()
    lat_w = parse_plain_text(corpora_dir / "latin.txt", max_words=TARGET_WORDS)["words"]
    ita_w = parse_plain_text(corpora_dir / "italian.txt", max_words=TARGET_WORDS)["words"]
    payload = run_naibbe_stress_test(
        lat_w,
        ita_w,
        voy_metrics,
        seed=cfg["seed"],
        n_seeds=cfg["naibbe_seeds"],
        workers=workers,
    )
    payload["execution_meta"] = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "workers": int(workers),
        "mode": cfg["mode"],
    }
    _atomic_write_json(ckpt, payload)
    _atomic_write_json(results_dir / "naibbe_stress_test.json", payload)
    print(f"[naibbe] done in {payload['execution_meta']['elapsed_seconds']}s (6 variants x {cfg['naibbe_seeds']} seeds)")
    return payload


def _build_config(smoke: bool, seed: int) -> dict[str, Any]:
    if smoke:
        return {
            "mode": "smoke",
            "seed": seed,
            "n_bootstrap": 12,
            "n_subsamples": 12,
            "n_permutations": 40,
            "n_stratified_permutations": 20,
            "n_shuffles": 20,
            "chained_seeds": 8,
            "voynich_heldout_subsamples": 12,
            "gen_heldout_seeds": 6,
            "opt_restarts": 2,
            "opt_generations": 3,
            "opt_pop_size": 6,
            "opt_crn_k": 2,
            "opt_eval_seeds": 8,
            "opt_ablation_seeds": 4,
            "opt_v1_restarts": 1,
            "opt_v1_generations": 2,
            "opt_v1_pop_size": 6,
            "naibbe_seeds": 4,
        }
    return {
        "mode": "full_v05",
        "seed": seed,
        "n_bootstrap": 10000,
        "n_subsamples": 10000,
        "n_permutations": 100000,
        "n_stratified_permutations": 10000,
        "n_shuffles": 1000,
        "chained_seeds": 2000,
        "voynich_heldout_subsamples": 500,
        "gen_heldout_seeds": 500,
        "opt_restarts": 12,
        "opt_generations": 25,
        "opt_pop_size": 20,
        "opt_crn_k": 3,
        "opt_eval_seeds": 1000,
        "opt_ablation_seeds": 200,
        "opt_v1_restarts": 4,
        "opt_v1_generations": 15,
        "opt_v1_pop_size": 16,
        "naibbe_seeds": 500,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run voynich-bench v0.5.0 large-scale audit.")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes.")
    parser.add_argument("--smoke", action="store_true", help="Run fast end-to-end smoke configuration.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing stage checkpoints.")
    parser.add_argument("--stage", choices=["all", "calibrate", "audit", "optimizer", "naibbe"], default="all")
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "results" / "checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = _build_config(smoke=args.smoke, seed=args.seed)
    corpora_dir = ROOT / "data" / "corpora"
    results_dir = Path(args.results_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    voy_parsed = parse_voynich_ivtff(corpora_dir / "voynich_ZL3b-n.txt")
    voy_metrics = compute_all_metrics(voy_parsed["words"], lines=voy_parsed["lines"], seed=args.seed)

    t_all = time.perf_counter()
    if args.stage in ("all", "calibrate"):
        _run_stage_calibrate(voy_parsed, corpora_dir, results_dir, ckpt_dir, cfg, args.workers, args.resume)
    if args.stage in ("all", "audit"):
        _run_stage_audit(voy_parsed, voy_metrics, corpora_dir, results_dir, ckpt_dir, cfg, args.workers, args.resume)
    if args.stage in ("all", "optimizer"):
        _run_stage_optimizer(voy_metrics, results_dir, ckpt_dir, cfg, args.workers, args.resume)
    if args.stage in ("all", "naibbe"):
        _run_stage_naibbe(voy_metrics, corpora_dir, results_dir, ckpt_dir, cfg, args.workers, args.resume)

    print(f"\n[run_v05_audit] stage={args.stage} mode={cfg['mode']} finished in {time.perf_counter() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
