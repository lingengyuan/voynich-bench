#!/usr/bin/env python3
"""Run the voynich-bench v0.6.0 methodological frontier audits cleanly.

Produces:
  - results/representation_robustness.json  (5 IVTFF/segmentation representations)
  - results/residual_audit.json             (alphabet-blind multi-scale residuals + AUC_internal + historical MS controls + 3A red-team patch)
  - results/cipher_frontier.json            (100% lossless round-trip + lossy Abjad Rate-Length-Ambiguity Pareto frontier)
  - updates results/heldout_audit.json      (appends physical char-width fair line-wrapping audit preserving all v0.5 multi-seed data)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from voynich_bench.cipher_frontier import run_cipher_frontier
from voynich_bench.generators import gen_chained_markov_grille, gen_naibbe_cipher
from voynich_bench.heldout import compute_char_wrap_fair_audit
from voynich_bench.parser import parse_voynich_ivtff
from voynich_bench.representation import run_representation_robustness
from voynich_bench.residuals import load_line_corpus, run_residual_audit


def _load_plain(path: Path, n_words: int = 38982) -> list[str]:
    return re.findall(r"[a-z]+", path.read_text(encoding="utf-8", errors="replace").lower())[:n_words]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run voynich-bench v0.6.0 methodological frontier audits.")
    parser.add_argument("--corpora-dir", default=str(ROOT / "data" / "corpora"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    corpora_dir = Path(args.corpora_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Multi-representation robustness
    t1 = time.perf_counter()
    rep = run_representation_robustness(
        corpora_dir / "voynich_ZL3b-n.txt", seed=args.seed, n_shuffles=100, workers=args.workers
    )
    (results_dir / "representation_robustness.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[1/4] representation_robustness.json saved ({time.perf_counter()-t1:.1f}s) | fragile={rep['fragile_metrics']}")

    # 2. Alphabet-blind multi-scale residual audit + historical manuscript controls + 3A red-team diagnostic
    t2 = time.perf_counter()
    res = run_residual_audit(corpora_dir, seed=args.seed)
    (results_dir / "residual_audit.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    top3 = ", ".join(f"{r['feature']}(AUC={r['auc_vs_chained_grille']:.3f}/int={r['auc_internal_odd_even']:.3f})" for r in res["top_discriminative_residuals"][:3])
    print(f"[2/4] residual_audit.json saved ({time.perf_counter()-t2:.1f}s) | top3={top3}")

    # 3. Information-theoretic cipher Rate-Length-Ambiguity Pareto frontier
    t3 = time.perf_counter()
    cf = run_cipher_frontier(corpora_dir, seed=args.seed)
    (results_dir / "cipher_frontier.json").write_text(json.dumps(cf, indent=2) + "\n", encoding="utf-8")
    print(f"[3/4] cipher_frontier.json saved ({time.perf_counter()-t3:.1f}s) | languages={list(cf['languages'].keys())}")

    # 4. Physical character-width greedy wrapping fair control (merged into results/heldout_audit.json)
    t4 = time.perf_counter()
    parsed = parse_voynich_ivtff(corpora_dir / "voynich_ZL3b-n.txt")
    lat_w = _load_plain(corpora_dir / "latin.txt")
    ita_w = _load_plain(corpora_dir / "italian.txt")
    eng_w = _load_plain(corpora_dir / "english_herbal.txt")
    cg_w, cg_l = gen_chained_markov_grille(38982, seed=args.seed)
    nb_w, nb_l = gen_naibbe_cipher(ita_w, seed=args.seed)

    wrap_systems = {
        "voynich_ZL3b-n": ("Voynich MS 408 (Real, 15c)", parsed["words"], parsed["lines"], True),
        "chained_markov_grille": ("Chained Markov Grille (14/14)", cg_w, cg_l, False),
        "naibbe_cipher_italian": ("Naibbe Cipher (Italian)", nb_w, nb_l, False),
        "latin": ("Latin (Classical)", lat_w, [lat_w[i : i + 7] for i in range(0, len(lat_w), 7)], False),
        "italian": ("Italian (Dante)", ita_w, [ita_w[i : i + 7] for i in range(0, len(ita_w), 7)], False),
        "english_herbal": ("English (Culpeper Herbal)", eng_w, [eng_w[i : i + 7] for i in range(0, len(eng_w), 7)], False),
    }
    cremma_p = corpora_dir / "medieval_latin_cremma.txt"
    if cremma_p.exists():
        cr_w, cr_l = load_line_corpus(cremma_p, max_tokens=38982)
        wrap_systems["medieval_latin_cremma"] = ("CREMMA Medieval Latin (12-16c, Real Lines)", cr_w, cr_l, True)
    cop_de_p = corpora_dir / "copiale_plain_de.txt"
    if cop_de_p.exists():
        cd_w, cd_l = load_line_corpus(cop_de_p)
        wrap_systems["copiale_plain_de"] = ("Copiale Handwritten German (1730s, Real Lines)", cd_w, cd_l, True)

    fair_wrap = compute_char_wrap_fair_audit(wrap_systems, max_chars=43, seed=args.seed)
    ho_path = results_dir / "heldout_audit.json"
    ho_data = json.loads(ho_path.read_text(encoding="utf-8")) if ho_path.exists() else {}
    ho_data["char_wrap_fair_audit"] = fair_wrap
    ho_path.write_text(json.dumps(ho_data, indent=2) + "\n", encoding="utf-8")
    print(f"[4/4] char_wrap_fair_audit updated in heldout_audit.json ({time.perf_counter()-t4:.1f}s)")
    print(f"All v0.6.0 audits complete in {time.perf_counter()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
