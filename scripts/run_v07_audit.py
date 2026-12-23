#!/usr/bin/env python3
"""Run voynich-bench v0.7.0 zero-GPU natural experiments, cross-transliteration audit,
and homophone-context rank probe -> results/natural_experiments.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from voynich_bench.natural_experiments import run_all_v07_natural_experiments


def main() -> int:
    parser = argparse.ArgumentParser(description="Run voynich-bench v0.7.0 zero-GPU natural experiments.")
    parser.add_argument("--corpora-dir", default=str(ROOT / "data" / "corpora"))
    parser.add_argument("--output", default=str(ROOT / "results" / "natural_experiments.json"))
    parser.add_argument("--shuffles", type=int, default=500)
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    payload = run_all_v07_natural_experiments(
        Path(args.corpora_dir), seed=args.seed, n_shuffles=args.shuffles, n_boot=args.boot
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    dg = payload["drawing_gap_experiment"]
    ct = payload["cross_transliteration_audit"]
    hc = payload["homophone_context_audit"]
    print(f"Saved {out} in {time.perf_counter()-t0:.1f}s")
    print(f"  [1] Drawing-gap BMI drop: {dg['gap_bmi_drop_pct_vs_matched']}% | {dg['causal_finding']}")
    print(f"  [2] Independent IVTFF transliterations audited: {list(ct['transliterations'].keys())}")
    print(f"  [3] Homophone-context systems audited: {len(hc['systems'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
