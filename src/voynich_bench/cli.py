"""Command-line interface for voynich-bench."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from voynich_bench import __version__
from voynich_bench.calibration import (
    compute_transcription_sensitivity,
    compute_voynich_calibration,
)
from voynich_bench.generators import ALL_GENERATORS, TARGET_WORDS, gen_naibbe_cipher
from voynich_bench.metrics import (
    CORE_TOLERANCES,
    V2_TOLERANCES,
    compute_all_metrics,
    score_against_voynich,
)
from voynich_bench.parser import parse_plain_text, parse_voynich_ivtff
from voynich_bench.stratification import compute_stratification


def _find_default_voynich() -> Path | None:
    candidates = [
        Path("data/corpora/voynich_ZL3b-n.txt"),
        Path(__file__).resolve().parents[2] / "data/corpora/voynich_ZL3b-n.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


_IVTFF_FOLIO_PREFIX_RE = re.compile(r"^<f\d+[rv]")


def _is_ivtff_file(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for _ in range(30):
                line = fh.readline()
                if not line:
                    break
                if "#=IVTFF" in line or _IVTFF_FOLIO_PREFIX_RE.match(line.lstrip()):
                    return True
    except OSError:
        return False
    return False


def _load_corpus(path: Path, fmt: str = "auto", max_words: int = TARGET_WORDS) -> dict[str, Any]:
    use_ivtff = (fmt == "ivtff") or (fmt == "auto" and _is_ivtff_file(path))
    if use_ivtff:
        return parse_voynich_ivtff(path)
    return parse_plain_text(path, max_words=max_words)


def _select_tolerances(suite: str) -> dict[str, tuple[Any, ...]]:
    return CORE_TOLERANCES if suite == "v1" else V2_TOLERANCES


def _format_metrics_table(
    rows: list[tuple[str, dict[str, float], dict[str, Any] | None, bool]],
) -> str:
    header = (
        f"{'Corpus':<26} | {'H2':>4} | {'H3':>4} | {'Zipf':>5} | {'Heaps':>5} | "
        f"{'Skew':>5} | {'Rig':>4} | {'ExR':>4} | {'QRp':>5} | {'LnS':>5} | "
        f"{'LnE':>5} | {'PgMI':>5} | {'BdMI':>6} | {'Pass':>5} | {'ZDist':>5}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for name, m, sc, is_ref in rows:
        if is_ref:
            pass_str = "  REF"
            z_str = " 0.00"
        elif sc is not None:
            pass_str = f"{sc['passed_count']:>2}/{sc['total_tests']}"
            z_str = f"{sc['z_distance']:5.2f}"
        else:
            pass_str = "  N/A"
            z_str = "  N/A"
        lines.append(
            f"{name[:26]:<26} | {m['h2_cond']:4.2f} | {m['h3_cond']:4.2f} | "
            f"{m['zipf_alpha']:5.2f} | {m['heaps_beta']:5.2f} | {m['word_len_skew']:5.2f} | "
            f"{m['pos_rigidity']:4.2f} | {m['adj_exact_rep_pct']:4.2f} | "
            f"{m['adj_quasi_rep_pct']:5.2f} | {m['line_start_enrichment']:5.2f} | "
            f"{m['line_end_enrichment']:5.2f} | {m['excess_page_mi']:5.3f} | "
            f"{m['excess_boundary_mi']:6.4f} | {pass_str:>5} | {z_str:>5}"
        )
    return "\n".join(lines)


def cmd_eval(args: argparse.Namespace) -> int:
    target = Path(args.file)
    if not target.exists():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1

    parsed = _load_corpus(target, fmt=args.format, max_words=args.max_words)
    metrics = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=args.seed)

    score = None
    v1_score = None
    voy_path: Path | None = None
    if not args.no_score:
        if args.voynich:
            voy_path = Path(args.voynich)
            if not voy_path.exists():
                print(f"Error: Voynich reference file not found: {voy_path}", file=sys.stderr)
                return 1
        else:
            voy_path = _find_default_voynich()

    is_ref = False
    if voy_path is not None:
        voy_parsed = parse_voynich_ivtff(voy_path)
        voy_metrics = compute_all_metrics(voy_parsed["words"], lines=voy_parsed["lines"], seed=args.seed)
        score = score_against_voynich(metrics, voy_metrics, tolerances=_select_tolerances(args.suite))
        v1_score = score_against_voynich(metrics, voy_metrics, tolerances=CORE_TOLERANCES)
        is_ref = target.resolve() == voy_path.resolve()

    payload: dict[str, Any] = {
        "file": str(target),
        "suite": args.suite,
        "tokens": len(parsed["words"]),
        "types": len(set(parsed["words"])),
        "metrics": metrics,
    }
    if score is not None:
        payload["score"] = score
        payload["v1_score"] = v1_score

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(_format_metrics_table([(target.stem, metrics, score, is_ref)]))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    corpora_dir = Path(args.corpora_dir)
    if not corpora_dir.exists():
        print(f"Error: corpora directory not found: {corpora_dir}", file=sys.stderr)
        return 1

    txt_files = sorted(corpora_dir.glob("*.txt"))
    if not txt_files:
        print(f"Error: no .txt corpora found in {corpora_dir}", file=sys.stderr)
        return 1

    corpora_metrics: dict[str, dict[str, Any]] = {}
    source_corpora: dict[str, list[str]] = {}
    voynich_name: str | None = None

    for path in txt_files:
        name = path.stem
        is_ivtff = _is_ivtff_file(path)
        parsed = parse_voynich_ivtff(path) if is_ivtff else parse_plain_text(path, max_words=TARGET_WORDS)
        m = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=args.seed)
        corpora_metrics[name] = {
            "category": "voynich" if is_ivtff else "natural_language",
            "path": str(path),
            "tokens": len(parsed["words"]),
            "types": len(set(parsed["words"])),
            "metrics": m,
        }
        if is_ivtff and voynich_name is None:
            voynich_name = name
        elif not is_ivtff:
            source_corpora[name.lower()] = parsed["words"]

    if voynich_name is None:
        print("Error: no Voynich IVTFF file found in corpora directory.", file=sys.stderr)
        return 1

    fallback_words = next(iter(source_corpora.values()), None)

    for gen_name, (mode, fn) in ALL_GENERATORS.items():
        if mode == "standalone":
            words, lines = fn(n_words=TARGET_WORDS, seed=args.seed)
        else:
            src_words = source_corpora.get(mode) or next(
                (w for k, w in source_corpora.items() if mode in k),
                fallback_words,
            )
            if not src_words:
                continue
            words, lines = fn(src_words, seed=args.seed)
        m = compute_all_metrics(words, lines=lines, seed=args.seed)
        corpora_metrics[gen_name] = {
            "category": "generator",
            "tokens": len(words),
            "types": len(set(words)),
            "metrics": m,
        }

    tolerances = _select_tolerances(args.suite)
    voy_metrics = corpora_metrics[voynich_name]["metrics"]
    table_rows: list[tuple[str, dict[str, float], dict[str, Any] | None, bool]] = []

    for name, entry in corpora_metrics.items():
        entry["v1_score"] = score_against_voynich(entry["metrics"], voy_metrics, tolerances=CORE_TOLERANCES)
        if name == voynich_name:
            entry["score"] = score_against_voynich(voy_metrics, voy_metrics, tolerances=tolerances)
            table_rows.append((name, entry["metrics"], None, True))
        else:
            sc = score_against_voynich(entry["metrics"], voy_metrics, tolerances=tolerances)
            entry["score"] = sc
            table_rows.append((name, entry["metrics"], sc, False))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_payload = {
        "voynich_reference": voynich_name,
        "suite": args.suite,
        "seed": args.seed,
        "results": corpora_metrics,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2)

    print(_format_metrics_table(table_rows))
    print(f"\nSaved benchmark results to {out_path}")
    return 0


def cmd_stratify(args: argparse.Namespace) -> int:
    voy_path = Path(args.voynich) if args.voynich else _find_default_voynich()
    if voy_path is None or not voy_path.exists():
        print("Error: Voynich IVTFF file not found.", file=sys.stderr)
        return 1

    parsed = parse_voynich_ivtff(voy_path)
    strat = compute_stratification(parsed, seed=args.seed)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(strat, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(strat, indent=2))
        return 0

    div = strat["currier_divergence"]
    svd = div["unsupervised_svd"]
    print(
        f"Currier A/B Divergence: JSD={div['jensen_shannon_bits']:.3f} bits | "
        f"Jaccard={div['vocab_jaccard']:.3f} ({div['shared_types']} shared types) | "
        f"Unsupervised SVD={svd['correct']}/{svd['n_folios']} ({svd['accuracy'] * 100:.1f}%)"
    )
    print("\n=== Currier Dialects ===")
    rows: list[tuple[str, dict[str, float], dict[str, Any] | None, bool]] = []
    for k, entry in strat["currier_dialects"].items():
        rows.append((f"Currier {k} ({entry['folio_count']}f, {entry['tokens']}w)", entry["metrics"], None, False))
    print(_format_metrics_table(rows))

    print("\n=== Davis (2020) Scribes 1-5 ===")
    s_rows: list[tuple[str, dict[str, float], dict[str, Any] | None, bool]] = []
    for k, entry in strat["scribes"].items():
        s_rows.append((f"Scribe {entry['hand_id']} ({entry['folio_count']}f, {entry['tokens']}w)", entry["metrics"], None, False))
    print(_format_metrics_table(s_rows))

    if args.output:
        print(f"\nSaved stratification results to {args.output}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    voy_path = Path(args.voynich) if args.voynich else _find_default_voynich()
    if voy_path is None or not voy_path.exists():
        print("Error: Voynich IVTFF file not found.", file=sys.stderr)
        return 1

    parsed = parse_voynich_ivtff(voy_path)
    calib = compute_voynich_calibration(
        parsed,
        n_bootstrap=args.bootstrap,
        n_permutations=args.permutations,
        seed=args.seed,
    )

    corpora_dir = voy_path.parent
    eva_contenders: dict[str, tuple[list[str], list[list[str]]]] = {}
    natural_baselines: dict[str, dict[str, float]] = {}
    for txt in sorted(corpora_dir.glob("*.txt")):
        if txt.resolve() == voy_path.resolve():
            continue
        p = parse_plain_text(txt, max_words=TARGET_WORDS)
        natural_baselines[txt.stem] = compute_all_metrics(p["words"], lines=p["lines"], seed=args.seed)
        if txt.stem == "latin":
            eva_contenders["naibbe_cipher_latin"] = gen_naibbe_cipher(p["words"], seed=args.seed)
        elif txt.stem == "italian":
            eva_contenders["naibbe_cipher_italian"] = gen_naibbe_cipher(p["words"], seed=args.seed)

    sensitivity = compute_transcription_sensitivity(
        parsed,
        eva_contenders=eva_contenders,
        natural_baselines=natural_baselines,
        seed=args.seed,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_path = out_dir / "calibration_bootstrap.json"
    sens_path = out_dir / "transcription_sensitivity.json"
    calib_path.write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")
    sens_path.write_text(json.dumps(sensitivity, indent=2) + "\n", encoding="utf-8")

    p_page = calib["permutation_tests"]["excess_page_mi"]
    p_bound = calib["permutation_tests"]["excess_boundary_mi"]
    print(
        f"Permutation tests (N={args.permutations}): "
        f"PageMI excess={p_page['excess_mi']:.4f} bits (z={p_page['z_score']:.1f}, p={p_page['p_value']:.4f}) | "
        f"BoundaryMI excess={p_bound['excess_mi']:.4f} bits (z={p_bound['z_score']:.1f}, p={p_bound['p_value']:.4f})"
    )
    print(
        f"EVA -> Single-Glyph collapse: "
        f"H2 {sensitivity['voynich_eva']['h2_cond']:.3f} -> {sensitivity['voynich_single_glyph']['h2_cond']:.3f} bits "
        f"(delta={sensitivity['delta_h2_bits']:+.3f}), "
        f"Rigidity {sensitivity['voynich_eva']['pos_rigidity']:.3f} -> {sensitivity['voynich_single_glyph']['pos_rigidity']:.3f}"
    )
    print(f"Saved {calib_path} and {sens_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voynich-bench",
        description="Forensic benchmark suite for Voynich Manuscript hypotheses.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a single corpus file.")
    p_eval.add_argument("file", help="Path to corpus file (IVTFF or plain text).")
    p_eval.add_argument(
        "--voynich",
        default=None,
        help="Voynich IVTFF reference file for scoring (defaults to bundled data/corpora/voynich_ZL3b-n.txt if present).",
    )
    p_eval.add_argument("--suite", choices=["v2", "v1"], default="v2", help="Constraint suite: v2 (14 tests) or v1 (10 tests).")
    p_eval.add_argument("--no-score", action="store_true", help="Compute raw metrics without scoring against Voynich.")
    p_eval.add_argument("--format", choices=["auto", "ivtff", "plain"], default="auto")
    p_eval.add_argument("--max-words", type=int, default=TARGET_WORDS)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--json", action="store_true", help="Print JSON output.")
    p_eval.set_defaults(func=cmd_eval)

    p_run = sub.add_parser("run", help="Run full benchmark over data/corpora/ and all generators.")
    p_run.add_argument("--corpora-dir", default="data/corpora", help="Directory containing corpus .txt files.")
    p_run.add_argument("--output", default="results/benchmark_results.json", help="Output JSON path.")
    p_run.add_argument("--suite", choices=["v2", "v1"], default="v2", help="Constraint suite: v2 (14 tests) or v1 (10 tests).")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.set_defaults(func=cmd_run)

    p_strat = sub.add_parser("stratify", help="Run Currier A/B and Davis (2020) Scribes 1-5 stratification.")
    p_strat.add_argument("--voynich", default=None, help="Path to Voynich IVTFF file.")
    p_strat.add_argument("--output", default=None, help="Optional JSON output path.")
    p_strat.add_argument("--seed", type=int, default=42)
    p_strat.add_argument("--json", action="store_true", help="Print JSON output.")
    p_strat.set_defaults(func=cmd_stratify)

    p_cal = sub.add_parser("calibrate", help="Run empirical quire jackknife, block bootstrap, permutation tests, and EVA sensitivity.")
    p_cal.add_argument("--voynich", default=None, help="Path to Voynich IVTFF file.")
    p_cal.add_argument("--output-dir", default="results", help="Directory for calibration JSON outputs.")
    p_cal.add_argument("--bootstrap", type=int, default=50, help="Number of folio block bootstrap replicates.")
    p_cal.add_argument("--permutations", type=int, default=50, help="Number of permutation null shuffles.")
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.set_defaults(func=cmd_calibrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
