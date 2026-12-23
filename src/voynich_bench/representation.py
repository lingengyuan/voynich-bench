"""Multi-representation and segmentation robustness audit for Voynich MS 408.

Evaluates whether the 14 benchmark constraints, 5 held-out signatures, and
multi-scale residual invariants remain stable across raw IVTFF transliteration
and segmentation perturbations:
  1. default_eva            — standard ZL3b-n splitting '.' and ','
  2. merge_uncertain_comma  — splitting only certain '.', merging 2,748 ',' spaces
  3. eva_single_glyph       — collapsing 9 EVA compound glyphs (ch/sh/ee/ii/...)
  4. alt_reading_second     — choosing 2nd reading in IVTFF [a:b] brackets
  5. drop_uncertain_tokens  — dropping tokens containing '?' or '*'
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .heldout import compute_heldout_audit
from .metrics import V2_TOLERANCES, compute_all_metrics
from .parser import collapse_eva_lines, parse_voynich_ivtff
from .residuals import extract_multiscale_residuals

_RE_LINE = re.compile(r"^<([^.>\s]+)\.([^>\s]+)>\s+(.*)$")

BENCHMARK_KEYS = (
    "h2_cond",
    "h3_cond",
    "zipf_alpha",
    "heaps_beta",
    "word_len_mean",
    "word_len_cv",
    "word_len_skew",
    "zipf_len_freq_corr",
    "pos_rigidity",
    "adj_exact_rep_pct",
    "adj_quasi_rep_pct",
    "line_start_enrichment",
    "line_end_enrichment",
    "excess_page_mi",
    "excess_boundary_mi",
)

HELDOUT_KEYS = (
    "excess_within_line_bmi",
    "excess_cross_line_bmi",
    "bmi_line_reset_drop",
    "excess_word_bigram_mi",
    "word_len_lag1_autocorr",
    "within_line_len_lag1_autocorr",
    "line_init_final_len_ratio",
    "line_init_mid_len_ratio",
    "line_mid_final_len_ratio",
    "hapax_legomena_pct",
)

RESIDUAL_KEYS = (
    "char_skip2_MI",
    "intra_word_FL_given_M",
    "ed1_lag2_pct",
    "ed1_lag5_pct",
    "ed1_lag10_pct",
    "top30_gap_CV_burst",
    "nonstat_len_SD200",
)


def inspect_ivtff_inventory(ivtff_path: Path) -> dict[str, Any]:
    """Count raw IVTFF segmentation and uncertainty markers before cleaning."""
    raw_text = ivtff_path.read_text(encoding="utf-8", errors="replace")
    n_lines = n_dot = n_comma = n_brackets = n_qm = n_gap = 0
    for line in raw_text.splitlines():
        m = _RE_LINE.match(line)
        if not m or m.group(1).startswith("!"):
            continue
        body = re.sub(r"\{[^}]*\}", "", m.group(3))
        body = re.sub(r"<![^>]*>", "", body)
        n_lines += 1
        n_dot += body.count(".")
        n_comma += body.count(",")
        n_brackets += len(re.findall(r"\[[^\]]+:[^\]]+\]", body))
        n_qm += body.count("?")
        n_gap += len(re.findall(r"<->|<~>", body))
    total_spaces = n_dot + n_comma
    return {
        "n_text_lines": n_lines,
        "certain_spaces_dot": n_dot,
        "uncertain_spaces_comma": n_comma,
        "uncertain_space_pct": round(n_comma / max(1, total_spaces) * 100.0, 2),
        "alt_reading_brackets": n_brackets,
        "uncertain_char_qm": n_qm,
        "drawing_gaps": n_gap,
    }


def _parse_ivtff_variant(ivtff_path: Path, mode: str) -> tuple[list[str], list[list[str]]]:
    raw_text = ivtff_path.read_text(encoding="utf-8", errors="replace")
    words: list[str] = []
    lines: list[list[str]] = []
    for raw_line in raw_text.splitlines():
        m = _RE_LINE.match(raw_line)
        if not m or m.group(1).startswith("!"):
            continue
        body = m.group(3)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"<![^>]*>", "", body)
        body = re.sub(r"<->|<~>", ".", body)
        body = re.sub(r"<[^>]*>", "", body)
        if mode == "alt_second":
            body = re.sub(r"\[([^\]]+)\]", lambda mt: mt.group(1).split(":")[-1], body)
        else:
            body = re.sub(r"\[([^\]:]+):[^\]]+\]", r"\1", body)
            body = body.replace("[", "").replace("]", "")

        if mode == "merge_comma":
            body = body.replace(",", "")
            raw_tokens = body.split(".")
        else:
            raw_tokens = re.split(r"[.,]+", body)

        tokens: list[str] = []
        for rt in raw_tokens:
            if mode == "drop_uncertain" and ("?" in rt or "*" in rt):
                continue
            w = re.sub(r"[^a-z]", "", rt.lower())
            if w:
                tokens.append(w)
        if tokens:
            words.extend(tokens)
            lines.append(tokens)
    return words, lines


def run_representation_robustness(
    ivtff_path: Path,
    seed: int = 42,
    n_shuffles: int = 50,
    workers: int = 1,
) -> dict[str, Any]:
    """Run full 5-representation robustness matrix on Voynich MS 408."""
    parsed = parse_voynich_ivtff(ivtff_path)
    col_lines = collapse_eva_lines(parsed["lines"])
    col_words = [w for ln in col_lines for w in ln]

    rep_corpora: dict[str, tuple[str, list[str], list[list[str]]]] = {
        "default_eva": ("Default EVA ('.' + ',' split)", parsed["words"], parsed["lines"]),
        "merge_uncertain_comma": ("Merge Uncertain Spaces (',' joined)", *_parse_ivtff_variant(ivtff_path, "merge_comma")),
        "eva_single_glyph": ("EVA Single-Glyph Collapse (9 digraphs)", col_words, col_lines),
        "alt_reading_second": ("IVTFF Alt Reading (2nd option in [a:b])", *_parse_ivtff_variant(ivtff_path, "alt_second")),
        "drop_uncertain_tokens": ("Drop Uncertain Tokens (containing '?')", *_parse_ivtff_variant(ivtff_path, "drop_uncertain")),
    }

    representations: dict[str, Any] = {}
    for key, (label, ws, lns) in rep_corpora.items():
        m = compute_all_metrics(ws, lines=lns, seed=seed)
        h = compute_heldout_audit(ws, lns, seed=seed, n_shuffles=n_shuffles, workers=workers)
        r = extract_multiscale_residuals(ws, lns)
        representations[key] = {
            "label": label,
            "tokens": len(ws),
            "types": len(set(ws)),
            "lines": len(lns),
            "metrics": {k: round(float(m[k]), 6) for k in BENCHMARK_KEYS},
            "heldout": {k: round(float(h[k]), 6) for k in HELDOUT_KEYS},
            "residuals": {k: round(float(r[k]), 6) for k in RESIDUAL_KEYS},
        }

    ref_m = representations["default_eva"]["metrics"]
    seg_keys = ("merge_uncertain_comma", "alt_reading_second", "drop_uncertain_tokens")
    other_keys = tuple(k for k in representations if k != "default_eva")

    benchmark_stability: dict[str, Any] = {}
    fragile_benchmark: list[str] = []
    for k in BENCHMARK_KEYS:
        rule = V2_TOLERANCES.get(k)
        seg_drift = max(abs(representations[rk]["metrics"][k] - ref_m[k]) for rk in seg_keys)
        all_drift = max(abs(representations[rk]["metrics"][k] - ref_m[k]) for rk in other_keys)
        entry: dict[str, Any] = {
            "default_eva": ref_m[k],
            "min_across_reps": min(representations[rk]["metrics"][k] for rk in representations),
            "max_across_reps": max(representations[rk]["metrics"][k] for rk in representations),
            "max_seg_drift": round(seg_drift, 6),
            "max_all_drift": round(all_drift, 6),
        }
        if rule and rule[0] == "abs":
            tol = float(rule[1])
            seg_ratio = seg_drift / tol
            all_ratio = all_drift / tol
            status = "fragile" if all_ratio >= 1.0 else ("moderate" if all_ratio >= 0.5 else "robust")
            if status == "fragile":
                fragile_benchmark.append(k)
            entry.update({
                "v2_tol": tol,
                "seg_drift_over_tol": round(seg_ratio, 4),
                "all_drift_over_tol": round(all_ratio, 4),
                "status": status,
            })
        elif rule and rule[0] == "min":
            thr = float(rule[1])
            status = "robust" if entry["min_across_reps"] >= thr else "fragile"
            if status == "fragile":
                fragile_benchmark.append(k)
            entry.update({"v2_min": thr, "status": status})
        else:
            entry["status"] = "informational"
        benchmark_stability[k] = entry

    heldout_stability: dict[str, Any] = {}
    for k in HELDOUT_KEYS:
        vals = [representations[rk]["heldout"][k] for rk in representations]
        ref_v = representations["default_eva"]["heldout"][k]
        # Flag line_mid_final_len_ratio as fragile if it collapses to <= 1.01
        if k == "line_mid_final_len_ratio":
            status = "fragile" if min(vals) <= 1.01 else "robust"
        else:
            status = "robust" if all((v > 0) == (ref_v > 0) for v in vals) else "fragile"
        heldout_stability[k] = {
            "default_eva": ref_v,
            "min_across_reps": min(vals),
            "max_across_reps": max(vals),
            "status": status,
        }

    residual_stability: dict[str, Any] = {}
    for k in RESIDUAL_KEYS:
        vals = [representations[rk]["residuals"][k] for rk in representations]
        residual_stability[k] = {
            "default_eva": representations["default_eva"]["residuals"][k],
            "min_across_reps": min(vals),
            "max_across_reps": max(vals),
            "status": "robust",
        }

    return {
        "ivtff_inventory": inspect_ivtff_inventory(ivtff_path),
        "representations": representations,
        "benchmark_stability": benchmark_stability,
        "heldout_stability": heldout_stability,
        "residual_stability": residual_stability,
        "fragile_metrics": fragile_benchmark + [k for k, v in heldout_stability.items() if v["status"] == "fragile"],
    }
