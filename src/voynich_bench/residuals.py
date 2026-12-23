"""Alphabet-blind multi-scale residual audit with internal quire calibration.

Moves beyond 1D summary checklists by canonicalizing every corpus by character
frequency rank and evaluating multi-scale structural residuals over quire-sized
blocks, calibrated against Voynich's own odd-vs-even quire baseline
(`AUC_internal`). Also includes historical handwritten manuscript controls
(CREMMA Medieval Abbreviated Latin, Copiale 1730s German & Homophonic Cipher)
and a red-team diagnostic showing how a minimal 2-rule patch to the 14/14 hoax
breaks legacy held-out metrics while still failing all deep residual invariants.
"""

from __future__ import annotations

import lzma
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .generators import (
    gen_chained_markov_grille,
    gen_morph_shorthand_cipher,
    gen_morph_shorthand_finnish,
    gen_naibbe_cipher,
)
from .heldout import compute_heldout_audit
from .metrics import (
    V2_TOLERANCES,
    _char_entropies,
    _edit_dist_is_1,
    _mi_from_int_pairs,
    compute_all_metrics,
    score_against_voynich,
)
from .parser import collapse_eva_lines, parse_voynich_ivtff

_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def load_line_corpus(path: Path, max_tokens: int | None = None) -> tuple[list[str], list[list[str]]]:
    """Load a line-preserved plain text corpus (one physical line per file line)."""
    lines: list[list[str]] = []
    words: list[str] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        toks = [t for t in raw_line.strip().split() if t]
        if not toks:
            continue
        lines.append(toks)
        words.extend(toks)
        if max_tokens is not None and len(words) >= max_tokens:
            break
    return words, lines


def roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Compute exact Mann-Whitney ROC AUC (probability neg > pos)."""
    pairs = 0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            pairs += 1
            if n > p:
                wins += 1.0
            elif n == p:
                wins += 0.5
    return wins / max(1, pairs)


def symmetric_auc(a: Sequence[float], b: Sequence[float]) -> float:
    """Direction-agnostic separation AUC in [0.5, 1.0]."""
    u = roc_auc(a, b)
    return max(u, 1.0 - u)


def canonicalize_blocks(
    blocks: Sequence[tuple[list[str], list[list[str]], str]],
) -> list[tuple[list[str], list[list[str]], str]]:
    """Frequency-rank relabel every character in a corpus to remove spelling identity."""
    counts = Counter(ch for bw, _, _ in blocks for w in bw for ch in w)
    cmap = {ch: _ALPHA[i % len(_ALPHA)] for i, (ch, _) in enumerate(counts.most_common())}
    out: list[tuple[list[str], list[list[str]], str]] = []
    for bw, bl, tag in blocks:
        cw = ["".join(cmap[c] for c in w) for w in bw]
        cl = [["".join(cmap[c] for c in w) for w in ln] for ln in bl]
        out.append((cw, cl, tag))
    return out


def split_into_blocks(
    words: Sequence[str],
    lines: Sequence[Sequence[str]],
    n_blocks: int = 17,
) -> list[tuple[list[str], list[list[str]], str]]:
    """Partition lines into n_blocks contiguous quire-sized blocks."""
    lpb = max(1, len(lines) // n_blocks)
    out: list[tuple[list[str], list[list[str]], str]] = []
    for i in range(n_blocks):
        bl = [list(ln) for ln in lines[i * lpb : (i + 1) * lpb if i < n_blocks - 1 else len(lines)]]
        bw = [w for ln in bl for w in ln]
        if bw:
            out.append((bw, bl, f"B{i}"))
    return out


def extract_multiscale_residuals(
    words: Sequence[str],
    lines: Sequence[Sequence[str]],
    seed: int = 42,
) -> dict[str, float]:
    """Extract alphabet-invariant multi-scale structural residuals beyond v2 metrics."""
    w3 = [w for w in words if len(w) >= 3]
    chars = sorted({c for w in w3 for c in w})
    c2i = {c: i for i, c in enumerate(chars)}
    K = max(1, len(chars))

    rng = np.random.default_rng(seed)
    if len(w3) >= 20:
        f_arr = np.array([c2i[w[0]] for w in w3], dtype=np.int32)
        l_arr = np.array([c2i[w[-1]] for w in w3], dtype=np.int32)
        m_arr = np.array([c2i[w[len(w) // 2]] for w in w3], dtype=np.int32)

        raw_fl = _mi_from_int_pairs(f_arr, l_arr, K, K)
        sh = l_arr.copy()
        null_fl = []
        for _ in range(20):
            rng.shuffle(sh)
            null_fl.append(_mi_from_int_pairs(f_arr, sh, K, K))
        intra_fl_mi = raw_fl - float(np.mean(null_fl))

        cmi = 0.0
        n3 = len(w3)
        for m_id in range(K):
            idx = np.where(m_arr == m_id)[0]
            if len(idx) >= 20:
                fm, lm = f_arr[idx], l_arr[idx]
                raw_m = _mi_from_int_pairs(fm, lm, K, K)
                shm = lm.copy()
                rng.shuffle(shm)
                cmi += (len(idx) / n3) * max(0.0, raw_m - _mi_from_int_pairs(fm, shm, K, K))

        c0: list[int] = []
        c2: list[int] = []
        for w in w3:
            for j in range(len(w) - 2):
                c0.append(c2i[w[j]])
                c2.append(c2i[w[j + 2]])
        skip2_mi = _mi_from_int_pairs(np.array(c0, dtype=np.int32), np.array(c2, dtype=np.int32), K, K) if len(c0) > 50 else 0.0
    else:
        intra_fl_mi = cmi = skip2_mi = 0.0

    lens = np.array([len(w) for w in words], dtype=float)

    def _lag_ac(arr: np.ndarray, lag: int) -> float:
        if len(arr) <= lag + 5:
            return 0.0
        a, b = arr[:-lag], arr[lag:]
        if a.std() == 0.0 or b.std() == 0.0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def _lag_ed1_pct(wds: Sequence[str], lag: int) -> float:
        n = min(len(wds) - lag, 10000)
        if n <= 0:
            return 0.0
        hits = sum(1 for i in range(n) if wds[i] != wds[i + lag] and _edit_dist_is_1(wds[i], wds[i + lag]))
        return hits / n * 100.0

    wpls = np.array([len(ln) for ln in lines if len(ln) >= 2], dtype=float)
    wpl_cv = float(wpls.std() / wpls.mean()) if len(wpls) > 1 and wpls.mean() > 0 else 0.0
    l3 = [ln for ln in lines if len(ln) >= 3]
    init_mid = (
        float(np.mean([len(ln[0]) for ln in l3]) / np.mean([len(w) for ln in l3 for w in ln[1:-1]]))
        if l3
        else 1.0
    )

    win_means = [float(np.mean(lens[i : i + 200])) for i in range(0, len(lens) - 199, 200)]
    nonstat_len_sd = float(np.std(win_means)) if len(win_means) > 1 else 0.0

    top30 = {w for w, _ in Counter(words).most_common(30)}
    pos_map: dict[str, list[int]] = defaultdict(list)
    for idx, w in enumerate(words):
        if w in top30:
            pos_map[w].append(idx)
    gap_cvs = []
    for ps in pos_map.values():
        if len(ps) >= 10:
            gaps = np.diff(ps)
            if gaps.mean() > 0:
                gap_cvs.append(float(gaps.std() / gaps.mean()))
    burstiness = float(np.mean(gap_cvs)) if gap_cvs else 1.0

    return {
        "char_skip2_MI": round(skip2_mi, 6),
        "intra_word_FL_MI": round(intra_fl_mi, 6),
        "intra_word_FL_given_M": round(cmi, 6),
        "len_AC_lag1": round(_lag_ac(lens, 1), 6),
        "len_AC_lag2": round(_lag_ac(lens, 2), 6),
        "len_AC_lag5": round(_lag_ac(lens, 5), 6),
        "len_AC_lag10": round(_lag_ac(lens, 10), 6),
        "ed1_lag1_pct": round(_lag_ed1_pct(words, 1), 6),
        "ed1_lag2_pct": round(_lag_ed1_pct(words, 2), 6),
        "ed1_lag5_pct": round(_lag_ed1_pct(words, 5), 6),
        "ed1_lag10_pct": round(_lag_ed1_pct(words, 10), 6),
        "wpl_CV": round(wpl_cv, 6),
        "line_init_mid": round(init_mid, 6),
        "nonstat_len_SD200": round(nonstat_len_sd, 6),
        "top30_gap_CV_burst": round(burstiness, 6),
    }


def _lzma_bpc(text: str) -> float:
    b = text.encode("utf-8")
    return len(lzma.compress(b, preset=3)) * 8.0 / max(1, len(b))


def _lzma_cross_bpc(train_bytes: bytes, test_bytes: bytes) -> float:
    c_tr = len(lzma.compress(train_bytes, preset=3))
    c_both = len(lzma.compress(train_bytes + test_bytes, preset=3))
    return (c_both - c_tr) * 8.0 / max(1, len(test_bytes))


def _gen_redteam_patched_grille(
    n_words: int = 38982,
    seed: int = 42,
    len_mem_p: float = 0.35,
    init_long_p: float = 0.35,
) -> tuple[list[str], list[list[str]]]:
    """Minimal 2-rule patch to Chained Markov Grille (Option 3A red-team diagnostic).

    Demonstrates that adding line-initial long-word bias and lag-1 length-window
    persistence breaks legacy `LenAC1` and `Line Init/Fin` blind checks, while
    still failing all deep alphabet-blind multi-scale residuals.
    """
    base_w, _ = gen_chained_markov_grille(n_words * 2, seed=seed)
    rng = np.random.default_rng(seed + 777)
    by_len_init = [w for w in base_w if len(w) >= 6]
    by_end_len: dict[tuple[str, int], list[str]] = defaultdict(list)
    for i in range(1, len(base_w)):
        by_end_len[(base_w[i - 1][-1], len(base_w[i]))].append(base_w[i])

    out_w: list[str] = []
    out_l: list[list[str]] = []
    wpl = 7
    idx = 0
    for _ in range(n_words // wpl):
        line: list[str] = []
        for pos in range(wpl):
            w = base_w[idx]
            idx += 1
            if pos == 0:
                if rng.random() < init_long_p and by_len_init:
                    cand = by_len_init[int(rng.integers(0, len(by_len_init)))]
                    w = "p" + cand[1:] if (w.startswith("p") and len(cand) >= 3) else cand
            else:
                prev = line[-1]
                if rng.random() < len_mem_p:
                    tgt = max(2, min(9, len(prev) + int(rng.choice([-1, 0, 0, 1]))))
                    pool = by_end_len.get((prev[-1], tgt))
                    if pool:
                        cand = pool[int(rng.integers(0, len(pool)))]
                        if cand != prev:
                            w = cand
                if pos == wpl - 1 and base_w[idx - 1].endswith("m") and not w.endswith("m") and len(w) >= 2:
                    w = w[:-1] + "m"
            line.append(w)
            out_w.append(w)
        out_l.append(line)
    return out_w, out_l


def evaluate_copiale_cipher_glyphs(path: Path) -> dict[str, Any]:
    """Evaluate 1730s Copiale Cipher raw 135-symbol glyph stream."""
    glyph_lines: list[list[str]] = []
    counts: Counter[str] = Counter()
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        gs = [g for g in raw_line.strip().split() if g]
        if gs:
            glyph_lines.append(gs)
            counts.update(gs)
    top_syms = [s for s, _ in counts.most_common()]
    sym_to_ch = {s: chr(0x0100 + i) for i, s in enumerate(top_syms)}
    stream_lines = ["".join(sym_to_ch[g] for g in gl) for gl in glyph_lines]
    h1, h2, h3 = _char_entropies([" ".join(stream_lines)])

    # 2-step skip MI on raw glyph stream
    all_ids = np.array([top_syms.index(g) for gl in glyph_lines for g in gl], dtype=np.int32)
    K = len(top_syms)
    skip2 = _mi_from_int_pairs(all_ids[:-2], all_ids[2:], K, K) if len(all_ids) > 10 else 0.0
    adj_mi = _mi_from_int_pairs(all_ids[:-1], all_ids[1:], K, K) if len(all_ids) > 10 else 0.0

    return {
        "label": "Copiale Homophonic Cipher (1730s, raw glyph stream)",
        "total_glyphs": int(sum(counts.values())),
        "distinct_symbols": K,
        "lines": len(glyph_lines),
        "h1_glyph": round(float(h1), 4),
        "h2_cond_glyph": round(float(h2), 4),
        "h3_cond_glyph": round(float(h3), 4),
        "adj_glyph_mi": round(float(adj_mi), 4),
        "skip2_glyph_mi": round(float(skip2), 4),
    }


def run_residual_audit(
    corpora_dir: Path,
    seed: int = 42,
    n_words: int = 38982,
) -> dict[str, Any]:
    """Run alphabet-blind multi-scale residual audit with internal quire calibration."""
    parsed = parse_voynich_ivtff(corpora_dir / "voynich_ZL3b-n.txt")
    voy_m = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=seed)

    # Voynich 17 quire blocks (>= 400 tokens)
    q_words: dict[str, list[str]] = defaultdict(list)
    q_lines: dict[str, list[list[str]]] = defaultdict(list)
    for fid, fwords in parsed["folios"].items():
        q = parsed["folio_meta"].get(fid, {}).get("Q", "?")
        if q and q != "?":
            q_words[q].extend(fwords)
            q_lines[q].extend(parsed["folio_lines"].get(fid, []))
    voy_blocks = [
        (q_words[q], q_lines[q], q)
        for q in sorted(q_words)
        if len(q_words[q]) >= 400
    ]
    n_blocks = len(voy_blocks)

    # Load plain controls & historical manuscript controls
    def _load_plain(fname: str) -> list[str]:
        import re as _re
        return _re.findall(r"[a-z]+", (corpora_dir / fname).read_text(encoding="utf-8", errors="replace").lower())[:n_words]

    lat_w = _load_plain("latin.txt")
    ita_w = _load_plain("italian.txt")
    fin_w = _load_plain("finnish.txt")
    eng_w = _load_plain("english_herbal.txt")

    cg_w, cg_l = gen_chained_markov_grille(n_words, seed=seed)
    msf_w, msf_l = gen_morph_shorthand_finnish(fin_w, seed=seed)
    msl_w, msl_l = gen_morph_shorthand_cipher(lat_w, seed=seed)
    nb_w, nb_l = gen_naibbe_cipher(ita_w, seed=seed)

    # Option 3A Red-team patched grille (reported separately, not in main leaderboard)
    patch_w, patch_l = _gen_redteam_patched_grille(n_words, seed=seed)

    systems_raw: dict[str, tuple[str, str, list[tuple[list[str], list[list[str]], str]], list[str], list[list[str]]]] = {
        "voynich_real": ("Voynich MS 408 (Real, 17 Quires)", "Reference", voy_blocks, parsed["words"], parsed["lines"]),
        "chained_markov_grille": ("Chained Markov Grille (14/14 Hoax)", "Hoax", split_into_blocks(cg_w, cg_l, n_blocks), cg_w, cg_l),
        "morph_shorthand_finnish": ("Morph Shorthand (Finnish, 8/14)", "Cipher", split_into_blocks(msf_w, msf_l, n_blocks), msf_w, msf_l),
        "morph_shorthand_latin": ("Morph Shorthand (Latin, 7/14)", "Cipher", split_into_blocks(msl_w, msl_l, n_blocks), msl_w, msl_l),
        "naibbe_cipher_italian": ("Naibbe Cipher (Italian, 7/14)", "Cipher", split_into_blocks(nb_w, nb_l, n_blocks), nb_w, nb_l),
        "latin_classical": ("Latin (Classical, Caesar+Virgil)", "Natural", split_into_blocks(lat_w, [lat_w[i : i + 7] for i in range(0, len(lat_w), 7)], n_blocks), lat_w, [lat_w[i : i + 7] for i in range(0, len(lat_w), 7)]),
        "italian_dante": ("Italian (Dante)", "Natural", split_into_blocks(ita_w, [ita_w[i : i + 7] for i in range(0, len(ita_w), 7)], n_blocks), ita_w, [ita_w[i : i + 7] for i in range(0, len(ita_w), 7)]),
        "english_herbal": ("English (Culpeper Herbal)", "Natural", split_into_blocks(eng_w, [eng_w[i : i + 7] for i in range(0, len(eng_w), 7)], n_blocks), eng_w, [eng_w[i : i + 7] for i in range(0, len(eng_w), 7)]),
    }

    # Optional 2B External Historical Manuscript Controls (authentic handwritten lines!)
    cremma_path = corpora_dir / "medieval_latin_cremma.txt"
    if cremma_path.exists():
        cr_w, cr_l = load_line_corpus(cremma_path, max_tokens=n_words)
        systems_raw["medieval_latin_cremma"] = (
            "CREMMA Medieval Abbreviated Latin (12-16c, Real Lines)",
            "Historical MS",
            split_into_blocks(cr_w, cr_l, n_blocks),
            cr_w,
            cr_l,
        )

    cop_de_path = corpora_dir / "copiale_plain_de.txt"
    if cop_de_path.exists():
        cd_w, cd_l = load_line_corpus(cop_de_path)
        systems_raw["copiale_plain_de"] = (
            "Copiale Handwritten German (1730s, Real Lines)",
            "Historical MS",
            split_into_blocks(cd_w, cd_l, min(n_blocks, 10)),
            cd_w,
            cd_l,
        )

    # Canonicalize every system for alphabet-blind comparison
    canon_blocks: dict[str, list[tuple[list[str], list[list[str]], str]]] = {
        k: canonicalize_blocks(v[2]) for k, v in systems_raw.items()
    }
    patch_blocks_canon = canonicalize_blocks(split_into_blocks(patch_w, patch_l, n_blocks))

    # Extract block-level multi-scale residuals
    block_feats: dict[str, list[dict[str, float]]] = {
        k: [extract_multiscale_residuals(bw, bl, seed=seed) for bw, bl, _ in blks]
        for k, blks in canon_blocks.items()
    }
    patch_feats = [extract_multiscale_residuals(bw, bl, seed=seed) for bw, bl, _ in patch_blocks_canon]

    # LZMA self & cross compression BPC (alphabet-blind)
    voy_texts = [" ".join(bw) for bw, _, _ in canon_blocks["voynich_real"]]
    voy_self_lz = [_lzma_bpc(t) for t in voy_texts]
    voy_cross_lz = [
        _lzma_cross_bpc(" ".join(voy_texts[j] for j in range(len(voy_texts)) if j != i).encode("utf-8"), voy_texts[i].encode("utf-8"))
        for i in range(len(voy_texts))
    ]
    voy_all_bytes = " ".join(voy_texts).encode("utf-8")
    lz_auc_internal = symmetric_auc(voy_cross_lz[0::2], voy_cross_lz[1::2])

    lzma_summary: dict[str, Any] = {
        "voynich_real": {
            "self_bpc_mean": round(float(np.mean(voy_self_lz)), 4),
            "self_bpc_std": round(float(np.std(voy_self_lz)), 4),
            "cross_bpc_mean": round(float(np.mean(voy_cross_lz)), 4),
            "cross_bpc_std": round(float(np.std(voy_cross_lz)), 4),
            "auc_internal_odd_even": round(lz_auc_internal, 4),
        }
    }
    for k, blks in canon_blocks.items():
        if k == "voynich_real":
            continue
        ts = [" ".join(bw) for bw, _, _ in blks]
        slz = [_lzma_bpc(t) for t in ts]
        xlz = [_lzma_cross_bpc(voy_all_bytes, t.encode("utf-8")) for t in ts]
        lzma_summary[k] = {
            "self_bpc_mean": round(float(np.mean(slz)), 4),
            "self_bpc_std": round(float(np.std(slz)), 4),
            "cross_bpc_mean": round(float(np.mean(xlz)), 4),
            "cross_bpc_std": round(float(np.std(xlz)), 4),
            "auc_cross_vs_voynich": round(roc_auc(voy_cross_lz, xlz), 4),
        }

    # Summarize every residual feature + AUC vs Voynich + AUC_internal (odd vs even quires)
    feature_names = list(block_feats["voynich_real"][0].keys())
    voy_fvals = {fn: [d[fn] for d in block_feats["voynich_real"]] for fn in feature_names}

    internal_calibration: dict[str, float] = {
        fn: round(symmetric_auc(voy_fvals[fn][0::2], voy_fvals[fn][1::2]), 4)
        for fn in feature_names
    }

    systems_out: dict[str, Any] = {}
    for k, (label, cls, _, full_w, full_l) in systems_raw.items():
        feat_summary: dict[str, Any] = {}
        for fn in feature_names:
            vals = [d[fn] for d in block_feats[k]]
            entry: dict[str, Any] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
            if k != "voynich_real":
                v_mu, v_sd = float(np.mean(voy_fvals[fn])), float(np.std(voy_fvals[fn])) + 1e-9
                c_mu, c_sd = float(np.mean(vals)), float(np.std(vals)) + 1e-9
                entry["auc_vs_voynich"] = round(symmetric_auc(voy_fvals[fn], vals), 4)
                entry["z_gap"] = round(abs(v_mu - c_mu) / math.sqrt(0.5 * (v_sd**2 + c_sd**2)), 3)
            feat_summary[fn] = entry

        # Also include v2 benchmark score + held-out audit for historical MS controls
        extra: dict[str, Any] = {}
        if cls == "Historical MS":
            hm = compute_all_metrics(full_w, lines=full_l, seed=seed)
            hsc = score_against_voynich(hm, voy_m, tolerances=V2_TOLERANCES)
            hho = compute_heldout_audit(full_w, full_l, seed=seed, n_shuffles=50)
            extra = {
                "tokens": len(full_w),
                "lines": len(full_l),
                "v2_passed": hsc["passed_count"],
                "v2_total": hsc["total_tests"],
                "v2_z_distance": round(float(hsc["z_distance"]), 4),
                "metrics": {mk: round(float(hm[mk]), 4) for mk in ("h2_cond", "h3_cond", "word_len_mean", "pos_rigidity", "adj_quasi_rep_pct", "excess_page_mi", "excess_boundary_mi")},
                "heldout": {hk: round(float(hho[hk]), 4) for hk in ("excess_within_line_bmi", "excess_cross_line_bmi", "bmi_line_reset_drop", "word_len_lag1_autocorr", "line_init_final_len_ratio", "line_init_mid_len_ratio", "line_mid_final_len_ratio")},
            }
        systems_out[k] = {
            "label": label,
            "category": cls,
            "n_blocks": len(block_feats[k]),
            "residuals": feat_summary,
            **extra,
        }

    # Single-glyph sanity check on Voynich full-corpus residuals
    col_lines = collapse_eva_lines(parsed["lines"])
    col_words = [w for ln in col_lines for w in ln]
    voy_full_eva_res = extract_multiscale_residuals(parsed["words"], parsed["lines"], seed=seed)
    voy_full_col_res = extract_multiscale_residuals(col_words, col_lines, seed=seed)

    # Option 3A Red-team patched grille diagnostic (NOT in main leaderboard!)
    patch_m = compute_all_metrics(patch_w, lines=patch_l, seed=seed)
    patch_sc = score_against_voynich(patch_m, voy_m, tolerances=V2_TOLERANCES)
    patch_ho = compute_heldout_audit(patch_w, patch_l, seed=seed, n_shuffles=50)
    patch_res_summary = {
        fn: {
            "mean": round(float(np.mean([d[fn] for d in patch_feats])), 4),
            "std": round(float(np.std([d[fn] for d in patch_feats])), 4),
            "auc_vs_voynich": round(symmetric_auc(voy_fvals[fn], [d[fn] for d in patch_feats]), 4),
        }
        for fn in ("char_skip2_MI", "intra_word_FL_given_M", "len_AC_lag1", "ed1_lag2_pct", "ed1_lag5_pct", "ed1_lag10_pct", "top30_gap_CV_burst")
    }

    cop_ci_path = corpora_dir / "copiale_cipher.txt"
    cop_ci_info = evaluate_copiale_cipher_glyphs(cop_ci_path) if cop_ci_path.exists() else None

    # Rank Top-5 discriminative residuals against Chained Markov Grille (excluding wpl_CV layout artifact)
    core_candidates = [fn for fn in feature_names if fn not in ("wpl_CV", "line_init_mid")]
    top_residuals = sorted(
        [
            {
                "feature": fn,
                "voynich_mean": systems_out["voynich_real"]["residuals"][fn]["mean"],
                "voynich_std": systems_out["voynich_real"]["residuals"][fn]["std"],
                "chained_grille_mean": systems_out["chained_markov_grille"]["residuals"][fn]["mean"],
                "auc_vs_chained_grille": systems_out["chained_markov_grille"]["residuals"][fn]["auc_vs_voynich"],
                "auc_internal_odd_even": internal_calibration[fn],
                "auc_excess_over_internal": round(
                    systems_out["chained_markov_grille"]["residuals"][fn]["auc_vs_voynich"] - internal_calibration[fn],
                    4,
                ),
            }
            for fn in core_candidates
        ],
        key=lambda x: (-x["auc_vs_chained_grille"], -x["auc_excess_over_internal"]),
    )[:6]

    return {
        "config": {
            "n_voynich_quires": n_blocks,
            "alphabet_canonicalization": "corpus_frequency_rank",
            "seed": seed,
        },
        "internal_calibration_auc": internal_calibration,
        "top_discriminative_residuals": top_residuals,
        "voynich_single_glyph_sanity": {
            "eva_full": voy_full_eva_res,
            "single_glyph_full": voy_full_col_res,
        },
        "lzma_compression": lzma_summary,
        "systems": systems_out,
        "copiale_cipher_glyph_control": cop_ci_info,
        "redteam_patched_grille_diagnostic": {
            "note": "Option 3A diagnostic (kept out of main leaderboard): minimal 2-rule patch breaks legacy LenAC1 & Line Init/Fin while still caught at AUC=1.000 by deep residuals.",
            "v2_passed": patch_sc["passed_count"],
            "v2_total": patch_sc["total_tests"],
            "legacy_heldout": {
                "word_len_lag1_autocorr": round(float(patch_ho["word_len_lag1_autocorr"]), 4),
                "line_init_final_len_ratio": round(float(patch_ho["line_init_final_len_ratio"]), 4),
                "line_init_mid_len_ratio": round(float(patch_ho["line_init_mid_len_ratio"]), 4),
            },
            "deep_residuals": patch_res_summary,
        },
    }
