"""Build a standalone, zero-dependency interactive GitHub Pages leaderboard (docs/index.html)."""
import json
from pathlib import Path

from voynich_bench import __version__

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/lingengyuan/voynich-bench"
bench = json.loads((ROOT / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
evo = json.loads((ROOT / "results" / "adversarial_evolution.json").read_text(encoding="utf-8"))
strat = json.loads((ROOT / "results" / "stratification_results.json").read_text(encoding="utf-8"))
naibbe_stress = json.loads((ROOT / "results" / "naibbe_stress_test.json").read_text(encoding="utf-8"))
calib = json.loads((ROOT / "results" / "calibration_bootstrap.json").read_text(encoding="utf-8"))
sens = json.loads((ROOT / "results" / "transcription_sensitivity.json").read_text(encoding="utf-8"))
heldout = json.loads((ROOT / "results" / "heldout_audit.json").read_text(encoding="utf-8"))
rep_rob = json.loads((ROOT / "results" / "representation_robustness.json").read_text(encoding="utf-8"))
res_aud = json.loads((ROOT / "results" / "residual_audit.json").read_text(encoding="utf-8"))
cf_aud = json.loads((ROOT / "results" / "cipher_frontier.json").read_text(encoding="utf-8"))
nat_aud = json.loads((ROOT / "results" / "natural_experiments.json").read_text(encoding="utf-8"))

voy_entry = bench["results"]["voynich_ZL3b-n"]
ref_m = voy_entry["metrics"]
ev = evo["best_evolved_full"]
ms = evo["multi_seed"]
ch_ms = heldout["chained_grille_multiseed"]
ch_entry = bench["results"]["chained_markov_grille"]
fin_ciph = bench["results"]["morph_shorthand_finnish"]

META = {
    "voynich_ZL3b-n": (
        "Voynich MS (ZL3b-n)",
        "Reference",
        f"Ground-truth Zandbergen-Landini IVTFF EVA transliteration (227 folios, {voy_entry['tokens']:,} tokens after splitting IVTFF drawing gaps).",
    ),
    "chained_markov_grille": (
        "Chained Markov-Slot Grille",
        "Hoax Model",
        f"15th-century hand-executable chained slot grille combining 2-dialect tables, 4-column previous-ending prefix chaining (resetting at line starts), symmetric bell-curve length distribution, self-citation, repeat suppression, and scribal line boundaries. Cracks 14/14 ({ch_ms['passed_mean']:.2f}±{ch_ms['passed_std']:.2f}/14 across {ch_ms['n_seeds']:,} seeds, {ch_ms.get('perfect_14_rate', ch_ms['perfect_14_count']/max(ch_ms['n_seeds'],1))*100:.1f}% perfect, z={ch_entry['score']['z_distance']:.2f}), yet is still unmasked by blind held-out physical signatures (LenAC1 +0.013 vs +0.160; Line Init/Final 0.961× vs 1.140×).",
    ),
    "evolved_hybrid": (
        "Evolved 5-Mechanism Hybrid",
        "Adversarial",
        f"CRN multi-restart evolutionary optimizer ({evo.get('multi_restart_summary', {}).get('n_restarts', 12)} restarts, bounded saturated loss) over the 9-knob / 5-mechanism family: {ms['passed_mean']:.2f}±{ms['passed_std']:.2f}/{ms['total_tests']} (95% CI [{ms.get('passed_ci95_low', 8):.0f}, {ms.get('passed_ci95_high', 12):.0f}], max {ms['passed_max']}/{ms['total_tests']}, mean z={ms['z_mean']:.3f}) across {ms['n_seeds']:,} unseen held-out seeds. Structurally blocked at 100% failure on line-start gallows enrichment and {ms.get('failure_breakdown', {}).get('excess_boundary_mi', {}).get('fail_rate', 0.974)*100:.1f}% failure on cross-word boundary MI.",
    ),
    "morph_shorthand_finnish": (
        "Morph Shorthand (Finnish)",
        "Historical Cipher",
        "Syntactic stem-and-ending shorthand cipher encrypting real Finnish (Kalevala) while preserving word boundaries, agglutinative morphology, topicality (PgMI 0.282), and scribal ligature boundary coupling (BdMI 0.183). Breaks Greshko's Naibbe 7/14 cipher ceiling with 8/14 (z=1.06), yet real-language stem diversity still pushes H2 to 2.62 bits and suppresses adjacent quasi-repeats (0.99%).",
    ),
    "morph_shorthand_latin": (
        "Morph Shorthand (Latin)",
        "Historical Cipher",
        "Syntactic stem-and-ending shorthand cipher on Classical Latin preserving word boundaries and ligature coupling (BdMI 0.181). Ties Naibbe at 7/14 with lower z-distance (1.29 vs 1.52), while hitting the real-language stem-entropy floor (H2 2.69).",
    ),
    "naibbe_cipher_italian": (
        "Naibbe Cipher (Italian)",
        "Historical Cipher",
        "Official Greshko (2025/2026) 6-table, 78-card Naibbe cipher on Dante's Italian (~5,704 types). Passes 7/14 (z=1.51), nailing word-internal morphology and length symmetry, while collapsing on cross-page topicality (0.005), cross-word boundary MI (0.0026), and hapax ratio (32.6% vs 69.3%).",
    ),
    "naibbe_cipher_latin": (
        "Naibbe Cipher (Latin)",
        "Historical Cipher",
        "Official Greshko (2025/2026) 6-table, 78-card Naibbe cipher on Latin (~5,922 types). Passes 7/14 (z=1.52) with near-identical profile to Italian Naibbe, failing topicality (-0.001) and cross-word boundary coupling (0.0023).",
    ),
    "mandarin_pinyin": (
        "Mandarin Pinyin (Syllables)",
        "Natural Language",
        "Dream of the Red Chamber as toneless space-delimited Pinyin syllables. Leads unencoded natural languages (5/14), matching H2, H3, rigidity, topicality, and length-frequency correlation, but collapses on Heaps' beta (0.11) due to the closed ~388-syllable pool.",
    ),
    "mandarin_pinyin_words": (
        "Mandarin Pinyin (Words)",
        "Natural Language",
        "Same Red Chamber text segmented into real Chinese words via jieba (9,416 types). Recovers Zipf, Heaps' beta, exact repeats, and length-frequency correlation (4/14, z=1.80), but multi-syllable words break low H2 (2.75) and slot rigidity (0.40).",
    ),
    "finnish": (
        "Finnish (Kalevala)",
        "Natural Language",
        "Agglutinative epic poetry with native Finnish diacritics preserved. Matches Heaps' beta, word-length CV, topicality, and length-frequency correlation (4/14), failing H2, H3, rigidity, and boundary effects.",
    ),
    "italian": (
        "Italian (Divina Commedia)",
        "Natural Language",
        "14th-century Tuscan Italian contemporaneous with the manuscript. Matches Zipf, Heaps' beta, and length-frequency correlation (3/14), failing H2, rigidity, symmetry, and boundary effects.",
    ),
    "latin": (
        "Latin (Caesar + Virgil)",
        "Natural Language",
        "Classical Latin prose and verse. Matches Heaps' beta, word-length CV, and length-frequency correlation (3/14), failing H2, H3, rigidity, quasi-repeats, and boundary asymmetries.",
    ),
    "english_herbal": (
        "English (Culpeper Herbal)",
        "Natural Language",
        "Historical botanical herbal prose (body text, TOC excluded). Matches Zipf slope and length-frequency correlation (2/14).",
    ),
    "word_nomenclature": (
        "Word-Level Slot Nomenclature",
        "Historical Cipher",
        "Whole-word slot codebook on Latin. Preserves Heaps' beta and word-length CV (3/14, z=1.65), failing H2, H3, boundary MI, and line-boundary enrichment.",
    ),
    "monoalphabetic_cipher": (
        "Monoalphabetic Cipher",
        "Historical Cipher",
        "Strict 1-to-1 substitution of Latin. Information-theoretically invariant under H2, H3, and boundary MI, matching raw Latin (3/14).",
    ),
    "vigenere_cipher": (
        "Vigenère Cipher",
        "Historical Cipher",
        "Polyalphabetic cipher on Latin. Inflates H2 to 4.27 bits; running key phase locks adjacent word boundaries (BdMI 0.1569) while destroying character predictability (3/14).",
    ),
    "cardan_grille_single": (
        "Cardan Grille (Single Table)",
        "Hoax Model",
        "Rugg (2004)-style sliding grille over a single syllable table (4/14). Hits H2, H3, rigidity, and length skew, collapsing on topicality, Heaps' beta, and boundary MI.",
    ),
    "cardan_grille_multisection": (
        "Cardan Grille (5-Section)",
        "Hoax Model",
        "Switching 5 distinct grille tables overshoots cross-page MI while failing Heaps' beta, exact repeats, Zipf length-frequency, and line boundaries (3/14).",
    ),
    "self_citation_hoax": (
        "Self-Citation Hoax (Timm)",
        "Hoax Model",
        "Timm & Schinner (2020)-style copy-and-mutate algorithm (3/14). Matches LenCV, topicality, and length-frequency, failing H2, Zipf, length skew, boundary MI, and over-generating quasi-repeats.",
    ),
}

rows = []


def pack(cid, m, score_obj, v1_score_obj):
    name, cat, autopsy = META.get(cid, (cid, "Other", ""))
    total = score_obj["total_tests"] if score_obj else ev["score"]["total_tests"]
    return {
        "id": cid,
        "name": name,
        "category": cat,
        "autopsy": autopsy,
        "metrics": m,
        "passed": score_obj["passed_count"] if score_obj else total,
        "total": total,
        "v1_passed": v1_score_obj["passed_count"] if v1_score_obj else 10,
        "survival": score_obj["survival_score"] if score_obj else 100.0,
        "z_dist": score_obj["z_distance"] if score_obj else 0.0,
        "tests": score_obj["tests"] if score_obj else {},
    }


rows.append(pack("voynich_ZL3b-n", ref_m, None, None))
rows.append(pack("evolved_hybrid", ev["metrics"], ev["score"], ev["v1_score"]))
for cid, entry in bench["results"].items():
    if cid == "voynich_ZL3b-n":
        continue
    rows.append(pack(cid, entry["metrics"], entry["score"], entry.get("v1_score")))

ref_row = rows[0]
contender_rows = sorted(rows[1:], key=lambda x: (-x["passed"], x["z_dist"]))

ev_total = ev["score"]["total_tests"]
ev_params = ev["params"]
div = strat["currier_divergence"]
svd = div["unsupervised_svd"]
p_page = calib["permutation_tests"]["excess_page_mi"]
p_bound = calib["permutation_tests"]["excess_boundary_mi"]
voy_ho = heldout["systems"]["voynich_ZL3b-n"]["heldout"]
hoax_ho = heldout["systems"]["chained_markov_grille"]["heldout"]

cat_counts = {
    "All": len(contender_rows),
    "Natural Language": sum(1 for r in contender_rows if r["category"] == "Natural Language"),
    "Historical Cipher": sum(1 for r in contender_rows if r["category"] == "Historical Cipher"),
    "Hoax Model": sum(1 for r in contender_rows if r["category"] == "Hoax Model"),
    "Adversarial": sum(1 for r in contender_rows if r["category"] == "Adversarial"),
}

# Trim large per-seed runs arrays from embedded HTML payload so docs/index.html stays lightweight
heldout_slim = {k: v for k, v in heldout.items() if k != "chained_grille_multiseed"}
heldout_slim["chained_grille_multiseed"] = {k: v for k, v in ch_ms.items() if k != "runs"}
ms_slim = {k: v for k, v in ms.items() if k != "runs"}

payload = {
    "reference": ref_row,
    "contenders": contender_rows,
    "ablation": evo["ablation"],
    "ablation_multiseed": evo.get("ablation_multiseed"),
    "best_params": ev_params,
    "best_score": ev["score"],
    "multi_seed": ms_slim,
    "best_sample": ev["sample_text"],
    "stratification": strat,
    "naibbe_stress": naibbe_stress["variants"],
    "naibbe_multiseed": naibbe_stress.get("multi_seed_summary"),
    "calibration": calib,
    "sensitivity": sens,
    "heldout": heldout_slim,
    "representation": rep_rob,
    "residuals": res_aud,
    "cipher_frontier": cf_aud,
    "natural_experiments": nat_aud,
}

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>voynich-bench v{__version__}: The Voynich Manuscript Falsification Benchmark</title>
<style>
  :root {{
    --bg: #0f1419; --card: #171e26; --card2: #1d2630; --border: #2a3542;
    --text: #e6edf3; --muted: #8b949e; --accent: #2dd4bf;
    --pass-bg: rgba(34,197,94,0.16); --pass-fg: #4ade80;
    --fail-bg: rgba(239,68,68,0.15); --fail-fg: #f87171;
    --crimson: #ef4444; --blue: #38bdf8; --orange: #fb923c; --purple: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.55;
  }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ border-bottom: 1px solid var(--border); padding-bottom: 22px; margin-bottom: 26px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
  .badge {{
    font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
    background: var(--card2); border: 1px solid var(--border); color: var(--accent);
  }}
  h1 {{ margin: 0 0 8px; font-size: 30px; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 15.5px; max-width: 950px; margin: 0; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 26px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  }}
  .kpi .k-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .k-val {{ font-size: 25px; font-weight: 700; margin: 4px 0 2px; }}
  .kpi .k-sub {{ font-size: 12.5px; color: var(--muted); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; align-items: center; }}
  .btn {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500;
    transition: all 0.15s ease;
  }}
  .btn:hover {{ border-color: var(--accent); }}
  .btn.active {{ background: var(--accent); color: #081214; border-color: var(--accent); font-weight: 700; }}
  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px; margin-bottom: 24px; overflow-x: auto;
  }}
  h2 {{ margin: 0 0 12px; font-size: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; min-width: 1080px; }}
  table.compact {{ min-width: 720px; }}
  th, td {{ padding: 9px 6px; text-align: center; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; }}
  td:first-child, th:first-child {{ text-align: left; padding-left: 10px; }}
  tr.clickable {{ cursor: pointer; transition: background 0.12s; }}
  tr.clickable:hover {{ background: var(--card2); }}
  tr.selected {{ background: rgba(45,212,191,0.10); }}
  .pill {{
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-weight: 700; font-size: 11px;
  }}
  .pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
  .fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
  .ref-row {{ background: rgba(239,68,68,0.08); font-weight: 600; }}
  .cat-tag {{
    font-size: 10.5px; padding: 2px 7px; border-radius: 999px; font-weight: 600;
    border: 1px solid var(--border); margin-left: 5px; vertical-align: middle;
  }}
  .cat-Natural {{ color: var(--blue); border-color: rgba(56,189,248,0.4); }}
  .cat-Historical {{ color: var(--orange); border-color: rgba(251,146,60,0.4); }}
  .cat-Hoax {{ color: var(--purple); border-color: rgba(192,132,252,0.4); }}
  .cat-Adversarial {{ color: var(--accent); border-color: rgba(45,212,191,0.5); }}
  .cat-Reference {{ color: var(--crimson); border-color: rgba(239,68,68,0.5); }}
  .autopsy-box {{
    background: var(--card2); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-top: 16px;
  }}
  .autopsy-title {{ font-size: 16px; font-weight: 700; margin-bottom: 6px; }}
  .autopsy-text {{ color: #cbd5e1; font-size: 14px; margin-bottom: 12px; }}
  .metric-chips {{ display: flex; flex-wrap: wrap; gap: 7px; }}
  .m-chip {{
    font-size: 11.5px; padding: 4px 9px; border-radius: 8px; border: 1px solid var(--border);
  }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }}
  .ab-row {{ display: flex; align-items: center; gap: 12px; margin-bottom: 11px; }}
  .ab-name {{ width: 175px; font-size: 12.5px; font-weight: 600; flex-shrink: 0; }}
  .ab-bar-wrap {{ flex: 1; background: #0b0f14; border-radius: 8px; height: 24px; overflow: hidden; border: 1px solid var(--border); }}
  .ab-bar {{ height: 100%; display: flex; align-items: center; padding-left: 10px; font-size: 11.5px; font-weight: 700; color: #081214; }}
  .ab-note {{ width: 200px; font-size: 11.5px; color: var(--muted); flex-shrink: 0; }}
  .stat-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
  .stat-pill {{
    background: var(--card2); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 12px; font-size: 12.5px; color: var(--text);
  }}
  .stat-pill strong {{ color: var(--accent); }}
  .fig-img {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); display: block; }}
  code {{
    background: #0b0f14; padding: 2px 6px; border-radius: 5px; font-size: 12px; color: var(--accent);
  }}
  footer {{ color: var(--muted); font-size: 12.5px; text-align: center; margin-top: 32px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="badge-row">
      <span class="badge">voynich-bench v{__version__}</span>
      <span class="badge">ZL3b-n IVTFF ({voy_entry['tokens']:,} tokens)</span>
      <span class="badge">{ev_total} Calibrated Constraints + 5 Blind Held-Out Tests</span>
      <span class="badge">{len(rows)} Systems Benchmarked</span>
      <a class="badge" href="{REPO_URL}" target="_blank" rel="noopener">GitHub Repository</a>
      <a class="badge" href="{REPO_URL}/blob/main/docs/REFERENCES.md" target="_blank" rel="noopener">References</a>
    </div>
    <h1>The Voynich Manuscript Falsification Benchmark</h1>
    <p class="subtitle">
      The Grand Showdown between 15th-century hand-executable hoax generators, real-language syntactic shorthand ciphers, Greshko's 6-table Naibbe cipher, and natural languages — followed by a blind held-out forensic audit that still unmasks a perfect 14/14 hoax.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-label">Hoax Champion (15c Chained Grille)</div>
      <div class="k-val" style="color: var(--purple);">{ch_entry['score']['passed_count']} / {ev_total}</div>
      <div class="k-sub">{ch_ms['passed_mean']:.2f}±{ch_ms['passed_std']:.2f}/14 across {ch_ms['n_seeds']:,} seeds ({ch_ms.get('perfect_14_rate', ch_ms['perfect_14_count']/max(ch_ms['n_seeds'],1))*100:.1f}% perfect, 95% CI [{ch_ms.get('perfect_14_ci95_low', 0)*100:.1f}%, {ch_ms.get('perfect_14_ci95_high', 0)*100:.1f}%])</div>
    </div>
    <div class="kpi">
      <div class="k-label">Cipher Champion (Morph Shorthand)</div>
      <div class="k-val" style="color: var(--orange);">{fin_ciph['score']['passed_count']} / {ev_total}</div>
      <div class="k-sub">Beats official 6-table Naibbe (7/14, z=1.51) with z={fin_ciph['score']['z_distance']:.2f}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Held-Out Unmasking (#1 LenAC1)</div>
      <div class="k-val" style="color: var(--crimson);">+{voy_ho['word_len_lag1_autocorr']:.4f}</div>
      <div class="k-sub">Single-glyph +{heldout.get('voynich_confounders', {}).get('slices', {}).get('full_eva_collapsed', {}).get('word_len_lag1_autocorr', voy_ho['word_len_lag1_autocorr']):.4f} vs 14/14 Hoax +{hoax_ho['word_len_lag1_autocorr']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Deep Residual (#1 char_skip2_MI)</div>
      <div class="k-val" style="color: var(--blue);">{res_aud['systems']['voynich_real']['residuals']['char_skip2_MI']['mean']:.3f} b</div>
      <div class="k-sub">AUC=1.000 vs 14/14 Hoax ({res_aud['systems']['chained_markov_grille']['residuals']['char_skip2_MI']['mean']:.3f}) &amp; CREMMA ({res_aud['systems']['medieval_latin_cremma']['residuals']['char_skip2_MI']['mean']:.3f}); AUC_int={res_aud['internal_calibration_auc']['char_skip2_MI']:.3f}</div>
    </div>
  </div>

  <div class="panel">
    <h2>Grand Showdown &amp; Blind Held-Out Forensic Audit (v0.5 Bias-Corrected)</h2>
    <p style="color:var(--muted); font-size:13.5px; margin-top:0;">
      Even after our 15th-century Chained Markov-Slot Grille cracks all <strong>14/14</strong> benchmark constraints (<code>z = {ch_entry['score']['z_distance']:.2f}</code>, <code>{ch_ms['passed_mean']:.2f}±{ch_ms['passed_std']:.2f}/14</code> over <strong>{ch_ms['n_seeds']:,} seeds</strong>), two unseen physical/scribal signatures — <strong>adjacent word-length autocorrelation</strong> and <strong>line-initial word lengthening</strong> (which holds across Currier A/B, Scribes 1–5, continuation lines, and single-glyph EVA collapse) — separate MS 408 from every synthetic model with zero 95% CI overlap. <em>v0.5 correction</em>: Within-Line / Cross-Line BMI now report finite-sample bias-corrected <strong>Excess MI</strong> (eliminating v0.4 plug-in sample-size artifacts where natural languages showed &lt;1× reset ratios; Latin is now ~1.0× while Voynich drops +{voy_ho.get('bmi_line_reset_drop', 0.1665):.4f} bits).
    </p>
    <img class="fig-img" src="figures/voynich_grand_showdown_heldout.png" alt="Grand Showdown and Blind Held-Out Audit" style="margin-bottom:18px;" />
    <table class="compact">
      <thead>
        <tr>
          <th>System</th>
          <th>v2 Score</th>
          <th>Excess In-Line BMI</th>
          <th>Excess Cross-Line BMI</th>
          <th>Reset Drop (Δ bits)</th>
          <th>Word Bigram MI</th>
          <th>Len Lag-1 AC</th>
          <th>Line Init/Fin (Init/Mid)</th>
          <th>Hapax %</th>
        </tr>
      </thead>
      <tbody id="heldout-body"></tbody>
    </table>
  </div>

  <div class="panel">
    <h2>v0.6 Methodological Frontier: Blind Residuals, Cipher Trilemma, IVTFF Robustness &amp; Historical Controls</h2>
    <p style="color:var(--muted); font-size:13.5px; margin-top:0;">
      <strong>Four v0.6.0 scientific corrections &amp; discoveries:</strong>
      (1) <strong>Physical line-width fair audit</strong> shows greedy wrapping at 43 chars/line induces <code>Init/Fin = 1.09–1.26×</code> on every language &amp; hoax via the renewal inspection paradox (whereas real hyphenated historical MSS — <em>CREMMA 12–16c Latin</em> <code>0.974×</code> and <em>Copiale 1730s German</em> <code>0.994×</code> — split words across margins with negative <code>ResetDrop</code>);
      (2) <strong>Alphabet-blind multi-scale residuals</strong> (calibrated against Voynich odd-vs-even quire <code>AUC_internal</code>) expose the 14/14 hoax at <code>AUC = 0.965–1.000</code> on <code>char_skip2_MI</code>, <code>intra_word_FL|M</code>, <code>ed1_lag2..10</code>, and <code>top30_gap_CV_burst</code> — even after a minimal 2-rule red-team patch breaks legacy <code>LenAC1</code> &amp; <code>Line Init</code>;
      (3) <strong>100% lossless round-trip ciphers</strong> prove the true cipher wall is a 3-way trilemma (<code>H2 ≈ 2.15</code>, <code>L ≈ 5.0</code>, <code>H(P|C) = 0</code> cannot hold simultaneously for European prose);
      (4) <strong>IVTFF representation audit</strong> flags <code>word_len_skew</code> (<code>1.51× tol</code>) as fragile to the 2,748 uncertain comma spaces.
    </p>
    <img class="fig-img" src="figures/voynich_v06_frontier.png" alt="v0.6 Methodological Frontier" style="margin-bottom:18px;" />
    <div class="grid-2">
      <div>
        <h3 style="margin:0 0 8px 0; font-size:14.5px;">Alphabet-Blind Residuals &amp; Historical MS Controls</h3>
        <table class="compact">
          <thead>
            <tr>
              <th>System</th>
              <th>skip2 MI</th>
              <th>FL|M MI</th>
              <th>ed1 Lag5</th>
              <th>Burst CV</th>
              <th>LenAC1</th>
            </tr>
          </thead>
          <tbody id="residual-body"></tbody>
        </table>
      </div>
      <div>
        <h3 style="margin:0 0 8px 0; font-size:14.5px;">Rate–Length–Ambiguity Cipher Trilemma</h3>
        <table class="compact">
          <thead>
            <tr>
              <th>Cipher Point</th>
              <th>H(P|C)</th>
              <th>Mean L</th>
              <th>H2</th>
              <th>Rigid</th>
              <th>QRep %</th>
            </tr>
          </thead>
          <tbody id="frontier-body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="panel">
    <h2>v0.7 Manuscript-Internal Natural Experiments, 5 Independent Transliterations &amp; Spectral Homophony</h2>
    <p style="color:var(--muted); font-size:13.5px; margin-top:0;">
      <strong>Three zero-GPU v0.7.0 scientific probes:</strong>
      (1) <strong>Mid-line botanical drawing gaps (<code>&lt;-&gt;</code>/<code>&lt;~&gt;</code>, N={nat_aud['drawing_gap_experiment']['pair_comparisons']['drawing_gap_same_line']['n']})</strong> destroy <strong>{nat_aud['drawing_gap_experiment']['gap_bmi_drop_pct_vs_matched']:.1f}%</strong> of Excess Boundary MI (<code>+0.2012 → +0.0221, z=1.9</code>, identical to a full line break <code>+0.0236</code>) while <code>LenAC1</code> survives unscathed (<code>+0.1113</code>), causally decoupling local quill/layout-boundary chaining from macro-register word-length clustering;
      (2) <strong>All 5 independent IVTFF 2.0 transliterations</strong> (ZL3b-n, Takahashi, Currier, FSG, and 162-glyph v101) reproduce every deep signature (<code>H2 = 2.15–2.57</code>, <code>ResetDrop = +0.14–0.19</code>, <code>LenAC1 = +0.15–0.21</code>, <code>skip2_MI = 0.66–0.88</code>, <code>FL|M = 0.07–0.09</code>);
      (3) <strong>Distributional homophone-rank analysis</strong> shows Voynich's effective SVD transition rank stays invariant at <code>~5–7</code> across every alphabet from <code>K=20</code> (EVA) to <code>K=52</code> (v101, <code>82.7%</code> contextual allographs), distinct from 1730s Copiale homophonic cipher (<code>K=85, EffR=15.0</code>).
    </p>
    <img class="fig-img" src="figures/voynich_v07_natural_experiments.png" alt="v0.7 Natural Experiments and 5 Independent Transliterations" style="margin-bottom:18px;" />
    <table class="compact">
      <thead>
        <tr>
          <th>Independent IVTFF 2.0 Transliteration</th>
          <th>Tokens</th>
          <th>Folios</th>
          <th>K</th>
          <th>H2</th>
          <th>Reset Drop</th>
          <th>LenAC1</th>
          <th>skip2 MI</th>
          <th>FL|M MI</th>
          <th>ed1 Lag5</th>
        </tr>
      </thead>
      <tbody id="translit-body"></tbody>
    </table>
  </div>

  <div class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
      <h2 style="margin:0;">Full v2 Forensic Leaderboard ({len(rows)} Systems × {ev_total} Constraints)</h2>
      <div class="controls" style="margin:0;">
        <button class="btn active" onclick="filterCat('All', this)">All ({cat_counts['All']})</button>
        <button class="btn" onclick="filterCat('Natural Language', this)">Natural Languages ({cat_counts['Natural Language']})</button>
        <button class="btn" onclick="filterCat('Historical Cipher', this)">Historical Ciphers ({cat_counts['Historical Cipher']})</button>
        <button class="btn" onclick="filterCat('Hoax Model', this)">Hoax Models ({cat_counts['Hoax Model']})</button>
        <button class="btn" onclick="filterCat('Adversarial', this)">Adversarial AI ({cat_counts['Adversarial']})</button>
      </div>
    </div>
    <table id="lb-table">
      <thead>
        <tr>
          <th>System</th>
          <th>v2 Pass</th>
          <th>v1</th>
          <th>Z-Dist</th>
          <th>H2</th>
          <th>H3</th>
          <th>Zipf</th>
          <th>Heaps</th>
          <th>Skew</th>
          <th>Rigid</th>
          <th>ExRep%</th>
          <th>QRep%</th>
          <th>LnStr</th>
          <th>LnEnd</th>
          <th>PgMI</th>
          <th>BndMI</th>
        </tr>
      </thead>
      <tbody id="lb-body"></tbody>
    </table>

    <div class="autopsy-box" id="autopsy"></div>
  </div>

  <div class="two-col">
    <div class="panel">
      <h2>Greshko Naibbe Cipher Stress Test (6 Variants)</h2>
      <p style="color:var(--muted); font-size:13px; margin-top:0;">
        Testing whether section-switched 78-card decks (2-section and 5-section) and explicit line-end rules break the topicality and boundary walls.
      </p>
      <table class="compact">
        <thead>
          <tr>
            <th>Naibbe Variant</th>
            <th>Types</th>
            <th>v1</th>
            <th>v2</th>
            <th>Z-Dist</th>
            <th>PgMI</th>
            <th>BndMI</th>
            <th>LnEnd</th>
          </tr>
        </thead>
        <tbody id="naibbe-body"></tbody>
      </table>
    </div>

    <div class="panel">
      <h2>Empirical Calibration &amp; Hierarchical Permutations (v0.5)</h2>
      <div class="stat-row">
        <span class="stat-pill">PageMI Perm ({p_page['n_permutations']:,}): <strong>z={p_page['z_score']:.1f}, p={p_page['p_value']:.1e}</strong></span>
        <span class="stat-pill">BoundMI Perm ({p_bound['n_permutations']:,}): <strong>z={p_bound['z_score']:.1f}, p={p_bound['p_value']:.1e}</strong></span>
        <span class="stat-pill">Within-Line BoundMI: <strong>{calib.get('hierarchical_permutation_tests', {}).get('boundary_mi_within_line', {}).get('excess_mi', 0.1486)/max(p_bound['excess_mi'], 1e-6)*100:.1f}% survives</strong></span>
        <span class="stat-pill">Within-Section 227-Folio MI: <strong>{calib.get('hierarchical_permutation_tests', {}).get('folio_mi_227_within_section', {}).get('excess_mi', 0.1704)/max(calib.get('hierarchical_permutation_tests', {}).get('folio_mi_227_global', {}).get('excess_mi', 0.3198), 1e-6)*100:.1f}% survives</strong></span>
        <span class="stat-pill">EVA→Single-Glyph H2: <strong>{sens['voynich_eva']['h2_cond']:.2f} → {sens['voynich_single_glyph']['h2_cond']:.2f}</strong></span>
      </div>
      <p style="color:var(--muted); font-size:12.5px; margin-top:0;">
        v0.5 adds unbiased without-replacement half-sampling (<code>m=n/2</code>, {calib['config'].get('n_subsamples', calib['config']['n_bootstrap']):,} replicates; 0/13 full metrics outside 95% CI vs v0.4 bootstrap duplication bias on <code>zipf_len_freq_corr</code>).
      </p>
      <table class="compact">
        <thead>
          <tr>
            <th>Metric</th>
            <th>Voynich</th>
            <th>Rule</th>
            <th>Quire SE</th>
            <th>Quire-Half SD</th>
            <th>Folio-Half SD</th>
            <th>Tol / SE</th>
          </tr>
        </thead>
        <tbody id="calib-body"></tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2>Manuscript Stratification: Currier A/B and Davis (2020) Scribes 1–5</h2>
    <div class="stat-row">
      <span class="stat-pill">Currier A/B JSD: <strong>{div['jensen_shannon_bits']:.3f} bits</strong></span>
      <span class="stat-pill">Vocabulary Jaccard: <strong>{div['vocab_jaccard'] * 100:.1f}%</strong> ({div['shared_types']:,} shared types)</span>
      <span class="stat-pill">Unsupervised SVD PC1: <strong>{svd['correct']}/{svd['n_folios']} ({svd['accuracy'] * 100:.1f}%)</strong></span>
      <span class="stat-pill">Line-Start Peak: <strong>EVA 'p' {ref_m['line_start_enrichment']:.2f}×</strong></span>
      <span class="stat-pill">Line-End Peak: <strong>EVA 'g' {ref_m['line_end_enrichment']:.2f}×</strong> ('m' 14.27×)</span>
    </div>
    <table class="compact">
      <thead>
        <tr>
          <th>Stratum</th>
          <th>Folios</th>
          <th>Tokens</th>
          <th>Currier Mix</th>
          <th>H2</th>
          <th>H3</th>
          <th>Skew</th>
          <th>Rigid</th>
          <th>LnStr</th>
          <th>LnEnd</th>
          <th>PgMI</th>
          <th>BndMI</th>
        </tr>
      </thead>
      <tbody id="strat-body"></tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Master Summary Figure (19 Systems × 14 Constraints)</h2>
    <img class="fig-img" src="figures/voynich_impossibility_frontier.png" alt="voynich-bench Master Results" />
  </div>

  <footer>
    Built with <a href="{REPO_URL}" target="_blank" rel="noopener"><code>voynich-bench</code></a> v{__version__} · Code under MIT License · ZL3b-n courtesy of <a href="https://www.voynich.nu/" target="_blank" rel="noopener">voynich.nu</a> · Naibbe tables adapted from Greshko (2025, MIT)
  </footer>
</div>

<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};
const TABLE_KEYS = ["h2_cond","h3_cond","zipf_alpha","heaps_beta","word_len_skew","pos_rigidity","adj_exact_rep_pct","adj_quasi_rep_pct","line_start_enrichment","line_end_enrichment","excess_page_mi","excess_boundary_mi"];
const ALL_KEYS = ["h2_cond","h3_cond","zipf_alpha","heaps_beta","word_len_cv","pos_rigidity","adj_exact_rep_pct","adj_quasi_rep_pct","line_end_enrichment","excess_page_mi","zipf_len_freq_corr","word_len_skew","excess_boundary_mi","line_start_enrichment"];
const SHORT = {{
  h2_cond:"H2", h3_cond:"H3", zipf_alpha:"Zipf", heaps_beta:"Heaps", word_len_cv:"LenCV",
  pos_rigidity:"Rigid", adj_exact_rep_pct:"ExRep%", adj_quasi_rep_pct:"QRep%",
  line_end_enrichment:"LnEnd", excess_page_mi:"PgMI", zipf_len_freq_corr:"LenFrq",
  word_len_skew:"Skew", excess_boundary_mi:"BndMI", line_start_enrichment:"LnStr"
}};
let currentFilter = "All";
let selectedId = DATA.contenders[0].id;

function catClass(cat) {{ return "cat-" + cat.split(" ")[0]; }}

function fmtCell(val, k) {{
  if (k === "line_end_enrichment" || k === "line_start_enrichment") return val.toFixed(2) + "×";
  if (k === "excess_boundary_mi") return val.toFixed(4);
  if (k === "excess_page_mi" || k === "zipf_len_freq_corr") return val.toFixed(3);
  return val.toFixed(2);
}}

function renderTable() {{
  const tbody = document.getElementById("lb-body");
  tbody.innerHTML = "";

  const ref = DATA.reference;
  const rTr = document.createElement("tr");
  rTr.className = "ref-row";
  rTr.innerHTML = `<td>★ ${{ref.name}} <span class="cat-tag cat-Reference">TARGET</span></td>` +
    `<td>REF</td><td>REF</td><td>0.00</td>` +
    TABLE_KEYS.map(k => `<td>${{fmtCell(ref.metrics[k], k)}}</td>`).join("");
  tbody.appendChild(rTr);

  const list = DATA.contenders.filter(c => currentFilter === "All" || c.category === currentFilter);
  const sel = list.find(c => c.id === selectedId) || list[0] || null;
  selectedId = sel ? sel.id : null;

  list.forEach(c => {{
    const tr = document.createElement("tr");
    tr.className = "clickable" + (c.id === selectedId ? " selected" : "");
    tr.onclick = () => {{ selectedId = c.id; renderTable(); }};
    tr.innerHTML = `<td>${{c.name}} <span class="cat-tag ${{catClass(c.category)}}">${{c.category}}</span></td>` +
      `<td><span class="pill ${{c.passed >= 10 ? 'pass' : 'fail'}}">${{c.passed}}/${{c.total}}</span></td>` +
      `<td>${{c.v1_passed}}/10</td>` +
      `<td>${{c.z_dist.toFixed(2)}}</td>` +
      TABLE_KEYS.map(k => {{
        const ok = c.tests[k] && c.tests[k].passed;
        return `<td><span class="pill ${{ok ? 'pass' : 'fail'}}">${{fmtCell(c.metrics[k], k)}}</span></td>`;
      }}).join("");
    tbody.appendChild(tr);
  }});

  if (sel) renderAutopsy(sel);
}}

function renderAutopsy(c) {{
  const box = document.getElementById("autopsy");
  const chips = ALL_KEYS.map(k => {{
    const t = c.tests[k];
    const ok = t && t.passed;
    const rule = t ? t.rule : "";
    return `<span class="m-chip ${{ok ? 'pass' : 'fail'}}">${{SHORT[k]}}: ${{fmtCell(c.metrics[k], k)}} (${{rule}}, ${{ok ? 'PASS' : 'FAIL'}})</span>`;
  }}).join("");
  box.innerHTML = `
    <div class="autopsy-title">Forensic Breakdown: ${{c.name}} (${{c.passed}}/${{c.total}} v2, ${{c.v1_passed}}/10 v1, z-distance ${{c.z_dist.toFixed(2)}})</div>
    <div class="autopsy-text">${{c.autopsy}}</div>
    <div class="metric-chips">${{chips}}</div>
  `;
}}

function filterCat(cat, btn) {{
  currentFilter = cat;
  document.querySelectorAll(".controls .btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderTable();
}}

function renderHeldout() {{
  const tbody = document.getElementById("heldout-body");
  const refH = DATA.heldout.systems["voynich_ZL3b-n"].heldout;
  tbody.innerHTML = Object.entries(DATA.heldout.systems).map(([k, s]) => {{
    const h = s.heldout;
    const isRef = k === "voynich_ZL3b-n";
    const v2 = isRef ? "REF" : `${{s.v2_passed}}/${{s.v2_total}}`;
    const acStr = (h.word_len_lag1_autocorr >= 0 ? "+" : "") + h.word_len_lag1_autocorr.toFixed(4);
    const acOk = Math.abs(h.word_len_lag1_autocorr - refH.word_len_lag1_autocorr) <= 0.05;
    const lrOk = Math.abs(h.line_init_final_len_ratio - refH.line_init_final_len_ratio) <= 0.06;
    const ew = h.excess_within_line_bmi !== undefined ? h.excess_within_line_bmi : h.within_line_bmi;
    const ec = h.excess_cross_line_bmi !== undefined ? h.excess_cross_line_bmi : h.cross_line_bmi;
    const dr = h.bmi_line_reset_drop !== undefined ? h.bmi_line_reset_drop : (ew - ec);
    const drStr = (dr >= 0 ? "+" : "") + dr.toFixed(4);
    const imStr = h.line_init_mid_len_ratio !== undefined ? ` (${{h.line_init_mid_len_ratio.toFixed(3)}}×)` : "";
    return `
      <tr class="${{isRef ? 'ref-row' : ''}}">
        <td><strong>${{isRef ? '★ ' : ''}}${{s.label}}</strong></td>
        <td>${{v2}}</td>
        <td>${{ew.toFixed(4)}}</td>
        <td>${{ec.toFixed(4)}}</td>
        <td>${{drStr}}</td>
        <td>${{h.excess_word_bigram_mi.toFixed(3)}}</td>
        <td><span class="pill ${{acOk ? 'pass' : 'fail'}}">${{acStr}}</span></td>
        <td><span class="pill ${{lrOk ? 'pass' : 'fail'}}">${{h.line_init_final_len_ratio.toFixed(3)}}×${{imStr}}</span></td>
        <td>${{h.hapax_legomena_pct.toFixed(1)}}%</td>
      </tr>
    `;
  }}).join("");
}}

function renderNaibbeStress() {{
  const tbody = document.getElementById("naibbe-body");
  const msMap = DATA.naibbe_multiseed ? DATA.naibbe_multiseed.variants : null;
  tbody.innerHTML = Object.entries(DATA.naibbe_stress).map(([key, v]) => {{
    const ms = msMap && msMap[key] ? msMap[key].stats : null;
    const v2Txt = ms ? `${{ms.v2_passed.mean.toFixed(2)}}±${{ms.v2_passed.std.toFixed(2)}}` : `${{v.v2_score.passed_count}}/14`;
    const zTxt = ms ? `${{ms.v2_z_distance.mean.toFixed(2)}}` : v.v2_score.z_distance.toFixed(2);
    const pgTxt = ms ? `${{ms.excess_page_mi.mean.toFixed(3)}}` : v.metrics.excess_page_mi.toFixed(3);
    const bdTxt = ms ? `${{ms.excess_boundary_mi.mean.toFixed(4)}}` : v.metrics.excess_boundary_mi.toFixed(4);
    return `
    <tr>
      <td><strong>${{v.label}}</strong></td>
      <td>${{v.types.toLocaleString()}}</td>
      <td>${{v.v1_score.passed_count}}/10</td>
      <td><span class="pill ${{v.v2_score.passed_count >= 7 ? 'pass' : 'fail'}}">${{v2Txt}}</span></td>
      <td>${{zTxt}}</td>
      <td>${{pgTxt}}</td>
      <td>${{bdTxt}}</td>
      <td>${{v.metrics.line_end_enrichment.toFixed(2)}}×</td>
    </tr>
  `;
  }}).join("");
}}

function renderCalibration() {{
  const tbody = document.getElementById("calib-body");
  const audit = DATA.calibration.tolerance_audit;
  const focus = ["h2_cond","h3_cond","zipf_alpha","heaps_beta","pos_rigidity","word_len_skew","excess_page_mi","excess_boundary_mi","line_start_enrichment","line_end_enrichment"];
  tbody.innerHTML = focus.map(k => {{
    const a = audit[k];
    const qsd = (a.quire_half_std !== undefined && a.quire_half_std !== null) ? a.quire_half_std.toFixed(4) : "N/A";
    const fsd = (a.folio_half_std !== undefined && a.folio_half_std !== null) ? a.folio_half_std.toFixed(4) : "N/A";
    const ratio = a.tol_over_jack_se !== undefined ? a.tol_over_jack_se.toFixed(2) + "×" : "1-sided";
    return `
      <tr>
        <td><code>${{k}}</code></td>
        <td>${{fmtCell(a.voynich_value, k)}}</td>
        <td>${{a.rule}}</td>
        <td>${{a.jackknife_se.toFixed(4)}}</td>
        <td>${{qsd}}</td>
        <td>${{fsd}}</td>
        <td>${{ratio}}</td>
      </tr>
    `;
  }}).join("");
}}

function renderStratification() {{
  const tbody = document.getElementById("strat-body");
  const s = DATA.stratification;
  const rows = [];
  for (const d of ["A", "B"]) {{
    if (s.currier_dialects[d]) {{
      const e = s.currier_dialects[d];
      rows.push({{ label: `Currier ${{d}}`, folios: e.folio_count, tokens: e.tokens, mix: `100% ${{d}}`, m: e.metrics }});
    }}
  }}
  for (const i of ["1", "2", "3", "4", "5"]) {{
    const key = "scribe_" + i;
    if (s.scribes[key]) {{
      const e = s.scribes[key];
      const mix = Object.entries(e.currier_folios).map(([k, v]) => `${{k}}:${{v}}`).join(", ");
      rows.push({{ label: `Scribe ${{i}} (Davis 2020)`, folios: e.folio_count, tokens: e.tokens, mix, m: e.metrics }});
    }}
  }}
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><strong>${{r.label}}</strong></td>
      <td>${{r.folios}}</td>
      <td>${{r.tokens.toLocaleString()}}</td>
      <td>${{r.mix}}</td>
      <td>${{r.m.h2_cond.toFixed(2)}}</td>
      <td>${{r.m.h3_cond.toFixed(2)}}</td>
      <td>${{r.m.word_len_skew.toFixed(2)}}</td>
      <td>${{r.m.pos_rigidity.toFixed(2)}}</td>
      <td>${{r.m.line_start_enrichment.toFixed(2)}}×</td>
      <td>${{r.m.line_end_enrichment.toFixed(2)}}×</td>
      <td>${{r.m.excess_page_mi.toFixed(3)}}</td>
      <td>${{r.m.excess_boundary_mi.toFixed(4)}}</td>
    </tr>
  `).join("");
}}

renderTable();
function renderV06Frontier() {{
  const rBody = document.getElementById("residual-body");
  const rKeys = ["voynich_real", "chained_markov_grille", "medieval_latin_cremma", "copiale_plain_de", "morph_shorthand_finnish", "naibbe_cipher_italian", "latin_classical"];
  rBody.innerHTML = rKeys.filter(k => DATA.residuals.systems[k]).map(k => {{
    const s = DATA.residuals.systems[k];
    const r = s.residuals;
    const isRef = k === "voynich_real";
    return `
      <tr class="${{isRef ? 'ref-row' : ''}}">
        <td><strong>${{isRef ? '★ ' : ''}}${{s.label}}</strong></td>
        <td>${{r.char_skip2_MI.mean.toFixed(3)}}</td>
        <td>${{r.intra_word_FL_given_M.mean.toFixed(3)}}</td>
        <td>${{r.ed1_lag5_pct.mean.toFixed(2)}}%</td>
        <td>${{r.top30_gap_CV_burst.mean.toFixed(3)}}</td>
        <td>${{(r.len_AC_lag1.mean >= 0 ? "+" : "") + r.len_AC_lag1.mean.toFixed(4)}}</td>
      </tr>
    `;
  }}).join("");

  const fBody = document.getElementById("frontier-body");
  const vt = DATA.cipher_frontier.voynich_target;
  let rows = `
    <tr class="ref-row">
      <td><strong>★ Voynich MS 408 Target</strong></td>
      <td>—</td>
      <td>${{vt.word_len_mean.toFixed(2)}}</td>
      <td>${{vt.h2_cond.toFixed(3)}}</td>
      <td>${{vt.pos_rigidity.toFixed(2)}}</td>
      <td>${{vt.adj_quasi_rep_pct.toFixed(2)}}%</td>
    </tr>
  `;
  const picks = [
    ["latin", "lossless_2.0x_cv", "Latin 2.0x Rigid CV (Lossless)"],
    ["finnish", "lossless_2.0x_cv", "Finnish 2.0x Rigid CV (Lossless)"],
    ["latin", "lossy_abjad_cv", "Latin Lossy Abjad + CV"],
    ["finnish", "lossy_abjad_cv", "Finnish Lossy Abjad + CV"],
    ["medieval_latin_cremma", "lossless_1.0x_mono", "CREMMA 12–16c Latin (1.0x)"],
    ["medieval_latin_cremma", "lossy_abjad_cv", "CREMMA Abjad + CV"],
  ];
  for (const [lk, pk, lbl] of picks) {{
    const lang = DATA.cipher_frontier.languages[lk];
    if (!lang) continue;
    const pt = lang.points.find(x => x.key === pk);
    if (!pt) continue;
    const amb = pt.lossless_verified ? "0.00 (100%)" : `${{pt.ambiguity_bits_per_word.toFixed(2)}} b/w`;
    rows += `
      <tr>
        <td>${{lbl}}</td>
        <td>${{amb}}</td>
        <td>${{pt.word_len_mean.toFixed(2)}} (${{pt.expansion_ratio.toFixed(1)}}×)</td>
        <td>${{pt.h2_cond.toFixed(3)}}</td>
        <td>${{pt.pos_rigidity.toFixed(2)}}</td>
        <td>${{pt.adj_quasi_rep_pct.toFixed(2)}}%</td>
      </tr>
    `;
  }}
  fBody.innerHTML = rows;
}}

renderHeldout();
function renderV07Natural() {{
  const tbody = document.getElementById("translit-body");
  const trs = DATA.natural_experiments.cross_transliteration_audit.transliterations;
  tbody.innerHTML = Object.entries(trs).map(([k, v]) => `
    <tr class="${{k === 'ZL3b-n' ? 'ref-row' : ''}}">
      <td><strong>${{k}}</strong> — ${{v.label}}</td>
      <td>${{v.tokens.toLocaleString()}}</td>
      <td>${{v.folios}}</td>
      <td>${{v.alphabet_size}}</td>
      <td>${{v.metrics.h2_cond.toFixed(3)}}</td>
      <td>+${{v.heldout.bmi_line_reset_drop.toFixed(3)}}</td>
      <td>+${{v.heldout.word_len_lag1_autocorr.toFixed(4)}}</td>
      <td>${{v.residuals.char_skip2_MI.toFixed(3)}}</td>
      <td>${{v.residuals.intra_word_FL_given_M.toFixed(3)}}</td>
      <td>${{v.residuals.ed1_lag5_pct.toFixed(2)}}%</td>
    </tr>
  `).join("");
}}

renderV06Frontier();
renderV07Natural();
renderNaibbeStress();
renderCalibration();
renderStratification();
</script>
</body>
</html>
"""

out_html = ROOT / "docs" / "index.html"
out_html.write_text(html, encoding="utf-8")
print(f"Wrote interactive leaderboard to {out_html}")
