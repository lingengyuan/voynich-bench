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

voy_entry = bench["results"]["voynich_ZL3b-n"]
ref_m = voy_entry["metrics"]
ev = evo["best_evolved_full"]
ms = evo["multi_seed"]

META = {
    "voynich_ZL3b-n": (
        "Voynich MS (ZL3b-n)",
        "Reference",
        f"Ground-truth Zandbergen-Landini IVTFF EVA transliteration (227 folios, {voy_entry['tokens']:,} tokens after splitting IVTFF drawing gaps).",
    ),
    "evolved_hybrid": (
        "Evolved 5-Mechanism Hybrid",
        "Adversarial",
        f"Evolutionary optimizer combining multi-section switching, rigid slot grammar, self-citation, immediate repeat suppression, and line-end rules ({ms['passed_mean']:.1f}±{ms['passed_std']:.1f}/{ms['total_tests']} across {ms['n_seeds']} seeds). Still fails H2 bounce, Zipf length-frequency correlation, cross-word boundary MI, and line-start gallows enrichment.",
    ),
    "mandarin_pinyin": (
        "Mandarin Pinyin (Syllables)",
        "Natural Language",
        "Dream of the Red Chamber as toneless space-delimited Pinyin syllables. Matches H2, H3, slot rigidity, topicality, and length-frequency correlation, but collapses on Heaps' beta due to the closed ~388-syllable pool.",
    ),
    "mandarin_pinyin_words": (
        "Mandarin Pinyin (Words)",
        "Natural Language",
        "Same Red Chamber text segmented into real Chinese words via jieba. Recovers Zipf, Heaps' beta, exact repeats, and length-frequency correlation, but multi-syllable words break low H2, slot rigidity, and word-length symmetry.",
    ),
    "finnish": (
        "Finnish (Kalevala)",
        "Natural Language",
        "Agglutinative epic poetry with native Finnish diacritics preserved. Matches Heaps' beta, word-length CV, topicality, and length-frequency correlation, but fails H2, H3, slot rigidity, and boundary effects.",
    ),
    "italian": (
        "Italian (Divina Commedia)",
        "Natural Language",
        "14th-century Tuscan Italian contemporaneous with the manuscript. Matches Zipf slope, Heaps' beta, and length-frequency correlation, but fails H2, slot rigidity, word-length symmetry, and boundary effects.",
    ),
    "latin": (
        "Latin (Caesar + Virgil)",
        "Natural Language",
        "Classical Latin prose and verse. Matches Heaps' beta, word-length CV, and length-frequency correlation, but fails H2, H3, slot rigidity, quasi-repeats, and line-boundary asymmetries.",
    ),
    "english_herbal": (
        "English (Culpeper Herbal)",
        "Natural Language",
        "Historical botanical herbal prose (body text, TOC excluded). Matches Zipf slope and length-frequency correlation, failing the remaining 12 constraints.",
    ),
    "naibbe_cipher_italian": (
        "Naibbe Cipher (Italian)",
        "Historical Cipher",
        "Official Greshko (2025/2026) 6-table, 78-card Naibbe cipher on Dante's Italian (~5,700 types). Leads all classical hypotheses with lowest overall z-distance, passing H2, H3, Zipf, LenCV, slot rigidity, length-frequency correlation, and symmetric word-length skew, while collapsing on cross-page topicality and cross-word boundary MI.",
    ),
    "naibbe_cipher_latin": (
        "Naibbe Cipher (Latin)",
        "Historical Cipher",
        "Official Greshko (2025/2026) 6-table, 78-card Naibbe cipher on Latin (~5,920 types). Ties for highest classical score with near-identical profile to Italian Naibbe, hitting word-internal morphology and length symmetry while losing cross-page topicality and cross-word boundary coupling.",
    ),
    "word_nomenclature": (
        "Word-Level Slot Nomenclature",
        "Historical Cipher",
        "Whole-word slot codebook on Latin. Preserves Heaps' beta and word-length CV with low z-distance, but fails H2, H3, cross-word boundary MI, and line-boundary enrichment.",
    ),
    "monoalphabetic_cipher": (
        "Monoalphabetic Cipher",
        "Historical Cipher",
        "Strict 1-to-1 substitution of Latin. Information-theoretically invariant under H2, H3, and boundary MI, matching raw Latin.",
    ),
    "vigenere_cipher": (
        "Vigenère Cipher",
        "Historical Cipher",
        "Polyalphabetic cipher on Latin. Inflates H2 and H3 far above natural language; its running key phase accidentally creates cross-word boundary MI (0.157 bits) while destroying character predictability.",
    ),
    "cardan_grille_single": (
        "Cardan Grille (Single Table)",
        "Hoax Model",
        "Rugg (2004)-style sliding grille over a single syllable table. Matches H2, H3, rigidity, and length skew, but collapses on topicality, Heaps' beta, Zipf length-frequency correlation, and boundary MI.",
    ),
    "cardan_grille_multisection": (
        "Cardan Grille (5-Section)",
        "Hoax Model",
        "Switching 5 distinct grille tables overshoots cross-page MI while failing Heaps' beta, exact repeats, Zipf length-frequency correlation, and line-boundary enrichment.",
    ),
    "self_citation_hoax": (
        "Self-Citation Hoax (Timm)",
        "Hoax Model",
        "Timm & Schinner (2020)-style copy-and-mutate algorithm. Matches word-length CV, topicality, and length-frequency correlation, but fails H2, Zipf slope, length skew, boundary MI, and over-generates quasi-repeats.",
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

classical_rows = [r for r in contender_rows if r["category"] != "Adversarial"]
classical_max = max(r["passed"] for r in classical_rows)
classical_leaders = [r["name"] for r in classical_rows if r["passed"] == classical_max]
classical_sub = " & ".join(classical_leaders) + f" lead {len(classical_rows)} classical systems"

ev_passed = ev["score"]["passed_count"]
ev_total = ev["score"]["total_tests"]
ev_params = ev["params"]

div = strat["currier_divergence"]
svd = div["unsupervised_svd"]
p_page = calib["permutation_tests"]["excess_page_mi"]
p_bound = calib["permutation_tests"]["excess_boundary_mi"]

cat_counts = {
    "All": len(contender_rows),
    "Natural Language": sum(1 for r in contender_rows if r["category"] == "Natural Language"),
    "Historical Cipher": sum(1 for r in contender_rows if r["category"] == "Historical Cipher"),
    "Hoax Model": sum(1 for r in contender_rows if r["category"] == "Hoax Model"),
    "Adversarial": sum(1 for r in contender_rows if r["category"] == "Adversarial"),
}

payload = {
    "reference": ref_row,
    "contenders": contender_rows,
    "ablation": evo["ablation"],
    "best_params": ev_params,
    "best_score": ev["score"],
    "multi_seed": ms,
    "best_sample": ev["sample_text"],
    "stratification": strat,
    "naibbe_stress": naibbe_stress["variants"],
    "calibration": calib,
    "sensitivity": sens,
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
  .subtitle {{ color: var(--muted); font-size: 15.5px; max-width: 920px; margin: 0; }}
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
  .ab-name {{ width: 170px; font-size: 12.5px; font-weight: 600; flex-shrink: 0; }}
  .ab-bar-wrap {{ flex: 1; background: #0b0f14; border-radius: 8px; height: 24px; overflow: hidden; border: 1px solid var(--border); }}
  .ab-bar {{ height: 100%; display: flex; align-items: center; padding-left: 10px; font-size: 11.5px; font-weight: 700; color: #081214; }}
  .ab-note {{ width: 195px; font-size: 11.5px; color: var(--muted); flex-shrink: 0; }}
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
      <span class="badge">{ev_total} v2 Forensic Constraints</span>
      <span class="badge">{len(rows)} Systems Benchmarked</span>
      <a class="badge" href="{REPO_URL}" target="_blank" rel="noopener">GitHub Repository</a>
      <a class="badge" href="{REPO_URL}/blob/main/docs/REFERENCES.md" target="_blank" rel="noopener">References</a>
    </div>
    <h1>The Voynich Manuscript Falsification Benchmark</h1>
    <p class="subtitle">
      Second-generation {ev_total}-constraint benchmark (calibrated via quire jackknife, folio block bootstrap, permutation tests, and EVA single-glyph collapse) testing natural languages, historical ciphers including Greshko's official 6-table Naibbe cipher, mechanical hoaxes, and a multi-seed adversarial evolutionary generator.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-label">Classical Theory Ceiling</div>
      <div class="k-val" style="color: var(--orange);">{classical_max} / {ev_total}</div>
      <div class="k-sub">{classical_sub}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Evolved Hybrid Peak</div>
      <div class="k-val" style="color: var(--accent);">{ev_passed} / {ev_total}</div>
      <div class="k-sub">{ms['passed_mean']:.1f}±{ms['passed_std']:.1f}/{ev_total} across {ms['n_seeds']} seeds (z={ev['score']['z_distance']:.2f})</div>
    </div>
    <div class="kpi">
      <div class="k-label">Cross-Word Boundary MI</div>
      <div class="k-val" style="color: var(--crimson);">{ref_m['excess_boundary_mi']:.4f} bits</div>
      <div class="k-sub">Permutation z={p_bound['z_score']:.1f} (p={p_bound['p_value']:.4f}); Naibbe scores 0.0023</div>
    </div>
    <div class="kpi">
      <div class="k-label">Currier A/B &amp; EVA Stability</div>
      <div class="k-val" style="color: var(--blue);">{svd['accuracy'] * 100:.1f}% SVD</div>
      <div class="k-sub">Single-glyph H2 {sens['voynich_single_glyph']['h2_cond']:.2f} vs. EVA {sens['voynich_eva']['h2_cond']:.2f} ({sens['delta_h2_bits']:+.2f})</div>
    </div>
  </div>

  <div class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
      <h2 style="margin:0;">v2 Forensic Survival Leaderboard ({ev_total} Constraints)</h2>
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
      <h2>Empirical Calibration &amp; EVA Sensitivity</h2>
      <div class="stat-row">
        <span class="stat-pill">PageMI Perm: <strong>z={p_page['z_score']:.1f}, p={p_page['p_value']:.4f}</strong></span>
        <span class="stat-pill">BoundaryMI Perm: <strong>z={p_bound['z_score']:.1f}, p={p_bound['p_value']:.4f}</strong></span>
        <span class="stat-pill">Quire Jackknife: <strong>{calib['config']['n_quires']} quires</strong></span>
        <span class="stat-pill">EVA→Single-Glyph H2: <strong>{sens['voynich_eva']['h2_cond']:.2f} → {sens['voynich_single_glyph']['h2_cond']:.2f}</strong></span>
      </div>
      <table class="compact">
        <thead>
          <tr>
            <th>Metric</th>
            <th>Voynich</th>
            <th>Rule</th>
            <th>Quire SE</th>
            <th>Boot SD</th>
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

  <div class="two-col">
    <div class="panel">
      <h2>v2 Ablation Study (5 Mechanisms)</h2>
      <p style="color:var(--muted); font-size:13px; margin-top:0;">
        Starting from the {ev_passed}/{ev_total} Evolved Hybrid (<code>n_sections={ev_params['n_sections']}</code>, <code>slot_rigidity={ev_params['slot_rigidity_p']:.2f}</code>, <code>copy={ev_params['copy_prob']:.2f}</code>, <code>suppress={ev_params['repeat_suppression_p']:.2f}</code>, <code>line_end_m={ev_params['line_end_m_prob']:.2f}</code>):
      </p>
      <div id="ablation-bars"></div>
    </div>

    <div class="panel">
      <h2>Adversarial Evolved Sample vs. Real Voynich</h2>
      <p style="color:var(--muted); font-size:13px; margin-top:0;">
        Suppressing immediate exact repeats lowers <code>ExRep</code> to {ev['metrics']['adj_exact_rep_pct']:.2f}% and cuts z-distance to {ev['score']['z_distance']:.2f}, but exposes a deeper H2 rebound ({ev['metrics']['h2_cond']:.2f} bits) plus failures on Zipf length-frequency correlation, cross-word boundary MI, and line-start gallows enrichment.
      </p>
      <div style="margin-bottom:14px;">
        <div style="font-size:12px; color:var(--accent); font-weight:700; margin-bottom:4px;">EVOLVED {ev_passed}/{ev_total} HYBRID SAMPLE</div>
        <div style="background:#0b0f14; border:1px solid var(--border); border-radius:8px; padding:12px; font-family:monospace; font-size:12.5px; color:#cbd5e1;" id="evo-sample"></div>
      </div>
      <div>
        <div style="font-size:12px; color:var(--crimson); font-weight:700; margin-bottom:4px;">REAL VOYNICH MANUSCRIPT (FOLIO f1r)</div>
        <div style="background:#0b0f14; border:1px solid var(--border); border-radius:8px; padding:12px; font-family:monospace; font-size:12.5px; color:#cbd5e1;">
          fachys ykal ar ataiin shol shory cthres y kor sholdy sory ckhar or y kair chtaiin shar ase cthar cthar
        </div>
      </div>
    </div>
  </div>

  <div class="panel">
    <h2>Master Summary Figure</h2>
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
      `<td><span class="pill ${{c.passed >= 9 ? 'pass' : 'fail'}}">${{c.passed}}/${{c.total}}</span></td>` +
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

function renderNaibbeStress() {{
  const tbody = document.getElementById("naibbe-body");
  tbody.innerHTML = Object.values(DATA.naibbe_stress).map(v => `
    <tr>
      <td><strong>${{v.label}}</strong></td>
      <td>${{v.types.toLocaleString()}}</td>
      <td>${{v.v1_score.passed_count}}/10</td>
      <td><span class="pill ${{v.v2_score.passed_count >= 7 ? 'pass' : 'fail'}}">${{v.v2_score.passed_count}}/14</span></td>
      <td>${{v.v2_score.z_distance.toFixed(2)}}</td>
      <td>${{v.metrics.excess_page_mi.toFixed(3)}}</td>
      <td>${{v.metrics.excess_boundary_mi.toFixed(4)}}</td>
      <td>${{v.metrics.line_end_enrichment.toFixed(2)}}×</td>
    </tr>
  `).join("");
}}

function renderCalibration() {{
  const tbody = document.getElementById("calib-body");
  const audit = DATA.calibration.tolerance_audit;
  const focus = ["h2_cond","h3_cond","zipf_alpha","heaps_beta","pos_rigidity","word_len_skew","excess_page_mi","excess_boundary_mi","line_start_enrichment","line_end_enrichment"];
  tbody.innerHTML = focus.map(k => {{
    const a = audit[k];
    const bsd = a.bootstrap_std !== null ? a.bootstrap_std.toFixed(4) : "N/A";
    const ratio = a.tol_over_jack_se !== undefined ? a.tol_over_jack_se.toFixed(2) + "×" : "1-sided";
    return `
      <tr>
        <td><code>${{k}}</code></td>
        <td>${{fmtCell(a.voynich_value, k)}}</td>
        <td>${{a.rule}}</td>
        <td>${{a.jackknife_se.toFixed(4)}}</td>
        <td>${{bsd}}</td>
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

function renderAblation() {{
  const ab = DATA.ablation;
  const total = DATA.best_score.total_tests;
  const items = [
    ["Full Evolved Hybrid", DATA.best_score.passed_count, "#2dd4bf", `z=${{DATA.best_score.z_distance.toFixed(2)}} (${{DATA.multi_seed.passed_mean.toFixed(1)}}±${{DATA.multi_seed.passed_std.toFixed(1)}} / ${{DATA.multi_seed.n_seeds}} seeds)`],
    ["− Repeat Suppression", ab.no_repeat_suppression.score.passed_count, "#60a5fa", `z→${{ab.no_repeat_suppression.z_distance.toFixed(2)}}, ExRep fails`],
    ["− Line-End Rule", ab.no_line_end_rule.score.passed_count, "#38bdf8", "Loses LnEnd"],
    ["− Self-Citation", ab.no_self_citation.score.passed_count, "#facc15", "Loses QRep & PgMI"],
    ["− Section Switching", ab.no_multisection.score.passed_count, "#fb923c", "Loses H3, LenCV, PgMI"],
    ["− Slot Rigidity", ab.no_slot_rigidity.score.passed_count, "#f87171", `Collapse (${{ab.no_slot_rigidity.failed_tests.length}}/${{total}} fail)`],
  ];
  const el = document.getElementById("ablation-bars");
  el.innerHTML = items.map(([name, sc, col, note]) => `
    <div class="ab-row">
      <div class="ab-name">${{name}}</div>
      <div class="ab-bar-wrap">
        <div class="ab-bar" style="width:${{Math.round(sc / total * 100)}}%; background:${{col}};">${{sc}}/${{total}}</div>
      </div>
      <div class="ab-note">${{note}}</div>
    </div>
  `).join("");
  document.getElementById("evo-sample").textContent = DATA.best_sample;
}}

renderTable();
renderNaibbeStress();
renderCalibration();
renderStratification();
renderAblation();
</script>
</body>
</html>
"""

out_html = ROOT / "docs" / "index.html"
out_html.write_text(html, encoding="utf-8")
print(f"Wrote interactive leaderboard to {out_html}")
