"""Build a standalone, zero-dependency interactive GitHub Pages leaderboard (docs/index.html)."""
import json
from pathlib import Path

from voynich_bench import __version__

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/lingengyuan/voynich-bench"
bench = json.loads((ROOT / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
evo = json.loads((ROOT / "results" / "adversarial_evolution.json").read_text(encoding="utf-8"))
strat = json.loads((ROOT / "results" / "stratification_results.json").read_text(encoding="utf-8"))

voy_entry = bench["results"]["voynich_ZL3b-n"]
ref_m = voy_entry["metrics"]
ev = evo["best_evolved_full"]

META = {
    "voynich_ZL3b-n": (
        "Voynich MS (ZL3b-n)",
        "Reference",
        f"Ground-truth Zandbergen-Landini IVTFF EVA transliteration (227 folios, {voy_entry['tokens']:,} tokens after splitting IVTFF drawing gaps).",
    ),
    "evolved_hybrid": (
        "Evolved 4-Mechanism Hybrid",
        "Adversarial",
        "Evolutionary optimizer combining multi-section switching, rigid slot grammar, Timm-style self-citation, and an explicit line-end glyph rule.",
    ),
    "mandarin_pinyin": (
        "Mandarin Pinyin (Syllables)",
        "Natural Language",
        "Dream of the Red Chamber as toneless space-delimited Pinyin syllables. Matches H2, H3, slot rigidity, and topicality, but collapses on Heaps' beta (0.11) due to the closed ~388-syllable pool.",
    ),
    "mandarin_pinyin_words": (
        "Mandarin Pinyin (Words)",
        "Natural Language",
        "Same Red Chamber text segmented into real Chinese words via jieba. Recovers Zipf (-1.01), Heaps' beta (0.70), and ExRep (0.34%) with the lowest natural-language z-distance (1.49), but multi-syllable words break low H2 (2.75) and slot rigidity (0.40).",
    ),
    "finnish": (
        "Finnish (Kalevala)",
        "Natural Language",
        "Agglutinative epic poetry with native Finnish diacritics (ä/ö) preserved. Matches Heaps' beta, word-length CV, and high cross-page MI, but fails H2, H3, and slot rigidity.",
    ),
    "italian": (
        "Italian (Divina Commedia)",
        "Natural Language",
        "14th-century Tuscan Italian contemporaneous with the manuscript. Matches Zipf slope and Heaps' beta, but fails H2, slot rigidity, and line-end asymmetry.",
    ),
    "latin": (
        "Latin (Caesar + Virgil)",
        "Natural Language",
        "Classical Latin prose and verse. Fails H2, H3, slot rigidity, quasi-repeats, and line-end asymmetry.",
    ),
    "english_herbal": (
        "English (Culpeper Herbal)",
        "Natural Language",
        "Historical botanical herbal prose (body text, TOC excluded). Matches Zipf slope, but fails the remaining 9 structural constraints.",
    ),
    "naibbe_cipher_italian": (
        "Naibbe Cipher (Italian)",
        "Historical Cipher",
        "Official Greshko (2025/2026) 6-table, 78-card Naibbe cipher encrypting Dante's Italian (~5,700 unique types). Breaks the 4/10 ceiling with 5/10 passes and lowest overall z-distance (1.37), hitting H2, H3, Zipf, LenCV, and exact slot rigidity (0.58), yet cross-page topicality collapses to 0.005 bits.",
    ),
    "naibbe_cipher_latin": (
        "Naibbe Cipher (Latin)",
        "Historical Cipher",
        "Official Greshko (2025/2026) 6-table, 78-card Naibbe cipher encrypting Latin (~5,920 unique types). Ties for highest classical score (5/10, z=1.38), matching H2, H3, Zipf, LenCV, and slot rigidity (0.58), while cross-page topicality drops to -0.001 bits.",
    ),
    "word_nomenclature": (
        "Word-Level Slot Nomenclature",
        "Historical Cipher",
        "Whole-word slot codebook on Latin. Preserves Heaps' beta and achieves low z-distance (1.41), but fails H2, H3, and line-end enrichment.",
    ),
    "monoalphabetic_cipher": (
        "Monoalphabetic Cipher",
        "Historical Cipher",
        "Strict 1-to-1 substitution of Latin. Information-theoretically invariant under H2 and H3, matching raw Latin and failing immediately.",
    ),
    "vigenere_cipher": (
        "Vigenère Cipher",
        "Historical Cipher",
        "Polyalphabetic cipher on Latin. Inflates H2 and H3 far above natural language, moving opposite to Voynichese.",
    ),
    "cardan_grille_single": (
        "Cardan Grille (Single Table)",
        "Hoax Model",
        "Rugg (2004)-style sliding grille over a single syllable table. Matches H2, H3, and slot rigidity, but collapses on cross-page topicality and Heaps' beta.",
    ),
    "cardan_grille_multisection": (
        "Cardan Grille (5-Section)",
        "Hoax Model",
        "Switching 5 distinct grille tables across sections overshoots cross-page MI while failing Heaps' beta, exact repeats, and line-end enrichment.",
    ),
    "self_citation_hoax": (
        "Self-Citation Hoax (Timm)",
        "Hoax Model",
        "Timm & Schinner (2020)-style copy-and-mutate algorithm. Matches word-length CV and cross-page MI, but fails H2, Zipf slope, and over-generates quasi-repeats.",
    ),
}

rows = []


def pack(cid, m, score_obj):
    name, cat, autopsy = META.get(cid, (cid, "Other", ""))
    return {
        "id": cid,
        "name": name,
        "category": cat,
        "autopsy": autopsy,
        "metrics": m,
        "passed": score_obj["passed_count"] if score_obj else 10,
        "total": score_obj["total_tests"] if score_obj else 10,
        "survival": score_obj["survival_score"] if score_obj else 100.0,
        "z_dist": score_obj["z_distance"] if score_obj else 0.0,
        "tests": score_obj["tests"] if score_obj else {},
    }


rows.append(pack("voynich_ZL3b-n", ref_m, None))
rows.append(pack("evolved_hybrid", ev["metrics"], ev["score"]))
for cid, entry in bench["results"].items():
    if cid == "voynich_ZL3b-n":
        continue
    rows.append(pack(cid, entry["metrics"], entry["score"]))

ref_row = rows[0]
contender_rows = sorted(rows[1:], key=lambda x: (-x["passed"], x["z_dist"]))

classical_rows = [r for r in contender_rows if r["category"] != "Adversarial"]
classical_max = max(r["passed"] for r in classical_rows)
classical_leaders = [r["name"] for r in classical_rows if r["passed"] == classical_max]
classical_sub = " & ".join(classical_leaders) + f" lead {len(classical_rows)} classical systems"

ev_passed = ev["score"]["passed_count"]
ev_total = ev["score"]["total_tests"]
ev_failed = [k for k, v in ev["score"]["tests"].items() if not v["passed"]]
ev_params = ev["params"]

latin_h2 = bench["results"]["latin"]["metrics"]["h2_cond"]
italian_h2 = bench["results"]["italian"]["metrics"]["h2_cond"]
english_h2 = bench["results"]["english_herbal"]["metrics"]["h2_cond"]

div = strat["currier_divergence"]
svd = div["unsupervised_svd"]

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
    "best_sample": ev["sample_text"],
    "trajectory": evo["trajectory"],
    "stratification": strat,
}

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>voynich-bench: The Voynich Manuscript Falsification Benchmark</title>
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
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ border-bottom: 1px solid var(--border); padding-bottom: 22px; margin-bottom: 26px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
  .badge {{
    font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
    background: var(--card2); border: 1px solid var(--border); color: var(--accent);
  }}
  h1 {{ margin: 0 0 8px; font-size: 30px; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 15.5px; max-width: 880px; margin: 0; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 26px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  }}
  .kpi .k-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .k-val {{ font-size: 26px; font-weight: 700; margin: 4px 0 2px; }}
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
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; min-width: 920px; }}
  table.compact {{ min-width: 680px; }}
  th, td {{ padding: 10px 8px; text-align: center; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; }}
  td:first-child, th:first-child {{ text-align: left; padding-left: 10px; }}
  tr.clickable {{ cursor: pointer; transition: background 0.12s; }}
  tr.clickable:hover {{ background: var(--card2); }}
  tr.selected {{ background: rgba(45,212,191,0.10); }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 11.5px;
  }}
  .pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
  .fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
  .ref-row {{ background: rgba(239,68,68,0.08); font-weight: 600; }}
  .cat-tag {{
    font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 600;
    border: 1px solid var(--border); margin-left: 6px; vertical-align: middle;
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
  .metric-chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .m-chip {{
    font-size: 12px; padding: 4px 10px; border-radius: 8px; border: 1px solid var(--border);
  }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 20px; }}
  .ab-row {{ display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }}
  .ab-name {{ width: 165px; font-size: 13px; font-weight: 600; flex-shrink: 0; }}
  .ab-bar-wrap {{ flex: 1; background: #0b0f14; border-radius: 8px; height: 26px; overflow: hidden; border: 1px solid var(--border); }}
  .ab-bar {{ height: 100%; display: flex; align-items: center; padding-left: 10px; font-size: 12px; font-weight: 700; color: #081214; }}
  .ab-note {{ width: 205px; font-size: 12px; color: var(--muted); flex-shrink: 0; }}
  .stat-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }}
  .stat-pill {{
    background: var(--card2); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 12px; font-size: 12.5px; color: var(--text);
  }}
  .stat-pill strong {{ color: var(--accent); }}
  .fig-img {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); display: block; }}
  code {{
    background: #0b0f14; padding: 2px 6px; border-radius: 5px; font-size: 12.5px; color: var(--accent);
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
      <span class="badge">{ev_total} Core Forensic Constraints</span>
      <span class="badge">{len(rows)} Systems Benchmarked</span>
      <a class="badge" href="{REPO_URL}" target="_blank" rel="noopener">GitHub Repository</a>
      <a class="badge" href="{REPO_URL}/blob/main/docs/REFERENCES.md" target="_blank" rel="noopener">References</a>
    </div>
    <h1>The Voynich Manuscript Falsification Benchmark</h1>
    <p class="subtitle">
      Natural languages, historical ciphers (including the official 6-table Naibbe cipher on Latin and Italian), mechanical hoaxes, and an adversarial evolutionary generator scored against the exact same {ev_total} statistical constraints. Click any row to inspect its forensic breakdown.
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
      <div class="k-sub">Requires 4 mechanisms; z-distance {ev['score']['z_distance']:.2f} (fails {', '.join(ev_failed) if ev_failed else 'none'})</div>
    </div>
    <div class="kpi">
      <div class="k-label">Voynich Signature H2</div>
      <div class="k-val" style="color: var(--crimson);">{ref_m['h2_cond']:.2f} bits</div>
      <div class="k-sub">vs. Latin {latin_h2:.2f} / Italian {italian_h2:.2f} / English {english_h2:.2f}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Currier A/B Separation</div>
      <div class="k-val" style="color: var(--blue);">{svd['accuracy'] * 100:.1f}%</div>
      <div class="k-sub">Unsupervised SVD ({svd['correct']}/{svd['n_folios']} folios) · JSD {div['jensen_shannon_bits']:.3f} bits</div>
    </div>
  </div>

  <div class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
      <h2 style="margin:0;">Forensic Survival Leaderboard</h2>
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
          <th>Pass</th>
          <th>Z-Dist</th>
          <th>H2</th>
          <th>H3</th>
          <th>Zipf</th>
          <th>Heaps β</th>
          <th>Len CV</th>
          <th>Rigid</th>
          <th>ExRep%</th>
          <th>QRep%</th>
          <th>LineM</th>
          <th>PageMI</th>
        </tr>
      </thead>
      <tbody id="lb-body"></tbody>
    </table>

    <div class="autopsy-box" id="autopsy"></div>
  </div>

  <div class="panel">
    <h2>Manuscript Stratification: Currier A/B and Davis (2020) Scribes 1–5</h2>
    <div class="stat-row">
      <span class="stat-pill">Currier A/B JSD: <strong>{div['jensen_shannon_bits']:.3f} bits</strong></span>
      <span class="stat-pill">Vocabulary Jaccard: <strong>{div['vocab_jaccard'] * 100:.1f}%</strong> ({div['shared_types']:,} shared types)</span>
      <span class="stat-pill">Unsupervised SVD PC1: <strong>{svd['correct']}/{svd['n_folios']} ({svd['accuracy'] * 100:.1f}%)</strong></span>
      <span class="stat-pill">Line-End Peak: <strong>EVA 'g' {ref_m['line_end_enrichment']:.2f}×</strong> ('m' 14.27×)</span>
    </div>
    <table class="compact">
      <thead>
        <tr>
          <th>Stratum</th>
          <th>Folios</th>
          <th>Tokens</th>
          <th>Types</th>
          <th>Currier Mix</th>
          <th>H2</th>
          <th>H3</th>
          <th>Zipf</th>
          <th>Rigid</th>
          <th>ExRep%</th>
          <th>LineEnr</th>
          <th>PageMI</th>
        </tr>
      </thead>
      <tbody id="strat-body"></tbody>
    </table>
  </div>

  <div class="two-col">
    <div class="panel">
      <h2>Ablation Study: Minimum Necessary Complexity</h2>
      <p style="color:var(--muted); font-size:13.5px; margin-top:0;">
        Starting from the {ev_passed}/{ev_total} Evolved Hybrid (<code>n_sections={ev_params['n_sections']}</code>, <code>slot_rigidity={ev_params['slot_rigidity_p']:.2f}</code>, <code>copy_prob={ev_params['copy_prob']:.2f}</code>, <code>line_end_m={ev_params['line_end_m_prob']:.2f}</code>), turning off any single mechanism drops survival:
      </p>
      <div id="ablation-bars"></div>
    </div>

    <div class="panel">
      <h2>Adversarial Evolved Sample vs. Real Voynich</h2>
      <p style="color:var(--muted); font-size:13.5px; margin-top:0;">
        The evolutionary search rediscovered <code>n_sections = {ev_params['n_sections']}</code> (mirroring Currier A/B), rigid EVA slot grammar, local copy-mutate self-citation, and a line-end rule, but still failed immediate exact repetition ({ev['metrics']['adj_exact_rep_pct']:.2f}% vs. {ref_m['adj_exact_rep_pct']:.2f}%).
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
const KEYS = ["h2_cond","h3_cond","zipf_alpha","heaps_beta","word_len_cv","pos_rigidity","adj_exact_rep_pct","adj_quasi_rep_pct","line_end_enrichment","excess_page_mi"];
const SHORT = {{h2_cond:"H2",h3_cond:"H3",zipf_alpha:"Zipf",heaps_beta:"Heaps β",word_len_cv:"LenCV",pos_rigidity:"Rigid",adj_exact_rep_pct:"ExRep%",adj_quasi_rep_pct:"QRep%",line_end_enrichment:"LineM",excess_page_mi:"PageMI"}};
let currentFilter = "All";
let selectedId = DATA.contenders[0].id;

function catClass(cat) {{
  return "cat-" + cat.split(" ")[0];
}}

function fmtCell(val, k) {{
  if (k === "line_end_enrichment") return val.toFixed(2) + "×";
  if (k === "excess_page_mi") return val.toFixed(3);
  return val.toFixed(2);
}}

function formatFailedNote(failedKeys) {{
  if (!failedKeys || failedKeys.length === 0) return "All tests pass";
  if (failedKeys.length === 1) return "Only " + (SHORT[failedKeys[0]] || failedKeys[0]) + " fails";
  if (failedKeys.length <= 4) return "Fails " + failedKeys.map(k => SHORT[k] || k).join(", ");
  return "Collapse (" + failedKeys.length + "/10 fail)";
}}

function renderTable() {{
  const tbody = document.getElementById("lb-body");
  tbody.innerHTML = "";

  const ref = DATA.reference;
  const rTr = document.createElement("tr");
  rTr.className = "ref-row";
  rTr.innerHTML = `<td>★ ${{ref.name}} <span class="cat-tag cat-Reference">TARGET</span></td>` +
    `<td>REF</td><td>0.00</td>` +
    KEYS.map(k => `<td>${{fmtCell(ref.metrics[k], k)}}</td>`).join("");
  tbody.appendChild(rTr);

  const list = DATA.contenders.filter(c => currentFilter === "All" || c.category === currentFilter);
  const sel = list.find(c => c.id === selectedId) || list[0] || null;
  selectedId = sel ? sel.id : null;

  list.forEach(c => {{
    const tr = document.createElement("tr");
    tr.className = "clickable" + (c.id === selectedId ? " selected" : "");
    tr.onclick = () => {{ selectedId = c.id; renderTable(); }};
    tr.innerHTML = `<td>${{c.name}} <span class="cat-tag ${{catClass(c.category)}}">${{c.category}}</span></td>` +
      `<td><span class="pill ${{c.passed >= 7 ? 'pass' : 'fail'}}">${{c.passed}}/${{c.total}}</span></td>` +
      `<td>${{c.z_dist.toFixed(2)}}</td>` +
      KEYS.map(k => {{
        const ok = c.tests[k] && c.tests[k].passed;
        return `<td><span class="pill ${{ok ? 'pass' : 'fail'}}">${{fmtCell(c.metrics[k], k)}}</span></td>`;
      }}).join("");
    tbody.appendChild(tr);
  }});

  if (sel) renderAutopsy(sel);
}}

function renderAutopsy(c) {{
  const box = document.getElementById("autopsy");
  const chips = KEYS.map(k => {{
    const t = c.tests[k];
    const ok = t && t.passed;
    const rule = t ? t.rule : "";
    return `<span class="m-chip ${{ok ? 'pass' : 'fail'}}">${{SHORT[k]}}: ${{fmtCell(c.metrics[k], k)}} (${{rule}}, ${{ok ? 'PASS' : 'FAIL'}})</span>`;
  }}).join("");
  box.innerHTML = `
    <div class="autopsy-title">Forensic Breakdown: ${{c.name}} (${{c.passed}}/${{c.total}} Passed, z-distance ${{c.z_dist.toFixed(2)}})</div>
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

function renderStratification() {{
  const tbody = document.getElementById("strat-body");
  const s = DATA.stratification;
  const rows = [];
  for (const d of ["A", "B"]) {{
    if (s.currier_dialects[d]) {{
      const e = s.currier_dialects[d];
      rows.push({{ label: `Currier ${{d}}`, folios: e.folio_count, tokens: e.tokens, types: e.types, mix: `100% ${{d}}`, m: e.metrics }});
    }}
  }}
  for (const i of ["1", "2", "3", "4", "5"]) {{
    const key = "scribe_" + i;
    if (s.scribes[key]) {{
      const e = s.scribes[key];
      const mix = Object.entries(e.currier_folios).map(([k, v]) => `${{k}}:${{v}}`).join(", ");
      rows.push({{ label: `Scribe ${{i}} (Davis 2020)`, folios: e.folio_count, tokens: e.tokens, types: e.types, mix, m: e.metrics }});
    }}
  }}
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><strong>${{r.label}}</strong></td>
      <td>${{r.folios}}</td>
      <td>${{r.tokens.toLocaleString()}}</td>
      <td>${{r.types.toLocaleString()}}</td>
      <td>${{r.mix}}</td>
      <td>${{r.m.h2_cond.toFixed(2)}}</td>
      <td>${{r.m.h3_cond.toFixed(2)}}</td>
      <td>${{r.m.zipf_alpha.toFixed(2)}}</td>
      <td>${{r.m.pos_rigidity.toFixed(2)}}</td>
      <td>${{r.m.adj_exact_rep_pct.toFixed(2)}}</td>
      <td>${{r.m.line_end_enrichment.toFixed(2)}}×</td>
      <td>${{r.m.excess_page_mi.toFixed(3)}}</td>
    </tr>
  `).join("");
}}

function renderAblation() {{
  const ab = DATA.ablation;
  const evFailed = KEYS.filter(k => !(DATA.best_score.tests[k] && DATA.best_score.tests[k].passed));
  const items = [
    ["Full Evolved Hybrid", DATA.best_score.passed_count, "#2dd4bf", formatFailedNote(evFailed)],
    ["− Line-End Rule", ab.no_line_end_rule.score.passed_count, "#38bdf8", formatFailedNote(ab.no_line_end_rule.failed_tests)],
    ["− Self-Citation", ab.no_self_citation.score.passed_count, "#facc15", formatFailedNote(ab.no_self_citation.failed_tests)],
    ["− Section Switching", ab.no_multisection.score.passed_count, "#fb923c", formatFailedNote(ab.no_multisection.failed_tests)],
    ["− Slot Rigidity", ab.no_slot_rigidity.score.passed_count, "#f87171", formatFailedNote(ab.no_slot_rigidity.failed_tests)],
  ];
  const el = document.getElementById("ablation-bars");
  el.innerHTML = items.map(([name, sc, col, note]) => `
    <div class="ab-row">
      <div class="ab-name">${{name}}</div>
      <div class="ab-bar-wrap">
        <div class="ab-bar" style="width:${{sc*10}}%; background:${{col}};">${{sc}}/10</div>
      </div>
      <div class="ab-note">${{note}}</div>
    </div>
  `).join("");
  document.getElementById("evo-sample").textContent = DATA.best_sample;
}}

renderTable();
renderStratification();
renderAblation();
</script>
</body>
</html>
"""

out_html = ROOT / "docs" / "index.html"
out_html.write_text(html, encoding="utf-8")
print(f"Wrote interactive leaderboard to {out_html}")
