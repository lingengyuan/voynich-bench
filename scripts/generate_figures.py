"""Generate publication-grade forensic figures for voynich-bench v0.7."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCH_JSON = ROOT / "results" / "benchmark_results.json"
EVO_JSON = ROOT / "results" / "adversarial_evolution.json"
HELDOUT_JSON = ROOT / "results" / "heldout_audit.json"
OUT_DIR = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
evo = json.loads(EVO_JSON.read_text(encoding="utf-8"))
heldout = json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))

DISPLAY = {
    "voynich_ZL3b-n": ("Voynich MS (Real)", "ref"),
    "chained_markov_grille": ("Chained Markov Grille", "hoax"),
    "evolved_hybrid": ("Evolved Hybrid (Adversarial)", "evolved"),
    "morph_shorthand_finnish": ("Morph Shorthand (Finnish)", "cipher"),
    "morph_shorthand_latin": ("Morph Shorthand (Latin)", "cipher"),
    "naibbe_cipher_italian": ("Naibbe Cipher (Italian)", "cipher"),
    "naibbe_cipher_latin": ("Naibbe Cipher (Latin)", "cipher"),
    "mandarin_pinyin": ("Mandarin Pinyin (Syllables)", "natural"),
    "mandarin_pinyin_words": ("Mandarin Pinyin (Words)", "natural"),
    "finnish": ("Finnish (Kalevala)", "natural"),
    "italian": ("Italian (Dante)", "natural"),
    "latin": ("Latin (Caesar+Virgil)", "natural"),
    "english_herbal": ("English (Herbal)", "natural"),
    "word_nomenclature": ("Word Nomenclature", "cipher"),
    "monoalphabetic_cipher": ("Monoalphabetic Cipher", "cipher"),
    "vigenere_cipher": ("Vigenère Cipher", "cipher"),
    "cardan_grille_single": ("Cardan Grille (Single)", "hoax"),
    "cardan_grille_multisection": ("Cardan Grille (5-Section)", "hoax"),
    "self_citation_hoax": ("Self-Citation Hoax", "hoax"),
}

CAT_COLOR = {
    "ref": "#C0392B",
    "evolved": "#16A085",
    "natural": "#2471A3",
    "cipher": "#D35400",
    "hoax": "#8E44AD",
}

CAT_MARKER = {
    "ref": "*",
    "evolved": "P",
    "natural": "o",
    "cipher": "^",
    "hoax": "D",
}

ev_full = evo["best_evolved_full"]
total_tests = ev_full["score"]["total_tests"]
ref_m = bench["results"]["voynich_ZL3b-n"]["metrics"]

records = [{
    "id": "voynich_ZL3b-n",
    "label": DISPLAY["voynich_ZL3b-n"][0],
    "cat": "ref",
    "metrics": ref_m,
    "passed": total_tests,
    "survival": 100.0,
    "z_dist": 0.0,
    "tests": {k: {"passed": True} for k in ev_full["score"]["tests"]},
}, {
    "id": "evolved_hybrid",
    "label": DISPLAY["evolved_hybrid"][0],
    "cat": "evolved",
    "metrics": ev_full["metrics"],
    "passed": ev_full["score"]["passed_count"],
    "survival": ev_full["score"]["survival_score"],
    "z_dist": ev_full["score"]["z_distance"],
    "tests": ev_full["score"]["tests"],
}]

for cid, entry in bench["results"].items():
    if cid == "voynich_ZL3b-n":
        continue
    lbl, cat = DISPLAY.get(cid, (cid, "hoax"))
    records.append({
        "id": cid,
        "label": lbl,
        "cat": cat,
        "metrics": entry["metrics"],
        "passed": entry["score"]["passed_count"],
        "survival": entry["score"]["survival_score"],
        "z_dist": entry["score"]["z_distance"],
        "tests": entry["score"]["tests"],
    })

contenders = [r for r in records if r["cat"] != "ref"]
contenders.sort(key=lambda r: (-r["passed"], r["z_dist"]))

plt.rcParams["font.family"] = ["DejaVu Sans"]
fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.2), dpi=180)
fig.patch.set_facecolor("#FAF8F5")
for ax in axes.flat:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")

ch_ms = heldout["chained_grille_multiseed"]
cipher_max = max(r["passed"] for r in contenders if r["cat"] == "cipher")

fig.suptitle(
    f"voynich-bench v0.7: The Voynich Manuscript Falsification Benchmark ({len(records)} Systems x {total_tests} Forensic Tests)",
    fontsize=15.5, fontweight="bold", color="#1C1C1C", y=0.975,
)
fig.text(
    0.5, 0.946,
    f"15th-century Chained Markov Grille hits 14/14 ({ch_ms['passed_mean']:.2f}±{ch_ms['passed_std']:.2f} across {ch_ms['n_seeds']:,} seeds); syntactic cipher reaches {cipher_max}/14 — yet blind held-out tests still unmask both",
    ha="center", fontsize=10.3, color="#555555",
)

ax = axes[0, 0]
h2_ref = ref_m["h2_cond"]
mi_ref = ref_m["excess_page_mi"]
ax.axvspan(h2_ref - 0.25, h2_ref + 0.25, color="#FDEDEC", alpha=0.50, zorder=0)
ax.axhspan(mi_ref - 0.12, mi_ref + 0.12, color="#EBF5FB", alpha=0.45, zorder=0)
ax.text(
    h2_ref, 0.67,
    f"Low-H2 Zone\n({h2_ref - 0.25:.2f}–{h2_ref + 0.25:.2f} bits)",
    ha="center", va="top", fontsize=8.1, color="#922B21",
)

label_offsets = {
    "voynich_ZL3b-n": (-0.02, 0.048, "center"),
    "chained_markov_grille": (0.05, 0.042, "left"),
    "evolved_hybrid": (0.06, 0.020, "left"),
    "morph_shorthand_finnish": (0.06, -0.022, "left"),
    "morph_shorthand_latin": (0.04, 0.022, "left"),
    "mandarin_pinyin": (-0.02, 0.042, "center"),
    "mandarin_pinyin_words": (0.06, 0.015, "left"),
    "naibbe_cipher_italian": (-0.02, -0.055, "left"),
    "cardan_grille_single": (0.05, -0.018, "left"),
    "cardan_grille_multisection": (0.08, -0.008, "left"),
    "word_nomenclature": (-0.04, 0.032, "right"),
    "finnish": (-0.06, 0.025, "right"),
    "english_herbal": (-0.06, 0.025, "right"),
    "latin": (0.06, -0.015, "left"),
    "italian": (0.055, -0.025, "left"),
    "self_citation_hoax": (0.06, 0.015, "left"),
    "vigenere_cipher": (-0.06, 0.02, "right"),
}

for r in records:
    cid = r["id"]
    if cid in ("monoalphabetic_cipher", "naibbe_cipher_latin"):
        ax.scatter(r["metrics"]["h2_cond"], r["metrics"]["excess_page_mi"],
                   c=CAT_COLOR[r["cat"]], marker=CAT_MARKER[r["cat"]], s=80, edgecolors="white", lw=0.7, zorder=4)
        continue
    sz = 270 if cid == "voynich_ZL3b-n" else (165 if cid in ("chained_markov_grille", "evolved_hybrid") else 90)
    ax.scatter(r["metrics"]["h2_cond"], r["metrics"]["excess_page_mi"],
               c=CAT_COLOR[r["cat"]], marker=CAT_MARKER[r["cat"]], s=sz, edgecolors="white", lw=0.8,
               zorder=6 if cid in ("voynich_ZL3b-n", "chained_markov_grille") else 4)
    dx, dy, ha = label_offsets.get(cid, (0.05, 0.01, "left"))
    short_lbl = r["label"].split(" (")[0]
    custom_labels = {
        "voynich_ZL3b-n": "Voynich MS (Real)",
        "chained_markov_grille": "Chained Grille (14/14)",
        "morph_shorthand_finnish": "Morph Cipher (Fin)",
        "morph_shorthand_latin": "Morph Cipher (Lat)",
        "cardan_grille_multisection": "Cardan Grille (5-Sec)",
        "cardan_grille_single": "Cardan Grille (1-Sec)",
        "latin": "Latin / Monoalphabetic",
        "naibbe_cipher_italian": "Naibbe (Lat & Ita)",
        "mandarin_pinyin": "Mandarin (Syllables)",
        "mandarin_pinyin_words": "Mandarin (Words)",
    }
    short_lbl = custom_labels.get(cid, short_lbl)
    ax.annotate(short_lbl, (r["metrics"]["h2_cond"], r["metrics"]["excess_page_mi"]),
                xytext=(r["metrics"]["h2_cond"] + dx, r["metrics"]["excess_page_mi"] + dy),
                fontsize=7.8, fontweight="bold" if cid in ("voynich_ZL3b-n", "chained_markov_grille") else "normal",
                color=CAT_COLOR[r["cat"]], ha=ha)

ax.set_xlim(1.85, 4.45)
ax.set_ylim(-0.07, 0.89)
ax.set_xlabel("Conditional Character Entropy H2 (bits/char)", fontsize=9.8)
ax.set_ylabel("Cross-Page Topicality Excess MI (bits)", fontsize=9.8)
ax.set_title("A. Phase Space: Low H2 vs. Cross-Page Topicality", fontsize=11.5, fontweight="bold", pad=8)
ax.grid(True, ls=":", alpha=0.45)

legend_elems = [
    plt.Line2D([0], [0], marker="*", color="w", label="Voynich MS (Real)", markerfacecolor="#C0392B", markersize=12),
    plt.Line2D([0], [0], marker="D", color="w", label="Hoax Generators", markerfacecolor="#8E44AD", markersize=7),
    plt.Line2D([0], [0], marker="P", color="w", label="Evolved Hybrid", markerfacecolor="#16A085", markersize=9),
    plt.Line2D([0], [0], marker="^", color="w", label="Historical Ciphers", markerfacecolor="#D35400", markersize=8),
    plt.Line2D([0], [0], marker="o", color="w", label="Natural Languages", markerfacecolor="#2471A3", markersize=8),
]
ax.legend(handles=legend_elems, frameon=False, fontsize=8.0, loc="upper right")

ax = axes[0, 1]
y = np.arange(len(contenders))
vals = [r["passed"] for r in contenders]
cols = [CAT_COLOR[r["cat"]] for r in contenders]
ax.barh(y, vals, color=cols, alpha=0.88, height=0.68)
for i, r in enumerate(contenders):
    ax.text(r["passed"] + 0.18, i, f"{r['passed']}/{total_tests}  (z={r['z_dist']:.2f})",
            va="center", fontsize=8.0, fontweight="bold" if i == 0 else "normal", color="#222222")
ax.set_yticks(y)
ax.set_yticklabels([r["label"] for r in contenders], fontsize=8.1)
ax.invert_yaxis()
ax.set_xlim(0, total_tests + 3.2)
ax.axvline(cipher_max + 0.5, color="#D35400", ls="--", lw=1.0, alpha=0.65)
ax.text(cipher_max + 0.65, len(contenders) - 0.6, f"Cipher Ceiling ({cipher_max}/{total_tests})", fontsize=8.1, color="#A04000", va="bottom")
ax.set_xlabel(f"v2 Forensic Tests Passed (out of {total_tests})", fontsize=9.8)
ax.set_title(f"B. Survival Leaderboard (All {len(contenders)} Contenders)", fontsize=11.5, fontweight="bold", pad=8)
ax.grid(axis="x", ls=":", alpha=0.45)

ax = axes[1, 0]
metric_keys = [
    ("h2_cond", "H2"),
    ("h3_cond", "H3"),
    ("zipf_alpha", "Zipf"),
    ("heaps_beta", "Heaps"),
    ("word_len_cv", "LenCV"),
    ("pos_rigidity", "Rigid"),
    ("adj_exact_rep_pct", "ExRep"),
    ("adj_quasi_rep_pct", "QRep"),
    ("line_end_enrichment", "LnEnd"),
    ("excess_page_mi", "PgMI"),
    ("zipf_len_freq_corr", "LenFrq"),
    ("word_len_skew", "Skew"),
    ("excess_boundary_mi", "BndMI"),
    ("line_start_enrichment", "LnStr"),
]
mat = np.zeros((len(contenders), len(metric_keys)))
for i, r in enumerate(contenders):
    for j, (mk, _) in enumerate(metric_keys):
        mat[i, j] = 1.0 if r["tests"][mk]["passed"] else 0.0

cmap = matplotlib.colors.ListedColormap(["#FADBD8", "#D4EFDF"])
ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)
for i in range(len(contenders)):
    for j in range(len(metric_keys)):
        txt = "P" if mat[i, j] > 0.5 else "F"
        col = "#1E8449" if mat[i, j] > 0.5 else "#922B21"
        ax.text(j, i, txt, ha="center", va="center", fontsize=7.0, fontweight="bold", color=col)
ax.set_xticks(np.arange(len(metric_keys)))
ax.set_xticklabels([m[1] for m in metric_keys], fontsize=7.8, rotation=30, ha="right")
ax.set_yticks(np.arange(len(contenders)))
ax.set_yticklabels([r["label"] for r in contenders], fontsize=7.7)
ax.set_xticks(np.arange(-0.5, len(metric_keys), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(contenders), 1), minor=True)
ax.grid(which="minor", color="#FFFFFF", lw=1.1)
ax.tick_params(which="minor", bottom=False, left=False)
ax.set_title("C. v2 Torture Matrix (14 Constraints: P=Pass, F=Fail)", fontsize=11.5, fontweight="bold", pad=8)

ax = axes[1, 1]
ab = evo["ablation"]
short_map = dict(metric_keys)


def _fail_note(failed_keys: list[str]) -> str:
    if not failed_keys:
        return "All pass"
    if len(failed_keys) <= 4:
        return "Fails " + ", ".join(short_map.get(k, k) for k in failed_keys)
    return f"{len(failed_keys)}/{total_tests} fail"


ev_failed = [k for k, v in ev_full["score"]["tests"].items() if not v["passed"]]
ev_ms = evo["multi_seed"]
ab_ms = evo.get("ablation_multiseed", {})


def _ab_note(key: str, fallback: str) -> str:
    if key in ab_ms:
        m = ab_ms[key]
        return f"{m['passed_mean']:.1f}±{m['passed_std']:.1f}/{total_tests} ({m['n_seeds']} seeds)"
    return fallback


ab_items = [
    ("Chained Markov Grille\n(+Chain, Bell, LnStr)", bench["results"]["chained_markov_grille"]["score"]["passed_count"], "#8E44AD", f"{ch_ms['passed_mean']:.2f}±{ch_ms['passed_std']:.2f} over {ch_ms['n_seeds']:,} seeds"),
    ("Evolved Hybrid\n(5 Mechanisms)", ev_full["score"]["passed_count"], "#16A085", f"{ev_ms['passed_mean']:.1f}±{ev_ms['passed_std']:.1f}, max {ev_ms['passed_max']}/{total_tests} ({ev_ms['n_seeds']:,} seeds)"),
    ("− Repeat Suppression\n(suppress_p = 0)", ab["no_repeat_suppression"]["score"]["passed_count"], "#1F618D", _ab_note("no_repeat_suppression", f"z→{ab['no_repeat_suppression']['z_distance']:.2f}")),
    ("− Line-End Rule\n(line_end_m = 0)", ab["no_line_end_rule"]["score"]["passed_count"], "#2E86C1", _ab_note("no_line_end_rule", "Loses LnEnd")),
    ("− Self-Citation\n(copy_prob = 0)", ab["no_self_citation"]["score"]["passed_count"], "#D68910", _ab_note("no_self_citation", "Loses QRep, PgMI")),
    ("− Section Switching\n(n_sections = 1)", ab["no_multisection"]["score"]["passed_count"], "#CA6F1E", _ab_note("no_multisection", "Loses H3, LenCV, PgMI")),
    ("− Slot Rigidity\n(random chars)", ab["no_slot_rigidity"]["score"]["passed_count"], "#C0392B", _ab_note("no_slot_rigidity", _fail_note(ab["no_slot_rigidity"]["failed_tests"]))),
]
y_ab = np.arange(len(ab_items))
ax.barh(y_ab, [x[1] for x in ab_items], color=[x[2] for x in ab_items], alpha=0.90, height=0.60)
for i, (_, sc, _, note) in enumerate(ab_items):
    ax.text(sc + 0.22, i, f"{sc}/{total_tests}  ({note})", va="center", fontsize=8.0,
            fontweight="bold" if i == 0 else "normal", color="#222222")
ax.set_yticks(y_ab)
ax.set_yticklabels([x[0] for x in ab_items], fontsize=8.0)
ax.invert_yaxis()
ax.set_xlim(0, total_tests + 9.2)
ax.set_xlabel(f"v2 Forensic Tests Passed (out of {total_tests})", fontsize=9.8)
ax.set_title("D. Mechanism Ladder: From 5/14 Collapse to 14/14 Breakthrough", fontsize=11.5, fontweight="bold", pad=8)
ax.grid(axis="x", ls=":", alpha=0.45)

plt.tight_layout(rect=[0, 0.01, 1, 0.928], h_pad=2.3, w_pad=2.2)
fig_path = OUT_DIR / "voynich_impossibility_frontier.png"
plt.savefig(fig_path, dpi=180, facecolor=fig.get_facecolor())
plt.close(fig)
print(f"Saved master figure to {fig_path}")

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
fig2.patch.set_facecolor("#FAF8F5")
for ax in (ax1, ax2):
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")

fig2.suptitle(
    "Grand Showdown & Blind Held-Out Forensic Audit: Why Even a 14/14 Hoax Gets Unmasked",
    fontsize=14.2, fontweight="bold", color="#1C1C1C", y=0.975,
)
fig2.text(
    0.5, 0.925,
    "Left: 14-test benchmark champions by hypothesis class. Right: unseen word-length autocorrelation & line-initial lengthening with 95% CIs.",
    ha="center", fontsize=10.0, color="#555555",
)

champions = [
    ("Chained Markov Grille\n(Hoax Champion)", bench["results"]["chained_markov_grille"]["score"]["passed_count"], bench["results"]["chained_markov_grille"]["score"]["z_distance"], "#8E44AD"),
    ("Evolved 5-Mech Hybrid\n(Adversarial Search)", ev_full["score"]["passed_count"], ev_full["score"]["z_distance"], "#16A085"),
    ("Morph Shorthand (Fin)\n(Syntactic Cipher)", bench["results"]["morph_shorthand_finnish"]["score"]["passed_count"], bench["results"]["morph_shorthand_finnish"]["score"]["z_distance"], "#D35400"),
    ("Naibbe Cipher (Ita)\n(Greshko 6-Table)", bench["results"]["naibbe_cipher_italian"]["score"]["passed_count"], bench["results"]["naibbe_cipher_italian"]["score"]["z_distance"], "#E67E22"),
    ("Mandarin Pinyin\n(Natural Language)", bench["results"]["mandarin_pinyin"]["score"]["passed_count"], bench["results"]["mandarin_pinyin"]["score"]["z_distance"], "#2471A3"),
    ("Cardan Grille (1-Sec)\n(Rugg Classical Hoax)", bench["results"]["cardan_grille_single"]["score"]["passed_count"], bench["results"]["cardan_grille_single"]["score"]["z_distance"], "#AF7AC5"),
]
yc = np.arange(len(champions))
ax1.barh(yc, [c[1] for c in champions], color=[c[3] for c in champions], alpha=0.90, height=0.58)
for i, (_, sc, zd, _) in enumerate(champions):
    ax1.text(sc + 0.22, i, f"{sc}/14  (z={zd:.2f})", va="center", fontsize=9.0, fontweight="bold" if i in (0, 2) else "normal", color="#222222")
ax1.set_yticks(yc)
ax1.set_yticklabels([c[0] for c in champions], fontsize=9.0)
ax1.invert_yaxis()
ax1.set_xlim(0, 17.5)
ax1.set_xlabel("v2 Benchmark Tests Passed (out of 14)", fontsize=10.0)
ax1.set_title("A. Hypothesis Class Champions on v2 Benchmark", fontsize=11.5, fontweight="bold", pad=10)
ax1.grid(axis="x", ls=":", alpha=0.45)

h_sys = heldout["systems"]
h_styles = {
    "voynich_ZL3b-n": ("#C0392B", "*", 280, (-0.008, -0.022, "right"), "Voynich MS (REAL)"),
    "chained_markov_grille": ("#8E44AD", "D", 145, (0.008, -0.016, "left"), "Chained Grille (14/14 Hoax)"),
    "morph_shorthand_finnish": ("#D35400", "^", 125, (0.009, 0.008, "left"), "Morph Cipher (Fin 8/14)"),
    "morph_shorthand_latin": ("#E67E22", "^", 100, (-0.008, 0.024, "right"), "Morph Cipher (Lat 7/14)"),
    "naibbe_cipher_italian": ("#BA4A00", "^", 110, (-0.010, -0.032, "center"), "Naibbe Cipher (7/14)"),
    "finnish": ("#2471A3", "o", 85, (0.008, -0.018, "left"), "Finnish"),
    "latin": ("#2471A3", "o", 85, (-0.008, -0.016, "right"), "Latin"),
    "italian": ("#2471A3", "o", 85, (-0.008, -0.018, "left"), "Italian"),
    "english_herbal": ("#2471A3", "o", 85, (0.008, 0.012, "left"), "English"),
    "mandarin_pinyin_words": ("#2471A3", "o", 85, (0.006, 0.022, "left"), "Mandarin (Words)"),
}

ax2.axhline(1.0, color="#AAAAAA", ls="--", lw=1.0, alpha=0.7)
ax2.axvline(0.0, color="#AAAAAA", ls="--", lw=1.0, alpha=0.7)
voy_qci = heldout.get("voynich_confounders", {}).get("quire_half_ci", {})
gen_mho = heldout.get("generator_multiseed_heldout", {})
if "word_len_lag1_autocorr" in voy_qci and "line_init_final_len_ratio" in voy_qci:
    ax2.axvspan(voy_qci["word_len_lag1_autocorr"]["ci95_low"], voy_qci["word_len_lag1_autocorr"]["ci95_high"], color="#FDEDEC", alpha=0.45, zorder=0)
    ax2.axhspan(voy_qci["line_init_final_len_ratio"]["ci95_low"], voy_qci["line_init_final_len_ratio"]["ci95_high"], color="#FDEDEC", alpha=0.45, zorder=0)
else:
    ax2.axhspan(1.08, 1.18, color="#FDEDEC", alpha=0.35, zorder=0)
    ax2.axvspan(0.11, 0.21, color="#FDEDEC", alpha=0.35, zorder=0)

for k, (col, mk, sz, (dx, dy, ha), lbl) in h_styles.items():
    if k not in h_sys:
        continue
    hd = h_sys[k]["heldout"]
    x_val = hd["word_len_lag1_autocorr"]
    y_val = hd["line_init_final_len_ratio"]
    if k == "voynich_ZL3b-n" and "word_len_lag1_autocorr" in voy_qci:
        xerr = [[max(0.0, x_val - voy_qci["word_len_lag1_autocorr"]["ci95_low"])], [max(0.0, voy_qci["word_len_lag1_autocorr"]["ci95_high"] - x_val)]]
        yerr = [[max(0.0, y_val - voy_qci["line_init_final_len_ratio"]["ci95_low"])], [max(0.0, voy_qci["line_init_final_len_ratio"]["ci95_high"] - y_val)]]
        ax2.errorbar(x_val, y_val, xerr=xerr, yerr=yerr, fmt="none", ecolor=col, elinewidth=1.4, capsize=3, alpha=0.85, zorder=5)
    elif k in gen_mho:
        gm = gen_mho[k]["metrics"]
        x_val = gm["word_len_lag1_autocorr"]["mean"]
        y_val = gm["line_init_final_len_ratio"]["mean"]
        xerr = [[max(0.0, x_val - gm["word_len_lag1_autocorr"]["ci95_low"])], [max(0.0, gm["word_len_lag1_autocorr"]["ci95_high"] - x_val)]]
        yerr = [[max(0.0, y_val - gm["line_init_final_len_ratio"]["ci95_low"])], [max(0.0, gm["line_init_final_len_ratio"]["ci95_high"] - y_val)]]
        ax2.errorbar(x_val, y_val, xerr=xerr, yerr=yerr, fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.8, zorder=5)
    ax2.scatter(x_val, y_val, c=col, marker=mk, s=sz, edgecolors="white", lw=0.9, zorder=6 if k in ("voynich_ZL3b-n", "chained_markov_grille") else 4)
    ax2.annotate(lbl, (x_val, y_val), xytext=(x_val + dx, y_val + dy),
                 fontsize=8.3, fontweight="bold" if k in ("voynich_ZL3b-n", "chained_markov_grille") else "normal",
                 color=col, ha=ha)

ax2.set_xlim(-0.18, 0.20)
ax2.set_ylim(0.92, 1.185)
ax2.set_xlabel("Held-Out #1: Adjacent Word-Length Lag-1 Autocorrelation", fontsize=9.8)
ax2.set_ylabel("Held-Out #2: Line-Initial / Line-Final Mean Length Ratio", fontsize=9.8)
ax2.set_title("B. Blind Held-Out Forensic Audit (Unseen Physical Signatures)", fontsize=11.5, fontweight="bold", pad=10)
ax2.grid(True, ls=":", alpha=0.45)

plt.tight_layout(rect=[0, 0.01, 1, 0.89], w_pad=2.4)
fig2_path = OUT_DIR / "voynich_grand_showdown_heldout.png"
plt.savefig(fig2_path, dpi=180, facecolor=fig2.get_facecolor())
plt.close(fig2)
print(f"Saved held-out showdown figure to {fig2_path}")

# ============================================================================
# FIGURE 3: v0.6 Methodological Frontier (2x2 Publication Panel)
# ============================================================================
rep_path = ROOT / "results" / "representation_robustness.json"
res_path = ROOT / "results" / "residual_audit.json"
cf_path = ROOT / "results" / "cipher_frontier.json"
if rep_path.exists() and res_path.exists() and cf_path.exists():
    rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
    res_data = json.loads(res_path.read_text(encoding="utf-8"))
    cf_data = json.loads(cf_path.read_text(encoding="utf-8"))
    wrap_data = heldout.get("char_wrap_fair_audit", {})

    fig3 = plt.figure(figsize=(16.5, 11.4), facecolor="#F8F7F4")
    gs3 = gridspec.GridSpec(2, 2, figure=fig3, hspace=0.40, wspace=0.28, left=0.095, right=0.975, top=0.895, bottom=0.075)
    fig3.suptitle(
        "voynich-bench v0.6: Methodological Frontier — Blind Residuals, Cipher Trilemma, IVTFF Robustness & Physical Wrapping",
        fontsize=14.0, fontweight="bold", color="#1C1C1C", y=0.968,
    )
    fig3.text(
        0.5, 0.935,
        "Calibrated against Voynich internal quire non-stationarity (AUC_internal), 100% lossless round-trip decoding, and real historical manuscripts (CREMMA 12–16c Latin, Copiale 1730s)",
        ha="center", fontsize=9.7, color="#555555",
    )

    # Panel A: Alphabet-Blind Multi-Scale Residuals (AUC vs 14/14 Grille vs AUC_internal)
    axA = fig3.add_subplot(gs3[0, 0])
    top_r = res_data["top_discriminative_residuals"]
    r_labels = [
        {
            "char_skip2_MI": "char_skip2_MI\nI(c_i; c_{i+2})",
            "intra_word_FL_given_M": "intra_word_FL|M\nI(first; last | mid)",
            "len_AC_lag1": "len_AC_lag1\nWord-Len AC(1)",
            "ed1_lag2_pct": "ed1_lag2\nQuasi-Rep Lag 2",
            "top30_gap_CV_burst": "top30_gap_CV\nWord Burstiness",
            "ed1_lag5_pct": "ed1_lag5\nQuasi-Rep Lag 5",
        }.get(x["feature"], x["feature"])
        for x in top_r
    ]
    y_pos = np.arange(len(top_r))
    auc_cg = [x["auc_vs_chained_grille"] for x in top_r]
    auc_int = [x["auc_internal_odd_even"] for x in top_r]
    axA.barh(y_pos - 0.19, auc_cg, height=0.35, color="#8E44AD", alpha=0.9, label="AUC: Voynich vs 14/14 Grille")
    axA.barh(y_pos + 0.19, auc_int, height=0.35, color="#95A5A6", alpha=0.85, label="AUC_internal (Voynich Odd vs Even Quires)")
    axA.axvline(0.5, color="#555555", lw=1.0, ls=":")
    axA.set_yticks(y_pos)
    axA.set_yticklabels(r_labels, fontsize=8.3)
    axA.set_ylim(len(top_r) + 0.65, -0.55)
    axA.set_xlim(0.45, 1.12)
    axA.set_xlabel("Direction-Agnostic ROC AUC (Block-Level, Alphabet-Blind)", fontsize=9.1)
    axA.set_title("A. Alphabet-Blind Multi-Scale Residuals (AUC vs Sanity Baseline)", fontsize=10.6, fontweight="bold", pad=8)
    for i, (ac, ai) in enumerate(zip(auc_cg, auc_int)):
        axA.text(ac + 0.01, i - 0.19, f"{ac:.3f}", va="center", fontsize=8.0, fontweight="bold", color="#5B2C6F")
        axA.text(ai + 0.01, i + 0.19, f"{ai:.3f}", va="center", fontsize=7.8, color="#566573")
    axA.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel B: Cipher Rate-Length-Ambiguity Pareto Frontier
    axB = fig3.add_subplot(gs3[0, 1])
    vt = cf_data["voynich_target"]
    lang_styles = {
        "latin": ("#1F618D", "o", "Latin (Classical)"),
        "finnish": ("#16A085", "s", "Finnish (Kalevala)"),
        "italian": ("#D35400", "^", "Italian (Dante)"),
        "medieval_latin_cremma": ("#7D3C98", "D", "CREMMA Medieval Latin (12–16c)"),
    }
    for lk, (col, mk, lbl) in lang_styles.items():
        if lk not in cf_data["languages"]:
            continue
        pts = cf_data["languages"][lk]["points"]
        ll = [p for p in pts if p["lossless_verified"]]
        ly = [p for p in pts if not p["lossless_verified"]]
        axB.plot([p["word_len_mean"] for p in ll], [p["h2_cond"] for p in ll],
                 color=col, marker=mk, lw=1.8, ms=6.2, label=f"{lbl} (100% lossless)")
        for p in ly:
            axB.scatter(p["word_len_mean"], p["h2_cond"], color=col, marker=mk, s=90,
                        facecolors="white", edgecolors=col, lw=2.0, zorder=6)
    axB.scatter(vt["word_len_mean"], vt["h2_cond"], color="#C0392B", marker="*", s=330, edgecolors="white", lw=0.9, zorder=8)
    axB.annotate("Voynich MS 408\n(L=4.98, H2=2.15)", (vt["word_len_mean"], vt["h2_cond"]),
                 xytext=(vt["word_len_mean"] + 0.65, vt["h2_cond"] - 0.62),
                 fontsize=8.4, fontweight="bold", color="#C0392B",
                 arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.0))
    axB.text(10.8, 2.88, "Hollow markers = Lossy Abjad\n(H(P|C) = 1.1–1.8 bits/word)",
             fontsize=7.9, color="#444444",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC"))
    axB.axhspan(1.90, 2.40, color="#FDEDEC", alpha=0.35, zorder=0)
    axB.axvspan(4.2, 5.8, color="#FDEDEC", alpha=0.35, zorder=0)
    axB.set_xlim(3.5, 18.6)
    axB.set_ylim(1.22, 4.05)
    axB.set_xlabel("Mean Cipher Word Length (chars/word)", fontsize=9.1)
    axB.set_ylabel("Conditional Char Entropy H2 (bits/char)", fontsize=9.1)
    axB.set_title("B. Cipher Trilemma: 100% Lossless Curves vs Lossy Abjad", fontsize=10.6, fontweight="bold", pad=8)
    axB.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    # Panel C: IVTFF Multi-Representation Drift (Max Drift / v2 Tolerance)
    axC = fig3.add_subplot(gs3[1, 0])
    bstab = rep_data["benchmark_stability"]
    abs_metrics = [(k, v["seg_drift_over_tol"], v["all_drift_over_tol"]) for k, v in bstab.items() if "all_drift_over_tol" in v]
    abs_metrics.sort(key=lambda x: -x[2])
    yC = np.arange(len(abs_metrics))
    colsC = ["#C0392B" if x[2] >= 1.0 else ("#D68910" if x[2] >= 0.5 else "#16A085") for x in abs_metrics]
    axC.barh(yC, [x[2] for x in abs_metrics], height=0.62, color=colsC, alpha=0.88, label="All reps (incl. Single-Glyph)")
    axC.scatter([x[1] for x in abs_metrics], yC, color="#1C1C1C", s=34, zorder=6, label="Segmentation/reading only (',' / [a:b])")
    axC.axvline(1.0, color="#C0392B", lw=1.3, ls="--")
    axC.text(1.03, 3.2, "1.0x v2 Tol\n(Fragile)", color="#C0392B", fontsize=8.0, fontweight="bold")
    axC.set_yticks(yC)
    axC.set_yticklabels([x[0] for x in abs_metrics], fontsize=8.1)
    axC.invert_yaxis()
    axC.set_xlim(0, 1.78)
    axC.set_xlabel("Max Absolute Drift / v2 Tolerance", fontsize=9.1)
    axC.set_title("C. IVTFF Transliteration & Segmentation Fragility (5 Representations)", fontsize=10.6, fontweight="bold", pad=8)
    for i, (_, sd, ad) in enumerate(abs_metrics):
        axC.text(ad + 0.03, i, f"{ad:.2f}x", va="center", fontsize=7.9, fontweight="bold" if ad >= 1.0 else "normal")
    axC.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Panel D: Physical Character-Width Greedy Wrapping Audit (Renewal Inspection Paradox)
    axD = fig3.add_subplot(gs3[1, 1])
    wsys = wrap_data.get("systems", {})
    d_order = [
        ("voynich_ZL3b-n", "Voynich MS\n(Real 15c)"),
        ("medieval_latin_cremma", "CREMMA Latin\n(Real 12–16c)"),
        ("copiale_plain_de", "Copiale German\n(Real 1730s)"),
        ("chained_markov_grille", "Chained Grille\n(14/14 Hoax)"),
        ("latin", "Latin\n(Classical)"),
        ("italian", "Italian\n(Dante)"),
        ("english_herbal", "English\n(Herbal)"),
    ]
    d_items = [(k, lbl, wsys[k]) for k, lbl in d_order if k in wsys]
    xD = np.arange(len(d_items))
    orig_if = [it[2]["orig"]["line_init_final_len_ratio"] for it in d_items]
    wrap_if = [it[2]["char_wrap"]["line_init_final_len_ratio"] for it in d_items]
    axD.bar(xD - 0.18, orig_if, width=0.35, color="#2E86C1", alpha=0.9, label="Original / Fixed-WPL Lines")
    axD.bar(xD + 0.18, wrap_if, width=0.35, color="#E67E22", alpha=0.9, label="Greedy Char-Wrap (43 ch/line)")
    axD.axhline(1.0, color="#555555", lw=1.0, ls="--")
    axD.set_xticks(xD)
    axD.set_xticklabels([it[1] for it in d_items], fontsize=7.9)
    axD.set_ylim(0.88, 1.39)
    axD.set_ylabel("Line-Initial / Line-Final Mean Word Length", fontsize=9.1)
    axD.set_title("D. Physical Line-Width Audit: Renewal Paradox vs Hyphenated MSS", fontsize=10.6, fontweight="bold", pad=8)
    for i, (ov, wv) in enumerate(zip(orig_if, wrap_if)):
        axD.text(i - 0.18, ov + 0.008, f"{ov:.2f}", ha="center", fontsize=7.4, color="#1B4F72", fontweight="bold")
        axD.text(i + 0.18, wv + 0.008, f"{wv:.2f}", ha="center", fontsize=7.4, color="#A04000", fontweight="bold")
    axD.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    fig3_path = OUT_DIR / "voynich_v06_frontier.png"
    fig3.savefig(fig3_path, dpi=180, facecolor=fig3.get_facecolor())
    plt.close(fig3)
    print(f"Saved v0.6 frontier figure to {fig3_path}")

# ============================================================================
# FIGURE 4: v0.7 Natural Experiments, 5 Independent Transliterations & Homophone Rank
# ============================================================================
nat_path = ROOT / "results" / "natural_experiments.json"
if nat_path.exists():
    nat = json.loads(nat_path.read_text(encoding="utf-8"))
    dg = nat["drawing_gap_experiment"]
    ct = nat["cross_transliteration_audit"]["transliterations"]
    hc = nat["homophone_context_audit"]["systems"]

    fig4 = plt.figure(figsize=(16.5, 11.4), facecolor="#F8F7F4")
    gs4 = gridspec.GridSpec(2, 2, figure=fig4, hspace=0.40, wspace=0.28, left=0.085, right=0.975, top=0.895, bottom=0.075)
    fig4.suptitle(
        "voynich-bench v0.7: Manuscript-Internal Natural Experiments, 5 Independent Transliterations & Spectral Homophony",
        fontsize=14.0, fontweight="bold", color="#1C1C1C", y=0.968,
    )
    fig4.text(
        0.5, 0.935,
        "Mid-line botanical drawing gaps (<->/<~>) causally decouple Boundary MI (-89%) from LenAC1 (invariant); all deep signatures replicate across 5 independent IVTFF 2.0 alphabets",
        ha="center", fontsize=9.6, color="#555555",
    )

    # Panel A: Drawing-Gap Causal Natural Experiment
    axA4 = fig4.add_subplot(gs4[0, 0])
    pc = dg["pair_comparisons"]
    a_keys = [
        ("unbroken_same_line_all", "Unbroken\nSame-Line\n(All)"),
        ("unbroken_same_gap_lines", "Unbroken\n(Same Gap\nLines)"),
        ("unbroken_folio_matched_n", "Unbroken\n(Folio-Matched\nN=756)"),
        ("drawing_gap_same_line", "<->/<~>\nDrawing Gap\n(Same Line!)"),
        ("cross_line_same_folio", "Cross-Line\nBreak\n(Same Folio)"),
    ]
    xA = np.arange(len(a_keys))
    bmis = [pc[k]["excess_bmi"] for k, _ in a_keys]
    lacs = [pc[k]["len_ac1"] for k, _ in a_keys]
    lac_lo = [pc[k]["len_ac1"] - pc[k]["len_ac1_ci95"][0] for k, _ in a_keys]
    lac_hi = [pc[k]["len_ac1_ci95"][1] - pc[k]["len_ac1"] for k, _ in a_keys]
    axA4.bar(xA - 0.19, bmis, width=0.36, color=["#2E86C1", "#2E86C1", "#1F618D", "#C0392B", "#7F8C8D"], alpha=0.9, label="Excess Boundary MI (bits)")
    axA4.bar(xA + 0.19, lacs, width=0.36, yerr=[lac_lo, lac_hi], capsize=3, color="#16A085", alpha=0.88, label="Word-Length Lag-1 AC (95% CI)")
    axA4.axhline(0.0, color="#555555", lw=0.8)
    axA4.set_xticks(xA)
    axA4.set_xticklabels([lbl for _, lbl in a_keys], fontsize=8.0)
    axA4.set_ylim(-0.01, 0.255)
    axA4.set_ylabel("Bits / Correlation", fontsize=9.1)
    axA4.set_title("A. Natural Experiment: Mid-Line Drawing Gaps (<->) Decouple BMI & LenAC1", fontsize=10.4, fontweight="bold", pad=8)
    for i, (b, l) in enumerate(zip(bmis, lacs)):
        axA4.text(i - 0.19, b + 0.006, f"{b:.3f}", ha="center", fontsize=7.6, fontweight="bold", color="#922B21" if i == 3 else "#1B4F72")
        axA4.text(i + 0.19, l + lac_hi[i] + 0.006, f"+{l:.3f}", ha="center", fontsize=7.5, color="#0E6251")
    axA4.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel B: Non-Prose Layout Slices (@L0 Labels, @R0 Circular vs Prose)
    axB4 = fig4.add_subplot(gs4[0, 1])
    nps = dg["non_prose_slices"]
    b_keys = [
        ("para_body", "Para Body\n(+P0)\n32,376 tok"),
        ("para_start", "Para Start\n(@P0/*P0)\n2,350 tok"),
        ("circular_radial", "Circular /\nRadial (R/C)\n2,387 tok"),
        ("labels", "Isolated\nLabels (@L0)\n1,033 tok"),
    ]
    xB = np.arange(len(b_keys))
    s_skip = [nps[k]["char_skip2_MI"] for k, _ in b_keys]
    s_flm = [nps[k]["intra_word_FL_given_M"] for k, _ in b_keys]
    s_lac = [nps[k]["len_AC_lag1"] for k, _ in b_keys]
    axB4.bar(xB - 0.25, s_skip, width=0.24, color="#8E44AD", alpha=0.9, label="char_skip2_MI (bits)")
    axB4.bar(xB, s_lac, width=0.24, color="#16A085", alpha=0.9, label="LenAC1 (word-len corr)")
    axB4.bar(xB + 0.25, s_flm, width=0.24, color="#D35400", alpha=0.9, label="intra_word_FL|M (bits)")
    axB4.set_xticks(xB)
    axB4.set_xticklabels([lbl for _, lbl in b_keys], fontsize=8.1)
    axB4.set_ylim(0.0, 1.12)
    axB4.set_ylabel("Metric Value", fontsize=9.1)
    axB4.set_title("B. Layout Slices: Deep Invariants Persist on Isolated @L0 Labels", fontsize=10.4, fontweight="bold", pad=8)
    for i, (sk, la, fl) in enumerate(zip(s_skip, s_lac, s_flm)):
        axB4.text(i - 0.25, sk + 0.018, f"{sk:.2f}", ha="center", fontsize=7.5, color="#5B2C6F", fontweight="bold")
        axB4.text(i, la + 0.018, f"+{la:.2f}", ha="center", fontsize=7.5, color="#0E6251", fontweight="bold")
        axB4.text(i + 0.25, fl + 0.018, f"{fl:.2f}", ha="center", fontsize=7.5, color="#A04000")
    axB4.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel C: 5 Independent IVTFF 2.0 Transliterations Invariance Check
    axC4 = fig4.add_subplot(gs4[1, 0])
    t_order = [
        ("ZL3b-n", "ZL3b-n\n(EVA, K=25)"),
        ("IT2a-n", "Takahashi\n(EVA, K=22)"),
        ("CD2a-n", "Currier\n(Nat, K=35)"),
        ("FG2a-n", "FSG\n(Nat, K=23)"),
        ("GC2a-n", "v101\n(Nat, K=162)"),
    ]
    xC = np.arange(len(t_order))
    c_skip = [ct[k]["residuals"]["char_skip2_MI"] for k, _ in t_order]
    c_rst = [ct[k]["heldout"]["bmi_line_reset_drop"] for k, _ in t_order]
    c_lac = [ct[k]["heldout"]["word_len_lag1_autocorr"] for k, _ in t_order]
    c_flm = [ct[k]["residuals"]["intra_word_FL_given_M"] for k, _ in t_order]
    axC4.plot(xC, c_skip, "o-", color="#8E44AD", lw=2.0, ms=7, label="char_skip2_MI (Grille ref: 0.35)")
    axC4.plot(xC, c_lac, "s-", color="#16A085", lw=2.0, ms=7, label="LenAC1 (Grille ref: +0.01)")
    axC4.plot(xC, c_rst, "^-", color="#2E86C1", lw=2.0, ms=7, label="BMI Line Reset Drop (Latin ref: 0.00)")
    axC4.plot(xC, c_flm, "D-", color="#C0392B", lw=2.0, ms=6.5, label="intra_word_FL|M (Grille ref: 0.28)")
    axC4.axhline(0.346, color="#8E44AD", ls=":", lw=1.0, alpha=0.6)
    axC4.axhline(0.281, color="#C0392B", ls=":", lw=1.0, alpha=0.6)
    axC4.set_xticks(xC)
    axC4.set_xticklabels([lbl for _, lbl in t_order], fontsize=8.0)
    axC4.set_ylim(0.0, 1.06)
    axC4.set_ylabel("Metric Value", fontsize=9.1)
    axC4.set_title("C. 5 Independent IVTFF 2.0 Transliterations (All Core Signatures Survive)", fontsize=10.4, fontweight="bold", pad=8)
    axC4.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Panel D: Distributional Homophone Compression (EffR/K vs Spectral Bipartiteness)
    axD4 = fig4.add_subplot(gs4[1, 1])
    d_styles = {
        "copiale_cipher_1730s": ("#D35400", "D", 115, (0.012, -0.012, "left"), "Copiale 1730s Cipher (K=85, EffR=15.0)"),
        "copiale_plain_de": ("#2E86C1", "o", 80, (0.012, -0.004, "left"), "Copiale German"),
        "medieval_latin_cremma": ("#1F618D", "o", 85, (0.012, 0.005, "left"), "CREMMA Latin (K=59)"),
        "latin_classical": ("#5499C7", "o", 70, (0.012, 0.004, "left"), "Latin"),
        "finnish_kalevala": ("#5499C7", "o", 70, (-0.012, -0.015, "right"), "Finnish"),
        "voynich_zl_eva": ("#C0392B", "*", 250, (-0.012, -0.016, "right"), "Voynich EVA (K=20, EffR=6.7)"),
        "voynich_single_glyph": ("#C0392B", "*", 200, (0.010, 0.007, "left"), "Voynich 1-Glyph (K=29)"),
        "voynich_currier_cd": ("#C0392B", "*", 180, (0.000, -0.021, "center"), "Voynich Currier (K=28)"),
        "voynich_v101_gc": ("#922B21", "*", 230, (-0.004, +0.014, "left"), "Voynich v101 (K=52, EffR=5.1)"),
        "chained_markov_grille": ("#8E44AD", "s", 110, (0.000, +0.013, "center"), "Chained Grille (14/14)"),
        "naibbe_cipher_italian": ("#BA4A00", "^", 100, (-0.010, 0.009, "right"), "Naibbe Cipher"),
    }
    for k, (col, mk, sz, (dx, dy, ha), lbl) in d_styles.items():
        if k not in hc:
            continue
        x_v = hc[k]["eff_rank_ratio"]
        y_v = hc[k]["bipartite_eig"]
        axD4.scatter(x_v, y_v, c=col, marker=mk, s=sz, edgecolors="white", lw=0.8, zorder=6 if "voynich" in k else 4)
        axD4.annotate(lbl, (x_v, y_v), xytext=(x_v + dx, y_v + dy), fontsize=7.6,
                      fontweight="bold" if k in ("voynich_zl_eva", "voynich_v101_gc", "copiale_cipher_1730s") else "normal",
                      color=col, ha=ha)
    axD4.set_xlim(0.05, 0.41)
    axD4.set_ylim(1.40, 1.685)
    axD4.set_xlabel("Effective SVD Transition Rank Ratio (EffR / K; Lower = More Homophones/Allographs)", fontsize=8.8)
    axD4.set_ylabel("Spectral Bipartiteness Eigenvalue (Higher = Stronger V/C Alternation)", fontsize=8.8)
    axD4.set_title("D. Symbol Context Rank & Bipartiteness (Voynich EffR ~ 5–7 Across All Alphabets)", fontsize=10.3, fontweight="bold", pad=8)
    axD4.grid(True, ls=":", alpha=0.45)

    fig4_path = OUT_DIR / "voynich_v07_natural_experiments.png"
    fig4.savefig(fig4_path, dpi=180, facecolor=fig4.get_facecolor())
    plt.close(fig4)
    print(f"Saved v0.7 natural experiments figure to {fig4_path}")
