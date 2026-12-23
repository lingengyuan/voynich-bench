"""Generate publication-grade forensic figures for voynich-bench v0.5."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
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
    f"voynich-bench v0.5: The Voynich Manuscript Falsification Benchmark ({len(records)} Systems x {total_tests} Forensic Tests)",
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
