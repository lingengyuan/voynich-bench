"""Generate publication-grade forensic figures for voynich-bench v0.3."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCH_JSON = ROOT / "results" / "benchmark_results.json"
EVO_JSON = ROOT / "results" / "adversarial_evolution.json"
OUT_DIR = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(BENCH_JSON, "r", encoding="utf-8") as f:
    bench = json.load(f)
with open(EVO_JSON, "r", encoding="utf-8") as f:
    evo = json.load(f)

DISPLAY = {
    "voynich_ZL3b-n": ("Voynich MS (Real)", "ref"),
    "evolved_hybrid": ("Evolved Hybrid (Adversarial)", "evolved"),
    "mandarin_pinyin": ("Mandarin Pinyin (Syllables)", "natural"),
    "mandarin_pinyin_words": ("Mandarin Pinyin (Words)", "natural"),
    "finnish": ("Finnish (Kalevala)", "natural"),
    "italian": ("Italian (Dante)", "natural"),
    "latin": ("Latin (Caesar+Virgil)", "natural"),
    "english_herbal": ("English (Herbal)", "natural"),
    "naibbe_cipher_italian": ("Naibbe Cipher (Italian)", "cipher"),
    "naibbe_cipher_latin": ("Naibbe Cipher (Latin)", "cipher"),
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
fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.6), dpi=180)
fig.patch.set_facecolor("#FAF8F5")
for ax in axes.flat:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")

classical_max = max(r["passed"] for r in contenders if r["cat"] != "evolved")
evolved_passed = ev_full["score"]["passed_count"]
ms = evo["multi_seed"]

fig.suptitle(
    f"voynich-bench v0.3: The Voynich Manuscript Falsification Benchmark ({len(records)} Systems x {total_tests} Forensic Tests)",
    fontsize=15.5, fontweight="bold", color="#1C1C1C", y=0.975,
)
fig.text(
    0.5, 0.945,
    f"Official 6-table Naibbe leads classical models ({classical_max}/{total_tests}); evolved hybrid reaches {evolved_passed}/{total_tests} ({ms['passed_mean']:.1f}±{ms['passed_std']:.1f} across {ms['n_seeds']} seeds)",
    ha="center", fontsize=10.6, color="#555555",
)

ax = axes[0, 0]
h2_ref = ref_m["h2_cond"]
mi_ref = ref_m["excess_page_mi"]
ax.axvspan(h2_ref - 0.25, h2_ref + 0.25, color="#FDEDEC", alpha=0.50, zorder=0)
ax.axhspan(mi_ref - 0.12, mi_ref + 0.12, color="#EBF5FB", alpha=0.45, zorder=0)
ax.text(
    h2_ref, 0.67,
    f"Low-H2 Zone\n({h2_ref - 0.25:.2f}–{h2_ref + 0.25:.2f} bits)",
    ha="center", va="top", fontsize=8.2, color="#922B21",
)

label_offsets = {
    "voynich_ZL3b-n": (0.04, 0.045, "left"),
    "evolved_hybrid": (0.06, 0.025, "left"),
    "mandarin_pinyin": (-0.02, 0.045, "center"),
    "mandarin_pinyin_words": (0.06, 0.030, "left"),
    "naibbe_cipher_italian": (-0.02, -0.055, "left"),
    "cardan_grille_single": (0.06, 0.005, "left"),
    "cardan_grille_multisection": (0.08, -0.008, "left"),
    "word_nomenclature": (0.05, -0.035, "left"),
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
                   c=CAT_COLOR[r["cat"]], marker=CAT_MARKER[r["cat"]], s=85, edgecolors="white", lw=0.7, zorder=4)
        continue
    sz = 270 if cid == "voynich_ZL3b-n" else (165 if cid == "evolved_hybrid" else 95)
    ax.scatter(r["metrics"]["h2_cond"], r["metrics"]["excess_page_mi"],
               c=CAT_COLOR[r["cat"]], marker=CAT_MARKER[r["cat"]], s=sz, edgecolors="white", lw=0.8, zorder=5 if cid in ("voynich_ZL3b-n", "evolved_hybrid") else 4)
    dx, dy, ha = label_offsets.get(cid, (0.05, 0.01, "left"))
    short_lbl = r["label"].split(" (")[0] if cid not in ("cardan_grille_single", "cardan_grille_multisection", "voynich_ZL3b-n") else r["label"]
    if cid == "cardan_grille_multisection":
        short_lbl = "Cardan Grille (5-Sec)"
    elif cid == "cardan_grille_single":
        short_lbl = "Cardan Grille (1-Sec)"
    elif cid == "voynich_ZL3b-n":
        short_lbl = "Voynich MS (Real)"
    elif cid == "latin":
        short_lbl = "Latin / Monoalphabetic"
    elif cid == "naibbe_cipher_italian":
        short_lbl = "Naibbe Cipher (Lat & Ita)"
    elif cid == "mandarin_pinyin":
        short_lbl = "Mandarin (Syllables)"
    elif cid == "mandarin_pinyin_words":
        short_lbl = "Mandarin (Words)"
    ax.annotate(short_lbl, (r["metrics"]["h2_cond"], r["metrics"]["excess_page_mi"]),
                xytext=(r["metrics"]["h2_cond"] + dx, r["metrics"]["excess_page_mi"] + dy),
                fontsize=8.1, fontweight="bold" if cid in ("voynich_ZL3b-n", "evolved_hybrid") else "normal",
                color=CAT_COLOR[r["cat"]], ha=ha)

ax.set_xlim(1.85, 4.45)
ax.set_ylim(-0.07, 0.89)
ax.set_xlabel("Conditional Character Entropy H2 (bits/char)", fontsize=9.8)
ax.set_ylabel("Cross-Page Topicality Excess MI (bits)", fontsize=9.8)
ax.set_title("A. Impossibility Frontier: Low H2 vs. Cross-Page Topicality", fontsize=11.5, fontweight="bold", pad=8)
ax.grid(True, ls=":", alpha=0.45)

legend_elems = [
    plt.Line2D([0], [0], marker="*", color="w", label="Voynich MS (Real)", markerfacecolor="#C0392B", markersize=12),
    plt.Line2D([0], [0], marker="P", color="w", label="Evolved Hybrid", markerfacecolor="#16A085", markersize=9),
    plt.Line2D([0], [0], marker="o", color="w", label="Natural Languages", markerfacecolor="#2471A3", markersize=8),
    plt.Line2D([0], [0], marker="^", color="w", label="Historical Ciphers", markerfacecolor="#D35400", markersize=8),
    plt.Line2D([0], [0], marker="D", color="w", label="Hoax Generators", markerfacecolor="#8E44AD", markersize=7),
]
ax.legend(handles=legend_elems, frameon=False, fontsize=8.0, loc="upper right")

ax = axes[0, 1]
y = np.arange(len(contenders))
vals = [r["passed"] for r in contenders]
cols = [CAT_COLOR[r["cat"]] for r in contenders]
ax.barh(y, vals, color=cols, alpha=0.88, height=0.68)
for i, r in enumerate(contenders):
    ax.text(r["passed"] + 0.18, i, f"{r['passed']}/{total_tests}  (z={r['z_dist']:.2f})",
            va="center", fontsize=8.4, fontweight="bold" if i == 0 else "normal", color="#222222")
ax.set_yticks(y)
ax.set_yticklabels([r["label"] for r in contenders], fontsize=8.6)
ax.invert_yaxis()
ax.set_xlim(0, total_tests + 2.4)
ax.axvline(classical_max + 0.5, color="#888888", ls="--", lw=1.0, alpha=0.7)
ax.text(classical_max + 0.65, len(contenders) - 0.6, f"Classical Ceiling ({classical_max}/{total_tests})", fontsize=8.3, color="#555555", va="bottom")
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
        ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, fontweight="bold", color=col)
ax.set_xticks(np.arange(len(metric_keys)))
ax.set_xticklabels([m[1] for m in metric_keys], fontsize=7.9, rotation=30, ha="right")
ax.set_yticks(np.arange(len(contenders)))
ax.set_yticklabels([r["label"] for r in contenders], fontsize=8.1)
ax.set_xticks(np.arange(-0.5, len(metric_keys), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(contenders), 1), minor=True)
ax.grid(which="minor", color="#FFFFFF", lw=1.2)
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
ab_items = [
    ("Full Evolved Hybrid\n(5 Mechanisms)", ev_full["score"]["passed_count"], "#16A085", _fail_note(ev_failed)),
    ("− Repeat Suppression\n(suppress_p = 0)", ab["no_repeat_suppression"]["score"]["passed_count"], "#1F618D", f"z→{ab['no_repeat_suppression']['z_distance']:.2f}, ExRep fails"),
    ("− Line-End Rule\n(line_end_m = 0)", ab["no_line_end_rule"]["score"]["passed_count"], "#2E86C1", "Loses LnEnd"),
    ("− Self-Citation\n(copy_prob = 0)", ab["no_self_citation"]["score"]["passed_count"], "#D68910", "Loses QRep, PgMI"),
    ("− Section Switching\n(n_sections = 1)", ab["no_multisection"]["score"]["passed_count"], "#CA6F1E", "Loses H3, LenCV, PgMI"),
    ("− Slot Rigidity\n(random chars)", ab["no_slot_rigidity"]["score"]["passed_count"], "#C0392B", _fail_note(ab["no_slot_rigidity"]["failed_tests"])),
]
y_ab = np.arange(len(ab_items))
ax.barh(y_ab, [x[1] for x in ab_items], color=[x[2] for x in ab_items], alpha=0.90, height=0.58)
for i, (_, sc, _, note) in enumerate(ab_items):
    ax.text(sc + 0.22, i, f"{sc}/{total_tests}  ({note})", va="center", fontsize=8.2,
            fontweight="bold" if i == 0 else "normal", color="#222222")
ax.set_yticks(y_ab)
ax.set_yticklabels([x[0] for x in ab_items], fontsize=8.4)
ax.invert_yaxis()
ax.set_xlim(0, total_tests + 6.5)
ax.set_xlabel(f"v2 Forensic Tests Passed (out of {total_tests})", fontsize=9.8)
ax.set_title("D. v2 Ablation Study: Minimum Necessary Complexity", fontsize=11.5, fontweight="bold", pad=8)
ax.grid(axis="x", ls=":", alpha=0.45)

plt.tight_layout(rect=[0, 0.01, 1, 0.925], h_pad=2.4, w_pad=2.2)
fig_path = OUT_DIR / "voynich_impossibility_frontier.png"
plt.savefig(fig_path, dpi=180, facecolor=fig.get_facecolor())
print(f"Saved master figure to {fig_path}")
