# voynich-bench

Reproducible, alphabet-agnostic forensic benchmark for evaluating Voynich Manuscript decipherment, linguistic, and hoax hypotheses across **14 second-generation structural constraints**, calibrated by quire jackknife, folio block bootstrap, permutation significance tests, EVA compound-glyph collapse, and Currier A/B + Davis (2020) Scribes 1–5 stratification.

Interactive leaderboard: https://lingengyuan.github.io/voynich-bench/

![voynich-bench Master Results](docs/figures/voynich_impossibility_frontier.png)

## Why `voynich-bench`

Published Voynich hypotheses often validate against two or three favorable statistics while omitting constraints that falsify them. `voynich-bench` v0.3 evaluates every candidate text on the exact same **14 constraints** (with backward-compatible v1 10-test scoring) computed on the Zandbergen-Landini IVTFF EVA transliteration (`data/corpora/voynich_ZL3b-n.txt`, 38,982 tokens across 227 folios after splitting IVTFF drawing gaps `<->` and `<~>`):

- **Alphabet-agnostic and deterministic**: runs on any space-delimited text without assuming EVA letter identities (`seed=42`, plus 10-seed evaluation for adversarial optimization).
- **Empirically calibrated**: tolerances are audited against leave-one-quire-out jackknife standard errors (20 quires), folio block bootstrap 95% intervals (`B=50`), permutation null tests (`N=50`), and EVA-to-single-glyph transliteration collapse.
- **Faithful cipher and hoax baselines**: includes Greshko's (2025/2026) official 6-table, 78-card Naibbe cipher on Latin and Italian (plus a 6-variant section-deck stress test), Rugg's Cardan grilles, Timm's self-citation model, and a 9-knob adversarial evolutionary optimizer.
- **Manuscript stratification**: quantifies Currier A/B dialect divergence and Davis (2020) Scribes 1–5 directly from IVTFF `$L` and `$H` metadata.

## Key findings (v0.3, 16 systems x 14 constraints)

1. **The official 6-table Naibbe cipher leads all classical hypotheses (`7/14`, lowest classical `z_distance`: `1.51` Italian, `1.52` Latin), yet hits a hard structural ceiling under stress testing.**
   - Vanilla 78-card Naibbe generates 5,704–5,922 unique word types and passes $H_2$ (`2.11–2.12`), $H_3$ (`1.81–1.83`), Zipf (`-0.91`), `LenCV` (`0.30–0.32`), exact slot rigidity (`0.58`), Zipf length-frequency correlation (`-0.215`), and symmetric word-length skew (`0.05–0.07` vs. Voynich `0.03`).
   - Stress-testing Naibbe with **2-section and 5-section deck shifts plus an explicit line-end `'m'` rule** lifts `Excess MI` only to `0.048–0.096` (vs. Voynich `0.324` bits) and raises v1 survival to `6/10` (`z=1.13`), but stays stuck at **`7/14` (`z=1.39`)** on v2. Across all 6 Naibbe variants, **cross-word boundary character MI remains locked near zero (`0.0022–0.0035` vs. Voynich `0.1574` bits, permutation `z=364.7`)**.
2. **Adding immediate repeat suppression reveals a deeper $H_2$–repetition trade-off and exposes four second-generation walls.**
   - In v0.2, the evolved generator hit `9/10` only by over-generating exact adjacent repeats (`8.62%`). Adding a scribal repeat-suppression knob (`repeat_suppression_p`) brings `ExRep` down to `1.18%` and drops `z_distance` from `4.97` to `1.09`, yet **$H_2$ rebounds to `2.50` bits** (exceeding `2.15 ± 0.25`) once high-frequency consecutive repeats are suppressed.
   - Across 10 independent seeds, the 9-knob evolved hybrid averages **`9.00 ± 1.05 / 14`** (peak `10/14`, v1 `8.30 ± 0.68 / 10`). It fails `H2`, Zipf length-frequency correlation (`+0.051` vs. `-0.266`), cross-word boundary MI (`0.052` vs. `0.157`), and line-start gallows enrichment (`1.22×` vs. `14.82×` for EVA `'p'`).
   - Notably, Vigenère is the only classical cipher to match Voynich's cross-word boundary MI (`0.1569` bits), caused by its running key phase locking adjacent word boundaries—while blowing up $H_2$ to `4.27` bits.
3. **Mandarin Pinyin exposes a Syllable–Word Dilemma**:
   - Syllable-delimited Pinyin (~388 syllables) passes `5/14` (hits $H_2$, $H_3$, rigidity, topicality, length-frequency) but collapses on Heaps' $\beta$ (`0.11`).
   - Word-segmented Pinyin (`jieba`, 9,416 types) recovers Zipf (`-1.01`), Heaps' $\beta$ (`0.70`), and `ExRep` (`0.34%`), scoring `4/14` (`z=1.80`), but joining syllables breaks low $H_2$ (`2.75`), rigidity (`0.40`), and word-length symmetry (`skew=0.86`).
4. **Robustness to EVA compound-glyph collapse (Bowern & Lindemann 2021 check)**:
   - Collapsing multi-letter EVA sequences (`cth, cph, ckh, cfh, iii, ii, ee, ch, sh`) into single symbols raises Voynich $H_2$ by only **`+0.196` bits** (`2.151 → 2.346`) and lowers slot rigidity from `0.576` to `0.512`. European natural languages remain `0.75–1.01` bits higher than collapsed Voynich, and both Naibbe ciphers stay at `7/14`.
5. **Currier A/B and Davis (2020) Scribes 1–5 stratification**:
   - Unsupervised TF-IDF + SVD (`PC1`) separates Currier A and B folios ($\ge 60$ tokens) at **`97.3%` (`181/186`)** with JSD **`0.468` bits** and **`15.6%`** Jaccard overlap.
   - Currier B (Scribes 2 and 3) drives the manuscript's sharpest boundary signals: `Excess Boundary MI` reaches `0.210–0.226` bits (vs. `0.115` for Scribe 1), line-start `'p'` enrichment hits `20.9–21.1×`, and line-end enrichment reaches `26.2–31.3×`.

## v2 Leaderboard (14 constraints)

| System | Category | v2 Pass | v1 | Z-Dist | H2 | H3 | Zipf | Heaps | Skew | Rigid | ExRep% | QRep% | LnStr | LnEnd | PgMI | BndMI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (`ZL3b-n`)** | **Reference** | **REF** | **REF** | **0.00** | **2.15** | **1.89** | **-1.08** | **0.76** | **0.03** | **0.58** | **0.81** | **3.67** | **14.82×** | **19.86×** | **0.324** | **0.1574** |
| **Evolved 5-Mech Hybrid** | Adversarial | **10/14** | 9/10 | **1.09** | 2.50 | 1.81 | -1.20 | 0.84 | 0.18 | 0.58 | 1.18 | 3.58 | 1.22× | 8.95× | 0.426 | 0.0522 |
| **Naibbe Cipher (Italian)** | Cipher | **7/14** | 5/10 | 1.51 | 2.12 | 1.83 | -0.91 | 0.57 | 0.05 | 0.58 | 0.15 | 1.17 | 1.17× | 1.07× | 0.005 | 0.0026 |
| **Naibbe Cipher (Latin)** | Cipher | **7/14** | 5/10 | 1.52 | 2.11 | 1.81 | -0.91 | 0.57 | 0.07 | 0.58 | 0.13 | 1.08 | 1.09× | 1.15× | -0.001 | 0.0023 |
| Mandarin Pinyin (Syllables) | Natural | **5/14** | 4/10 | 2.09 | 2.27 | 1.93 | -1.64 | 0.11 | 0.58 | 0.56 | 1.32 | 5.17 | 1.18× | 1.07× | 0.187 | 0.0152 |
| Mandarin Pinyin (Words) | Natural | **4/14** | 3/10 | 1.80 | 2.75 | 2.33 | -1.01 | 0.70 | 0.86 | 0.40 | 0.34 | 1.17 | 1.18× | 1.08× | 0.186 | 0.0103 |
| Finnish (*Kalevala*) | Natural | **4/14** | 3/10 | 2.19 | 3.31 | 2.82 | -0.71 | 0.77 | 0.60 | 0.39 | 0.20 | 0.21 | 1.27× | 1.15× | 0.375 | 0.0369 |
| Cardan Grille (Single) | Hoax | **4/14** | 3/10 | 2.35 | 2.29 | 1.98 | -0.60 | 0.18 | 0.25 | 0.66 | 2.66 | 7.28 | 1.11× | 1.24× | 0.045 | -0.0002 |
| Word Nomenclature | Cipher | **3/14** | 3/10 | 1.65 | 2.56 | 2.19 | -0.78 | 0.83 | 0.30 | 0.64 | 0.01 | 1.06 | 1.04× | 1.09× | 0.120 | 0.0007 |
| Italian (*Divina Commedia*) | Natural | **3/14** | 2/10 | 2.10 | 3.09 | 2.63 | -1.03 | 0.72 | 0.66 | 0.26 | 0.05 | 1.49 | 1.18× | 1.03× | 0.055 | 0.0883 |
| Latin (Caesar + Virgil) | Natural | **3/14** | 2/10 | 2.27 | 3.35 | 2.80 | -0.78 | 0.83 | 0.40 | 0.31 | 0.01 | 0.20 | 1.15× | 1.16× | 0.120 | 0.0392 |
| Monoalphabetic Cipher | Cipher | **3/14** | 2/10 | 2.27 | 3.35 | 2.80 | -0.78 | 0.83 | 0.40 | 0.31 | 0.01 | 0.20 | 1.12× | 1.18× | 0.120 | 0.0392 |
| Self-Citation Hoax (Timm) | Hoax | **3/14** | 2/10 | 2.96 | 3.38 | 3.14 | -0.38 | 0.94 | 0.59 | 0.43 | 2.70 | 10.41 | 1.13× | 1.16× | 0.429 | 0.0026 |
| Cardan Grille (5-Section) | Hoax | **3/14** | 2/10 | 3.33 | 2.08 | 1.64 | -1.31 | 0.39 | 0.08 | 0.66 | 5.87 | 6.64 | 1.04× | 1.17× | 0.809 | 0.0269 |
| Vigenère Cipher | Cipher | **3/14** | 1/10 | 3.37 | 4.27 | 3.57 | -0.68 | 0.88 | 0.40 | 0.23 | 0.01 | 0.11 | 1.23× | 1.18× | 0.024 | 0.1569 |
| English (*Culpeper Herbal*) | Natural | **2/14** | 1/10 | 2.22 | 3.23 | 2.48 | -1.07 | 0.52 | 0.91 | 0.25 | 0.03 | 1.07 | 1.13× | 1.27× | 0.104 | 0.0965 |

## Greshko Naibbe stress test

| Variant | Types | v1 | v2 | v2 Z-Dist | PgMI | BndMI | LnEnd |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Latin (Vanilla 78-card) | 5,922 | 5/10 | 7/14 | 1.52 | -0.001 | 0.0023 | 1.15× |
| Italian (Vanilla 78-card) | 5,704 | 5/10 | 7/14 | 1.51 | 0.005 | 0.0026 | 1.07× |
| Latin (2-Section Deck Shift) | 6,419 | 5/10 | 7/14 | 1.48 | 0.044 | 0.0022 | 1.16× |
| Italian (2-Section Deck Shift) | 6,243 | 5/10 | 6/14 | 1.47 | 0.049 | 0.0034 | 1.16× |
| Italian (5-Section Deck Shift) | 6,541 | 5/10 | 6/14 | 1.47 | 0.096 | 0.0035 | 1.17× |
| Italian (2-Section + Line-End `'m'`) | 6,626 | **6/10** | **7/14** | **1.39** | 0.048 | 0.0033 | 7.98× |

## Empirical calibration (`V2_TOLERANCES`)

All 14 scored constraints in [`src/voynich_bench/metrics.py`](src/voynich_bench/metrics.py) are audited against 20-quire leave-one-out jackknife standard errors (`Quire SE`) and 50-replicate folio block bootstrap standard deviations (`Boot SD`) in [`results/calibration_bootstrap.json`](results/calibration_bootstrap.json). Two-sided tolerances span `1.36×–11.41×` quire SE.

| Metric key | Voynich | Pass rule | Quire SE | Boot SD | Tol / SE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `h2_cond` | 2.151 | `±0.25` | 0.0551 | 0.0135 | 4.54× |
| `h3_cond` | 1.892 | `±0.25` | 0.0521 | 0.0139 | 4.79× |
| `zipf_alpha` | -1.075 | `±0.20` | 0.0429 | N/A | 4.66× |
| `heaps_beta` | 0.757 | `±0.12` | 0.0428 | N/A | 2.80× |
| `word_len_cv` | 0.366 | `±0.10` | 0.0088 | 0.0032 | 11.41× |
| `pos_rigidity` | 0.576 | `±0.10` | 0.0159 | 0.0044 | 6.30× |
| `adj_exact_rep_pct` | 0.811 | `±0.50` | 0.0802 | 0.0365 | 6.23× |
| `adj_quasi_rep_pct` | 3.666 | `±1.50` | 0.3382 | 0.2578 | 4.43× |
| `line_end_enrichment` | 19.856× | `>=3.0` | 5.8655 | 3.9305 | 1-sided |
| `excess_page_mi` | 0.324 | `±0.12` | 0.0885 | N/A | 1.36× |
| `zipf_len_freq_corr` | -0.266 | `±0.15` | 0.0192 | 0.0177 | 7.82× |
| `word_len_skew` | 0.028 | `±0.25` | 0.0369 | 0.0227 | 6.78× |
| `excess_boundary_mi` | 0.1574 | `±0.05` | 0.0237 | 0.0060 | 2.11× |
| `line_start_enrichment` | 14.817× | `>=3.0` | 2.3885 | 1.2301 | 1-sided |

Permutation significance (`N=50` shuffles): `excess_page_mi` `z=86.9` (`p=0.0196`); `excess_boundary_mi` `z=364.7` (`p=0.0196`).

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Run the full 14-constraint v2 benchmark (also records v1 10-test scores)
voynich-bench run --corpora-dir data/corpora --output results/benchmark_results.json

# Run Currier A/B and Davis (2020) Scribes 1-5 stratification
voynich-bench stratify --output results/stratification_results.json

# Run empirical quire jackknife, block bootstrap, permutation tests, and EVA sensitivity
voynich-bench calibrate --output-dir results --bootstrap 50 --permutations 50

# Evaluate your own candidate text (supports --suite v2 or --suite v1)
voynich-bench eval path/to/your_candidate.txt

# Run red-team evolution (v1 + v2 + 10-seed check + 5 ablations) and 6-variant Naibbe stress test
python3 -m voynich_bench.optimizer

# Regenerate figure and interactive GitHub Pages leaderboard (docs/index.html)
python3 scripts/generate_figures.py
python3 scripts/build_leaderboard_html.py

# Run all 18 unit tests
python3 -m unittest discover -s tests -v
```

## References and attribution

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for verified citations and traceability mappings.

- **Code**: MIT License ([`LICENSE`](LICENSE)).
- **Naibbe cipher tables and rules**: adapted from Michael A. Greshko (2025), [`greshko/naibbe-cipher`](https://github.com/greshko/naibbe-cipher) (MIT License; DOI: `10.1080/01611194.2025.2566408`).
- **Voynich transliteration (`data/corpora/voynich_ZL3b-n.txt`)**: Zandbergen-Landini IVTFF transliteration (`ZL3b-n.txt`), credited to René Zandbergen and Gabriel Landini via [voynich.nu](https://www.voynich.nu/).
- **Natural-language control corpora**: derived from Project Gutenberg public-domain editions ([`data/corpora/corpus_manifest.json`](data/corpora/corpus_manifest.json)).
