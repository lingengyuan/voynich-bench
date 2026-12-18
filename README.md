# voynich-bench

Reproducible, alphabet-agnostic forensic benchmark for evaluating Voynich Manuscript decipherment, linguistic, and hoax hypotheses across **14 empirically calibrated constraints** and **5 blind held-out out-of-benchmark tests**, plus Currier A/B and Davis (2020) Scribes 1–5 stratification.

Interactive leaderboard: https://lingengyuan.github.io/voynich-bench/

![Grand Showdown & Blind Held-Out Forensic Audit](docs/figures/voynich_grand_showdown_heldout.png)

## Why `voynich-bench`

Published Voynich hypotheses routinely cherry-pick two or three favorable statistics while omitting constraints that falsify them. `voynich-bench` v0.4 pushes that falsification loop to its logical limit on the Zandbergen-Landini IVTFF EVA transliteration (`data/corpora/voynich_ZL3b-n.txt`, 38,982 tokens across 227 folios after splitting IVTFF drawing gaps `<->` and `<~>`):

1. **Standardized 14-constraint suite**: empirically audited via 20-quire leave-one-out jackknife, 50-replicate folio block bootstrap, 50-shuffle permutation tests, and EVA compound-glyph collapse.
2. **The Grand Showdown (19 systems)**: pits a 15th-century hand-executable **Chained Markov-Slot Grille** (Hoax Champion) against a real-language **Syntactic Morphological Shorthand Cipher** (Cipher Champion), Greshko's official 6-table **Naibbe Cipher** (plus a 6-variant section-deck stress test), Rugg's Cardan grilles, Timm's self-citation model, a 9-knob evolutionary optimizer, and 6 natural-language controls.
3. **Blind Held-Out Forensic Audit**: tests even a perfect **14/14** generator against 5 unseen physical and scribal signatures that were never used during design or optimization.

## Key findings (v0.4, 19 systems x 14 constraints + 5 blind held-out tests)

1. **A 15th-century hand-executable Chained Markov-Slot Grille cracks all 14/14 constraints (`z = 0.47`; `13.70 ± 0.48 / 14` across 10 independent seeds, `7/10` seeds scoring `14/14`).**
   - Combining 2-dialect slot tables (mirroring Currier A/B), 4-column previous-ending prefix chaining that resets at line starts, a symmetric Voynich-like bell-curve length profile with mild Zipf-2nd-law ordering, local self-citation, immediate repeat suppression, and scribal line-start `'p'` / line-end `'m'` rules satisfies all 14 calibrated constraints without neural networks or Voynich vocabulary copying.
2. **Real-language Syntactic Morphological Shorthand beats Greshko's Naibbe cipher (`8/14, z = 1.06` on Finnish; `7/14, z = 1.29` on Latin vs. Naibbe `7/14, z = 1.51`), exposing the real-language cipher ceiling.**
   - Preserving real word boundaries, agglutinative stem+ending morphology, and scribal ligature rules rescues cross-page topicality (`PgMI = 0.282`) and cross-word boundary MI (`BdMI = 0.183`), whereas official 6-table Naibbe destroys both (`PgMI = 0.005`, `BdMI = 0.0026`) even under 2-section and 5-section deck-shift stress tests.
   - Yet real natural languages carry thousands of distinct stems; encoding them unambiguously hits an information-theoretic entropy floor ($H_2 \ge 2.62$ bits) and cannot reproduce Voynich's `3.67%` adjacent edit-distance-1 quasi-repeats (`0.35–0.99%`).
3. **Blind Held-Out Forensic Audit unmasks even the `14/14` Hoax Champion.**
   - Although the `14/14` Chained Markov-Slot Grille also closely matches three unseen metrics (`Within-Line BMI = 0.1950 vs 0.1945`, `Word Bigram MI = 0.191 vs 0.181`, `Hapax = 62.6% vs 69.3%`), **two unseen physical/scribal signatures immediately expose it**:
     - **Adjacent word-length lag-1 autocorrelation (`LenAC1`)**: real Voynich is **`+0.1600`** vs. **`+0.0133`** for the 14/14 hoax (12× weaker), **`-0.0370`** for Naibbe, and **`-0.1470` / `-0.1264`** for Italian and English.
     - **Line-initial to line-final mean word length ratio (`LnI/F`)**: real Voynich lines shorten by **`14.0%`** toward the right parchment margin (`1.140×`), whereas the 14/14 hoax (`0.961×`), all ciphers (`0.992–0.998×`), and all natural languages (`0.988–1.016×`) show zero right-margin compression.
   - Takeaway: passing a fixed statistical benchmark proves sufficiency for that suite, never equivalence to MS 408.
4. **Robustness and manuscript stratification**:
   - Permutation significance (`N=50`): `excess_page_mi = 0.3246` (`z = 86.9, p = 0.0196`); `excess_boundary_mi = 0.1574` (`z = 364.7, p = 0.0196`). Within-line boundary MI (`0.1945`) drops 3.51× across line breaks (`0.0554`).
   - EVA compound-glyph collapse (`cth, cph, ckh, cfh, iii, ii, ee, ch, sh`) shifts Voynich $H_2$ by only `+0.196` bits (`2.151 → 2.346`), leaving European controls `0.75–1.01` bits higher.
   - Unsupervised TF-IDF + SVD separates Currier A/B folios at `97.3%` (`181/186`, JSD `0.468` bits, Jaccard `15.6%`).

## Blind held-out forensic audit (`voynich-bench audit`)

None of the 5 metrics below were used when designing or tuning any model.

| System | v2 Score | Within-Line BMI | Cross-Line BMI | Reset Ratio | Word Bigram MI | Len Lag-1 AC | Line Init/Final | Hapax % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (Real)** | **REF** | **0.1945** | **0.0554** | **3.51×** | **0.181** | **+0.1600** | **1.140×** | **69.3%** |
| **Chained Markov-Slot Grille** | **14/14** | 0.1950 | 0.0330 | 5.91× | 0.191 | **+0.0133** | **0.961×** | 62.6% |
| Morph Shorthand (Finnish) | 8/14 | 0.2233 | 0.0199 | 11.23× | 0.378 | +0.0783 | 0.997× | 56.6% |
| Morph Shorthand (Latin) | 7/14 | 0.2245 | 0.0157 | 14.26× | 0.099 | +0.0002 | 0.998× | 62.0% |
| Naibbe Cipher (Italian) | 7/14 | 0.0063 | 0.0255 | 0.25× | 0.098 | -0.0370 | 0.992× | 32.6% |
| Latin (Caesar + Virgil) | 3/14 | 0.0466 | 0.0902 | 0.52× | 0.198 | +0.0074 | 0.988× | 61.9% |
| Italian (*Divina Commedia*) | 3/14 | 0.0935 | 0.1379 | 0.68× | 0.377 | -0.1470 | 0.991× | 61.9% |
| Finnish (*Kalevala*) | 4/14 | 0.0434 | 0.0653 | 0.66× | 0.619 | +0.0598 | 1.000× | 63.8% |
| English (*Culpeper Herbal*) | 2/14 | 0.1090 | 0.1536 | 0.71× | 0.934 | -0.1264 | 1.016× | 43.7% |
| Mandarin Pinyin (Words) | 4/14 | 0.0139 | 0.0368 | 0.38× | 0.342 | +0.0373 | 1.005× | 67.8% |

![voynich-bench Master Results](docs/figures/voynich_impossibility_frontier.png)

## Full v2 leaderboard (19 systems x 14 constraints)

| System | Category | v2 Pass | v1 | Z-Dist | H2 | H3 | Zipf | Heaps | Skew | Rigid | ExRep% | QRep% | LnStr | LnEnd | PgMI | BndMI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (`ZL3b-n`)** | **Reference** | **REF** | **REF** | **0.00** | **2.15** | **1.89** | **-1.08** | **0.76** | **0.03** | **0.58** | **0.81** | **3.67** | **14.82×** | **19.86×** | **0.324** | **0.1574** |
| **Chained Markov Grille** | Hoax | **14/14** | **10/10** | **0.47** | 2.39 | 2.08 | -1.08 | 0.70 | 0.07 | 0.62 | 0.59 | 2.63 | 32.59× | 9.44× | 0.295 | 0.1594 |
| **Evolved 5-Mech Hybrid** | Adversarial | **10/14** | 9/10 | 1.09 | 2.50 | 1.81 | -1.20 | 0.84 | 0.18 | 0.58 | 1.18 | 3.58 | 1.22× | 8.95× | 0.426 | 0.0522 |
| **Morph Shorthand (Finnish)** | Cipher | **8/14** | 5/10 | 1.06 | 2.62 | 2.30 | -0.75 | 0.69 | 0.03 | 0.65 | 0.50 | 0.99 | 2.48× | 4.16× | 0.282 | 0.1831 |
| **Morph Shorthand (Latin)** | Cipher | **7/14** | 3/10 | 1.29 | 2.69 | 2.35 | -0.79 | 0.80 | 0.18 | 0.64 | 0.08 | 0.35 | 2.44× | 4.57× | 0.087 | 0.1810 |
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

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Run the full 14-constraint v2 benchmark across all 19 systems
voynich-bench run --corpora-dir data/corpora --output results/benchmark_results.json

# Run the blind held-out forensic audit and 10-seed Chained Grille check
voynich-bench audit --output results/heldout_audit.json --seeds 10

# Run Currier A/B and Davis (2020) Scribes 1-5 stratification
voynich-bench stratify --output results/stratification_results.json

# Run empirical quire jackknife, block bootstrap, permutation tests, and EVA sensitivity
voynich-bench calibrate --output-dir results --bootstrap 50 --permutations 50

# Evaluate your own candidate text (--suite v2 or --suite v1)
voynich-bench eval path/to/your_candidate.txt

# Run red-team evolution and 6-variant Naibbe stress test
python3 -m voynich_bench.optimizer

# Regenerate both figures and interactive GitHub Pages leaderboard (docs/index.html)
python3 scripts/generate_figures.py
python3 scripts/build_leaderboard_html.py

# Run all 20 unit tests
python3 -m unittest discover -s tests -v
```

## References and attribution

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for verified citations and traceability mappings.

- **Code**: MIT License ([`LICENSE`](LICENSE)).
- **Naibbe cipher tables and rules**: adapted from Michael A. Greshko (2025), [`greshko/naibbe-cipher`](https://github.com/greshko/naibbe-cipher) (MIT License; DOI: `10.1080/01611194.2025.2566408`).
- **Voynich transliteration (`data/corpora/voynich_ZL3b-n.txt`)**: Zandbergen-Landini IVTFF transliteration (`ZL3b-n.txt`), credited to René Zandbergen and Gabriel Landini via [voynich.nu](https://www.voynich.nu/).
- **Natural-language control corpora**: derived from Project Gutenberg public-domain editions ([`data/corpora/corpus_manifest.json`](data/corpora/corpus_manifest.json)).
