# voynich-bench

Reproducible, alphabet-agnostic forensic benchmark for evaluating Voynich Manuscript decipherment, linguistic, and hoax hypotheses across **14 empirically calibrated constraints** and **5 blind held-out out-of-benchmark tests**, plus Currier A/B and Davis (2020) Scribes 1–5 stratification.

Interactive leaderboard: https://lingengyuan.github.io/voynich-bench/

![Grand Showdown & Blind Held-Out Forensic Audit](docs/figures/voynich_grand_showdown_heldout.png)

## Why `voynich-bench`

Published Voynich hypotheses routinely cherry-pick two or three favorable statistics while omitting constraints that falsify them. `voynich-bench` v0.7 pushes that falsification loop to publication-grade rigor across **5 independent IVTFF 2.0 transliterations**, manuscript-internal causal natural experiments, alphabet-blind multi-scale residuals, and real historical manuscript controls (centered on `data/corpora/voynich_ZL3b-n.txt`, 38,982 tokens across 227 folios):

1. **Standardized 14-constraint suite + Multi-Representation Audit**: empirically audited via 18-quire jackknife, **10,000-replicate unbiased without-replacement half-sampling**, **100,000 global + 10,000 hierarchical permutations**, and a **5-representation IVTFF robustness matrix** (flagging `word_len_skew` as `1.51×` tolerance-fragile to the 2,748 uncertain comma spaces).
2. **The Grand Showdown (19 systems) + Real Historical Manuscript Controls**: pits a 15th-century **Chained Markov-Slot Grille** (`2,000 seeds`) against real-language ciphers, Greshko's 6-table **Naibbe Cipher** (`6 × 500 seeds`), a **12-restart CRN evolutionary optimizer** (`1,000 unseen seeds`), 6 modern/classical languages, **AND 3 real historical manuscript controls** — **CREMMA Medii Aevi** (21 real 12th–16th c. abbreviated Latin parchment manuscripts, 4,100 physical lines) and the **1730s Copiale Cipher** (both its 105-page 135-symbol homophonic ciphertext and its handwritten German plaintext).
3. **Alphabet-Blind Multi-Scale Residuals, Physical Line-Width Audit & Cipher Trilemma**: replaces fragile single-metric checks with frequency-rank blind residuals calibrated against Voynich's odd-vs-even quire baseline (`AUC_internal`), exposes the renewal inspection paradox behind naive `Line Init/Fin` wrapping, and proves the formal **Rate–Length–Ambiguity cipher trilemma** via 100%-verified lossless round-trip decoding.

## Key findings (v0.5–v0.7, 19 systems x 14 constraints + bias-corrected blind held-out audit)

1. **A 15th-century hand-executable Chained Markov-Slot Grille cracks all 14/14 constraints (`z = 0.47`; `13.68 ± 0.52 / 14` across 2,000 independent seeds, `1,410/2,000 = 70.50%` perfect 14/14, 95% Wilson CI `[68.46%, 72.46%]`).**
   - Exact per-constraint failure rates across 2,000 seeds: `h2_cond` (`18.6%`), `pos_rigidity` (`5.2%`), `word_len_skew` (`4.1%`), `line_end_enrichment` (`3.35%`), `zipf_len_freq_corr` (`0.70%`), `excess_boundary_mi` (`0.15%`).
2. **Real-language Syntactic Morphological Shorthand beats Greshko's Naibbe cipher (`8/14, z = 1.06` on Finnish; `7/14, z = 1.29` on Latin vs. Naibbe `7.00 ± 0.00 / 14` across 500 seeds, `z = 1.52`).**
   - Across **6 Naibbe variants × 500 seeds** (3,000 runs), vanilla Latin and Italian Naibbe score strictly `7/14` on 100% of seeds (`PgMI = 0.0004–0.0022`, `BdMI = 0.0026–0.0031`). Even 2-section decks + explicit line-end `'m'` cap out at `7.84 ± 0.37 / 14` (`max 8/14`, `BdMI = 0.0033`).
3. **CRN multi-restart evolution (`12 restarts`, bounded saturated loss) maps the exact structural ceiling of the 9-knob / 5-mechanism family.**
   - On **1,000 unseen held-out seeds**, the evolved genome achieves **`9.98 ± 1.08 / 14`** (`z = 1.050 ± 0.112`, 95% CI `[8, 12]`, `32.0%` of seeds reaching `11–13/14`), yet fails **`100.0%` on `line_start_enrichment`** and **`97.4%` on `excess_boundary_mi`** — confirming that missing scribal mechanisms, not small search budgets, bound the family.
   - 5×200-seed ablations confirm every mechanism's contribution: removing slot rigidity collapses performance to `4.22 ± 0.42 / 14` (`z = 3.78`), section switching to `8.12 ± 1.18`, self-citation to `8.37 ± 1.23`, and repeat suppression spikes `z` to `2.34`.
4. **Bias-Corrected Blind Held-Out Audit unmasks even the `14/14` Hoax Champion with zero 95% CI overlap across 500 seeds.**
   - **Adjacent word-length lag-1 autocorrelation (`LenAC1`)**: real Voynich is **`+0.1600`** (Quire-half 95% CI **`[+0.1214, +0.1869]`**; rises to **`+0.1758`** under single-glyph EVA collapse) vs. **`[+0.0084, +0.0437]`** for the 14/14 hoax (500 seeds), **`[-0.0489, -0.0286]`** for Naibbe, and **`-0.1470` / `-0.1264`** for Italian and English.
   - **Line-initial word lengthening (`LnI/F` & `LnI/M`)**: real Voynich shows **`1.140×`** Init/Final (Quire-half 95% CI **`[1.110×, 1.171×]`**) and **`1.095×`** Init/Mid (`[1.081×, 1.134×]`) vs. **`[0.939×, 0.992×]`** for the 14/14 hoax and `0.988–1.016×` for all ciphers and natural languages.
   - *v0.5–v0.6 methodological corrections*: single-glyph EVA collapse shows `Mid/Fin = 0.999×` (`init = 4.61`, `mid = 4.15`, `fin = 4.17`), and the v0.6 physical character-width audit below shows greedy 43-char wrapping induces `Init/Fin = 1.09–1.26×` on every control via the renewal inspection paradox — whereas **`LenAC1`** and the four v0.6 blind residuals remain strictly invariant.
5. **Large-scale permutation & resampling calibration (`N = 100,000` global / `10,000` stratified / `10,000` half-samples)**:
   - Global permutations (`N = 100,000`): `excess_page_mi = 0.3251` (`z = 81.8, p = 1.0e-5`); `excess_boundary_mi = 0.1575` (`z = 342.3, p = 1.0e-5`).
   - Hierarchical nulls (`N = 10,000`): **`94.3%`** of boundary MI survives strictly **within-line** shuffling (`excess = 0.1485`, `z = 178.1, p = 1.0e-4`); across all 227 true folios, **`65.6%`** of folio MI survives within-Currier shuffling and **`53.3%`** (`0.1707 bits`, `z = 61.5, p = 1.0e-4`) survives strictly **within-section** shuffling.
   - Unbiased without-replacement half-sampling ($m=n/2$, `10,000` replicates) achieves **`0/13`** full-manuscript metrics outside their 95% CI (fixing v0.4 with-replacement duplication bias where `zipf_len_freq_corr = -0.2658` fell outside `[-0.3409, -0.2763]`).
   - Unsupervised TF-IDF + SVD separates Currier A/B folios at `97.3%` (`181/186`, JSD `0.468` bits, Jaccard `15.6%`).

## v0.7 Natural Experiments, 5 Independent Transliterations & Spectral Homophony (`voynich-bench natural`)

![v0.7 Natural Experiments and Independent Transliterations](docs/figures/voynich_v07_natural_experiments.png)

1. **Manuscript-Internal Causal Natural Experiment (`<->`/`<~>` Mid-Line Botanical Drawing Gaps, $N = 756$)**:
   - Comparing within-line adjacent word pairs straddling a botanical drawing (`<->`/`<~>`) against folio-matched unbroken pairs on the same pages (`N = 756`) causally decouples MS 408's two core adjacent-word signals:
     - **`Excess Boundary MI` collapses by `89.0%`** (`+0.2012, z=14.8` → **`+0.0221, z=1.9`**, indistinguishable from a full cross-line break `+0.0236`), while the word immediately before the drawing shortens (`4.28` chars) and the word after resets (`4.84` chars). This proves cross-word character chaining resets at **every physical visual obstacle** (line break or mid-line stem).
     - **`LenAC1` survives unscathed across drawing gaps (`+0.1113`, 95% CI `[+0.038, +0.189]`) and line breaks (`+0.1029`)**, and rises to **`+0.4409`** (`ed1_lag1 = 8.62%`) on isolated `@L0` plant/star labels — proving `LenAC1` reflects local register/block-level length clustering rather than adjacent-word mechanics.
2. **5 Independent IVTFF 2.0 Transliterations (`data/corpora/transliterations/`)**:
   - Every core deep signature replicates across **ZL3b-n** (EVA, `K=25`), **Takahashi `IT2a-n`** (EVA, `K=22`), **Currier `CD2a-n`** (native, `K=35`), **FSG `FG2a-n`** (native, `K=23`), and **Glen Claston `v101` `GC2a-n`** (case-sensitive native, `K=162`):
     - `H2 = 2.151–2.571` (even at 162 allographic glyphs!), `ResetDrop = +0.142–+0.194`, `LenAC1 = +0.151–+0.208`, `char_skip2_MI = 0.656–0.882`, `intra_word_FL|M = 0.072–0.088`, `ed1_lag5 = 3.04%–4.50%`.
3. **Distributional Homophone-Context Rank & Spectral Bipartiteness**:
   - Real 1730s **Copiale Homophonic Cipher** (`K=85`) compresses to `EffR/K = 0.177` (`eff_rank = 15.0`, `50.6%` symbols with `cos > 0.85` homophones, matching plaintext German `0.182`).
   - Voynich's effective SVD transition rank stays **invariant at `5.1–6.7`** across every alphabet from `K=20` (EVA `EffR=6.7`) to `K=52` (v101 `EffR=5.1`, where `82.7%` of glyphs are contextually redundant allographs), while exhibiting the highest spectral bipartiteness (`BipEig = 1.614–1.644`) of any tested system.

## v0.6 Methodological Frontier (`voynich-bench frontier`)

![v0.6 Methodological Frontier](docs/figures/voynich_v06_frontier.png)

1. **Physical Line-Width Fair Audit (Renewal Inspection Paradox)**:
   - Re-wrapping controls at a fixed 43-char physical right margin automatically induces `Init/Fin = 1.09–1.26×` (`Chained Grille: 1.094×`, `Latin: 1.157×`, `Italian: 1.261×`) because long words that overflow the margin wrap to the start of the next line. Thus **`Line Init/Fin` alone cannot separate MS 408 from physical-margin prose**.
   - By contrast, real handwritten European manuscripts (**CREMMA 12–16c Latin**: `Init/Fin = 0.974×, ResetDrop = -0.0625`; **Copiale 1730s German**: `Init/Fin = 0.994×, ResetDrop = -0.0451`) hyphenate/split words across margins, whereas MS 408 never splits words (`ResetDrop = +0.1666 bits`), confirming lines act as hard generative units. Crucially, **`LenAC1` is strictly invariant to line wrapping**.
2. **Alphabet-Blind Multi-Scale Residuals (Calibrated vs. `AUC_internal`)**:
   - Even if a minimal 2-rule red-team patch is added to the 14/14 Chained Grille to defeat legacy `LenAC1` (`+0.281`) and `Line Init/Fin` (`1.157×`), four alphabet-invariant residuals (all surviving EVA single-glyph collapse) still separate MS 408 at **`AUC = 0.965–1.000`** far above Voynich's odd-vs-even quire non-stationarity (`AUC_internal = 0.57–0.64`):
     - **`char_skip2_MI`** ($I(c_i; c_{i+2})$): Voynich **`0.924`** (single-glyph `0.877`) vs. 14/14 Grille `0.346` (patched `0.298`), CREMMA `0.645`, Copiale German `0.547`, Latin `0.339` (**`AUC = 1.000`**, `AUC_internal = 0.583`).
     - **`intra_word_FL_given_M`** ($I(\text{first}; \text{last} \mid \text{mid})$): Voynich **`0.082`** (Markovian core screening) vs. 14/14 Grille `0.281` (patched `0.248`), CREMMA `0.694`, Copiale German `0.712` (**`AUC = 1.000`**, `AUC_internal = 0.639`).
     - **Multi-lag quasi-repeat plateau (`ed1_lag2 / 5 / 10`)**: Voynich **`3.29% → 2.97% → 2.73%`** (single-glyph `4.46% → 3.62%`) vs. 14/14 Grille `1.36% → 1.20% → 1.25%` (**`AUC = 0.924–0.976`**); notably, CREMMA abbreviated medieval Latin reaches `3.01%` at lag 5 due to short abbreviations (`L = 4.07`), yet fails `H2` (`3.83`), `FL|M` (`0.694`), and `ResetDrop` (`-0.063`).
     - **Word burstiness (`top30_gap_CV_burst`)**: Voynich **`1.137`** (super-Poissonian) vs. 14/14 Grille `0.932` & Naibbe `0.919` (sub-Poissonian, **`AUC = 0.965`**, `AUC_internal = 0.569`).
3. **Formal Rate–Length–Ambiguity Cipher Trilemma (100% Lossless Round-Trip Verified)**:
   - Strict `decode(encode(w)) == w` ciphers prove European languages **can** reach Voynich $H_2$ (`2.03–2.12 bits`) and slot rigidity (`0.58–0.61`) losslessly, **only at `~2.0×` word-length expansion** (`L = 10.6–11.8 chars`).
   - Matching both short word length (`L = 4.6–6.5 chars`) and low $H_2$ (`1.77–2.34 bits`) requires **lossy compression** (vowel-omitted Abjad + rigid CV yields empirical ambiguity $H(\text{Plain}\mid\text{Cipher}) = 1.10\text{–}1.78$ bits/word). Meanwhile, the real 1730s **Copiale Homophonic Cipher** (74,858 raw glyphs, 135 symbols) shows `H1 = 6.051, H2 = 4.841, H3 = 3.339` — expanding rather than compressing character entropy.
4. **IVTFF Transliteration & Segmentation Fragility (`results/representation_robustness.json`)**:
   - Merging the 2,748 uncertain comma spaces (8.4% of spaces) shifts `word_len_skew` from `+0.0282` to `+0.4062` (**`1.51×` v2 tolerance — fragile**) and collapses `line_mid_final_len_ratio` to `1.0075×` (`0.9940×` under single-glyph collapse). All other core invariants (`LenAC1`, `bmi_line_reset_drop`, `char_skip2_MI`, `ed1_lag2..10`, `h2_cond`, `excess_page_mi`) remain rock-solid across all 5 representations.

## Blind held-out forensic audit (`voynich-bench audit`)

None of the 5 metrics below were used when designing or tuning any model. *v0.5 correction*: Within-Line and Cross-Line BMI report finite-sample bias-corrected **Excess MI** (`n_shuffles = 1,000`), removing v0.4 plug-in sample-size artifacts where natural languages showed `<1×` reset ratios (legacy plug-in keys remain in `results/heldout_audit.json` for backward compatibility).

| System | v2 Score | Excess In-Line BMI | Excess Cross-Line BMI | Reset Drop (Δ bits) | Word Bigram MI (`1k shuf`) | Len Lag-1 AC | Line Init/Fin (Init/Mid) | Hapax % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (Real)** | **REF** | **+0.1874** | **+0.0209** | **+0.1666** | **0.181** | **+0.1600** | **1.140× (1.095×)** | **69.3%** |
| **Chained Markov-Slot Grille** | **14/14** | +0.1913 | +0.0102 | +0.1812 | 0.187 | **+0.0133** | **0.961× (0.965×)** | 62.6% |
| Morph Shorthand (Finnish) | 8/14 | +0.2207 | +0.0018 | +0.2189 | 0.377 | +0.0783 | 0.997× (0.997×) | 56.6% |
| Morph Shorthand (Latin) | 7/14 | +0.2219 | -0.0016 | +0.2235 | 0.098 | +0.0002 | 0.998× (1.000×) | 62.0% |
| Naibbe Cipher (Italian) | 7/14 | +0.0032 | +0.0050 | -0.0018 | 0.099 | -0.0370 | 0.992× (0.997×) | 32.6% |
| Latin (Caesar + Virgil) | 3/14 | +0.0386 | +0.0384 | +0.0003 | 0.198 | +0.0074 | 0.988× (0.990×) | 61.9% |
| Italian (*Divina Commedia*) | 3/14 | +0.0863 | +0.0948 | -0.0085 | 0.376 | -0.1470 | 0.991× (0.994×) | 61.9% |
| Finnish (*Kalevala*) | 4/14 | +0.0376 | +0.0270 | +0.0105 | 0.618 | +0.0598 | 1.000× (1.001×) | 63.8% |
| English (*Culpeper Herbal*) | 2/14 | +0.0982 | +0.0733 | +0.0249 | 0.935 | -0.1264 | 1.016× (1.001×) | 43.7% |
| Mandarin Pinyin (Words) | 4/14 | +0.0102 | +0.0073 | +0.0028 | 0.342 | +0.0373 | 1.005× (1.002×) | 67.8% |

![voynich-bench Master Results](docs/figures/voynich_impossibility_frontier.png)

## Full v2 leaderboard (19 systems x 14 constraints)

| System | Category | v2 Pass | v1 | Z-Dist | H2 | H3 | Zipf | Heaps | Skew | Rigid | ExRep% | QRep% | LnStr | LnEnd | PgMI | BndMI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (`ZL3b-n`)** | **Reference** | **REF** | **REF** | **0.00** | **2.15** | **1.89** | **-1.08** | **0.76** | **0.03** | **0.58** | **0.81** | **3.67** | **14.82×** | **19.86×** | **0.324** | **0.1574** |
| **Chained Markov Grille** | Hoax | **14/14** | **10/10** | **0.47** | 2.39 | 2.08 | -1.08 | 0.70 | 0.07 | 0.62 | 0.59 | 2.63 | 32.59× | 9.44× | 0.295 | 0.1594 |
| **Evolved 5-Mech Hybrid** | Adversarial | **9/14** (`9.98±1.08` / 1k seeds) | 9/10 | 1.07 (`1.05` mean) | 2.21 | 1.61 | -1.11 | 0.76 | 0.42 | 0.66 | 0.99 | 4.49 | 1.17× | 73.92× | 0.421 | 0.0533 |
| **Morph Shorthand (Finnish)** | Cipher | **8/14** | 5/10 | 1.06 | 2.62 | 2.30 | -0.75 | 0.69 | 0.03 | 0.65 | 0.50 | 0.99 | 2.48× | 4.16× | 0.282 | 0.1831 |
| **Morph Shorthand (Latin)** | Cipher | **7/14** | 4/10 | 1.29 | 2.69 | 2.35 | -0.79 | 0.80 | 0.18 | 0.64 | 0.08 | 0.35 | 2.44× | 4.57× | 0.087 | 0.1810 |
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

# Run the v0.7.0 zero-GPU natural experiments, 5 independent transliterations & homophone-rank audit
voynich-bench natural --corpora-dir data/corpora --output results/natural_experiments.json
python3 scripts/run_v07_audit.py

# Run the v0.6.0 methodological frontier audits (representations, blind residuals, historical controls, cipher Pareto)
voynich-bench frontier --corpora-dir data/corpora --output-dir results --workers 8
python3 scripts/run_v06_audit.py --workers 8

# Run the full v0.5.0 large-scale Monte Carlo audit locally with deterministic multi-core checkpoints
python3 scripts/run_v05_audit.py --workers 8 --resume

# Run the blind held-out forensic audit with multi-seed checks and 1,000 word-bigram shuffles
voynich-bench audit --output results/heldout_audit.json --seeds 2000 --shuffles 1000 --gen-seeds 500 --workers 8

# Run Currier A/B and Davis (2020) Scribes 1-5 stratification
voynich-bench stratify --output results/stratification_results.json

# Run empirical calibration (quire jackknife, unbiased half-sampling, 100k global + 10k stratified permutations)
voynich-bench calibrate --output-dir results --bootstrap 10000 --subsamples 10000 --permutations 100000 --stratified-perms 10000 --workers 8

# Evaluate your own candidate text (--suite v2 or --suite v1)
voynich-bench eval path/to/your_candidate.txt

# Run multi-restart CRN red-team evolution and 6-variant x 500-seed Naibbe stress test
python3 -m voynich_bench.optimizer --workers 8 --restarts 12 --generations 25 --pop-size 20 --eval-seeds 1000 --ablation-seeds 200 --naibbe-seeds 500

# Regenerate all four figures and interactive GitHub Pages leaderboard (docs/index.html)
python3 scripts/generate_figures.py
python3 scripts/build_leaderboard_html.py

# Run all 29 unit tests (incl. drawing-gap causal audit, 5 independent IVTFF transliterations, homophone rank, lossless decoding, and parallel determinism)
python3 -m unittest discover -s tests -v
```

## References and attribution

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for verified citations and traceability mappings.

- **Code**: MIT License ([`LICENSE`](LICENSE)).
- **Naibbe cipher tables and rules**: adapted from Michael A. Greshko (2025), [`greshko/naibbe-cipher`](https://github.com/greshko/naibbe-cipher) (MIT License; DOI: `10.1080/01611194.2025.2566408`).
- **Voynich transliterations (`data/corpora/voynich_ZL3b-n.txt`, `data/corpora/transliterations/`)**: Zandbergen-Landini (`ZL3b-n.txt`), Takeshi Takahashi (`IT2a-n.txt`), Currier-D'Imperio (`CD2a-n.txt`), Glen Claston v101 (`GC2a-n.txt`), and First Study Group (`FG2a-n.txt`) IVTFF 2.0 files via [voynich.nu](https://www.voynich.nu/).
- **Historical manuscript controls**:
  - **CREMMA Medii Aevi** (`data/corpora/medieval_latin_cremma.txt`): 21 medieval abbreviated Latin parchment manuscripts (12th–16th c., CC-BY-4.0, Pinche et al. / École nationale des chartes, [`HTR-United/CREMMA-Medieval-LAT`](https://github.com/HTR-United/CREMMA-Medieval-LAT)).
  - **Copiale Cipher & German plaintext** (`data/corpora/copiale_cipher.txt`, `data/corpora/copiale_plain_de.txt`): 1730s 105-page homophonic cipher and decipherment credited to Kevin Knight, Beáta Megyesi, and Christiane Schaefer (2011, Stockholm University).
- **Natural-language control corpora**: derived from Project Gutenberg public-domain editions ([`data/corpora/corpus_manifest.json`](data/corpora/corpus_manifest.json)).
