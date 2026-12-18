# voynich-bench

Reproducible, alphabet-agnostic forensic benchmark for evaluating Voynich Manuscript decipherment, linguistic, and hoax hypotheses against 10 structural constraints, plus Currier A/B and Davis (2020) Scribes 1–5 stratification.

Interactive leaderboard: https://lingengyuan.github.io/voynich-bench/

![voynich-bench Master Results](docs/figures/voynich_impossibility_frontier.png)

## Why `voynich-bench`

Published Voynich hypotheses often validate against two or three favorable statistics (such as Zipf's law or low conditional entropy $H_2$) while omitting constraints that falsify them.

`voynich-bench` scores every candidate text on the exact same 10 constraints computed on the Zandbergen-Landini IVTFF EVA transliteration (`data/corpora/voynich_ZL3b-n.txt`, 38,982 tokens across 227 folios after splitting IVTFF drawing gaps `<->` and `<~>`):

- **Alphabet-agnostic**: runs on any space-delimited Unicode or ASCII text without assuming EVA letter identities.
- **Deterministic**: all corpora, synthetic generators, shuffle nulls, and evolutionary runs are seeded (`seed=42`).
- **Faithful cipher and hoax baselines**: includes Greshko's (2025/2026) official 6-table, 78-card Naibbe cipher on both Latin and Italian, Rugg's single- and multi-section Cardan grilles, Timm's self-citation model, and an 8-parameter adversarial evolutionary optimizer.
- **Manuscript stratification**: quantifies Currier A/B dialect divergence and Davis (2020) Scribes 1–5 directly from IVTFF `$L` and `$H` metadata.

## Key findings (16 systems benchmarked)

1. **The official 6-table Naibbe cipher breaks the 4/10 ceiling, reaching 5/10 with the lowest overall `z_distance` (`1.37` Italian, `1.38` Latin).** Encrypting Latin and Dante's Italian with Greshko's official 6 substitution tables and 78-card deck produces 5,704–5,922 unique word types and matches Voynich on $H_2$ (`2.11–2.12` vs. `2.15`), $H_3$ (`1.81–1.83` vs. `1.89`), Zipf slope (`-0.91`), word-length CV (`0.30–0.32`), and exact slot rigidity (`0.58`). Yet it still fails 5 constraints, most decisively **cross-page topicality (`Excess MI` drops to `-0.001–0.005` vs. Voynich `0.324` bits)** because unigram/bigram respacing and card-driven homophony erase document-level word identity.
2. **Mandarin Pinyin exposes a Syllable–Word Dilemma**:
   - **Syllable-delimited Pinyin** (*Dream of the Red Chamber*, ~388 syllables) passes $H_2$ (`2.27`), $H_3$ (`1.93`), slot rigidity (`0.56`), and topicality (`0.187`) for `4/10`, but collapses on Heaps' $\beta$ (`0.11` vs. `0.76`).
   - **Word-segmented Pinyin** (same text segmented with `jieba`, 9,416 types) recovers Zipf (`-1.01`), Heaps' $\beta$ (`0.70`), and `ExRep` (`0.34%`) with the lowest natural-language `z_distance` (`1.49`), yet joining multi-syllable words breaks low $H_2$ (`2.75`) and slot rigidity (`0.40`), scoring `3/10`.
   - Voynichese combines single-syllable-level $H_2$ and positional rigidity with open-vocabulary Heaps growth.
3. **Currier A/B and Davis (2020) Scribes 1–5 stratification**:
   - Unsupervised TF-IDF + SVD (`PC1` sign) separates Currier A and B folios ($\ge 60$ tokens) at **97.3% accuracy (`181/186`)** with Jensen-Shannon divergence **`0.468 bits`** and only **`15.6%` vocabulary Jaccard overlap**.
   - Currier B is more structurally extreme than Currier A ($H_2$ `2.02` vs. `2.17`, slot rigidity `0.61` vs. `0.56`, line-end enrichment `30.17×` vs. `20.81×`). Across Scribes 1–5, Scribe 2 hits the lowest $H_2$ (`1.96`), Scribe 3 peaks in line-end enrichment (`31.28×`), and Scribe 4 (astronomical/zodiac folios) shows the highest $H_2$ (`2.27`) and lowest rigidity (`0.53`).
4. **Adversarial evolution and ablation**:
   - Searching an 8-parameter generator reaches **9/10** (`z_distance = 4.97`), converging on `n_sections = 2` (mirroring Currier A/B), rigid slot grammar (`0.91`), local copy-mutate self-citation (`copy=0.06`, `mutate=0.67`), and an explicit line-end glyph rule (`0.20`), while still failing immediate exact repetition (`8.62%` vs. `0.81%`).
   - Removing any single mechanism drops survival: no line-end rule (`7/10`), no self-citation (`7/10`), no section switching (`6/10`), and no slot rigidity (`4/10`).

## Leaderboard

| System | Category | Pass | Z-Dist | H2 | H3 | Zipf | Heaps β | LenCV | Rigid | ExRep% | QRep% | LineEnr | ExMI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (`ZL3b-n`)** | **Reference** | **REF** | **0.00** | **2.15** | **1.89** | **-1.08** | **0.76** | **0.37** | **0.58** | **0.81** | **3.67** | **19.86×** | **0.324** |
| **Evolved 4-Mech Hybrid** | Adversarial | **9/10** | 4.97 | 2.37 | 1.65 | -1.12 | 0.84 | 0.34 | 0.58 | 8.62 | 3.39 | 23.71× | 0.414 |
| **Naibbe Cipher (Italian)** | Cipher | **5/10** | **1.37** | 2.12 | 1.83 | -0.91 | 0.57 | 0.32 | 0.58 | 0.15 | 1.17 | 1.07× | 0.005 |
| **Naibbe Cipher (Latin)** | Cipher | **5/10** | 1.38 | 2.11 | 1.81 | -0.91 | 0.57 | 0.30 | 0.58 | 0.13 | 1.08 | 1.15× | -0.001 |
| Mandarin Pinyin (Syllables) | Natural | **4/10** | 2.11 | 2.27 | 1.93 | -1.64 | 0.11 | 0.29 | 0.56 | 1.32 | 5.17 | 1.07× | 0.187 |
| Word Nomenclature | Cipher | **3/10** | 1.41 | 2.56 | 2.19 | -0.78 | 0.83 | 0.29 | 0.64 | 0.01 | 1.06 | 1.09× | 0.120 |
| Mandarin Pinyin (Words) | Natural | **3/10** | 1.49 | 2.75 | 2.33 | -1.01 | 0.70 | 0.49 | 0.40 | 0.34 | 1.17 | 1.08× | 0.186 |
| Finnish (*Kalevala*) | Natural | **3/10** | 2.30 | 3.31 | 2.82 | -0.71 | 0.77 | 0.39 | 0.39 | 0.20 | 0.21 | 1.15× | 0.375 |
| Cardan Grille (Single) | Hoax | **3/10** | 2.44 | 2.29 | 1.98 | -0.60 | 0.18 | 0.25 | 0.66 | 2.66 | 7.28 | 1.24× | 0.045 |
| Italian (*Divina Commedia*) | Natural | **2/10** | 2.23 | 3.09 | 2.63 | -1.03 | 0.72 | 0.54 | 0.26 | 0.05 | 1.49 | 1.03× | 0.055 |
| Latin (Caesar + Virgil) | Natural | **2/10** | 2.46 | 3.35 | 2.80 | -0.78 | 0.83 | 0.44 | 0.31 | 0.01 | 0.20 | 1.16× | 0.120 |
| Monoalphabetic Cipher | Cipher | **2/10** | 2.46 | 3.35 | 2.80 | -0.78 | 0.83 | 0.44 | 0.31 | 0.01 | 0.20 | 1.18× | 0.120 |
| Self-Citation Hoax (Timm) | Hoax | **2/10** | 3.23 | 3.38 | 3.14 | -0.38 | 0.94 | 0.37 | 0.43 | 2.70 | 10.41 | 1.16× | 0.429 |
| Cardan Grille (5-Section) | Hoax | **2/10** | 3.74 | 2.08 | 1.64 | -1.31 | 0.39 | 0.26 | 0.66 | 5.87 | 6.64 | 1.17× | 0.809 |
| English (*Culpeper Herbal*) | Natural | **1/10** | 2.27 | 3.23 | 2.48 | -1.07 | 0.52 | 0.48 | 0.25 | 0.03 | 1.07 | 1.27× | 0.104 |
| Vigenère Cipher | Cipher | **1/10** | 3.91 | 4.27 | 3.57 | -0.68 | 0.88 | 0.44 | 0.23 | 0.01 | 0.11 | 1.18× | 0.024 |

## Manuscript stratification (`voynich-bench stratify`)

| Stratum | Folios | Tokens | Types | Currier Mix | H2 | H3 | Zipf | Rigid | ExRep% | LineEnr | ExMI |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Currier A** | 114 | 11,607 | 3,418 | 100% A | 2.17 | 1.90 | -1.00 | 0.56 | 0.85 | 20.81× | 0.167 |
| **Currier B** | 83 | 24,060 | 5,068 | 100% B | 2.02 | 1.75 | -1.12 | 0.61 | 0.84 | 30.17× | 0.226 |
| **Scribe 1** | 113 | 11,036 | 3,341 | A:112, ?:1 | 2.16 | 1.90 | -1.00 | 0.56 | 0.88 | 20.12× | 0.161 |
| **Scribe 2** | 46 | 11,171 | 2,756 | B:46 | 1.96 | 1.68 | -1.19 | 0.61 | 0.94 | 26.21× | 0.217 |
| **Scribe 3** | 33 | 11,766 | 2,980 | B:28, ?:3, A:2 | 2.03 | 1.76 | -1.02 | 0.61 | 0.71 | 31.28× | 0.159 |
| **Scribe 4** | 27 | 3,622 | 1,622 | ?:26, B:1 | 2.27 | 1.99 | -0.82 | 0.53 | 0.55 | 6.18× | 0.078 |
| **Scribe 5** | 7 | 926 | 472 | B:7 | 2.15 | 1.75 | -0.53 | 0.57 | 0.76 | 0.65× | 0.074 |

## Core tolerances (`CORE_TOLERANCES`)

All 10 scored constraints are defined in [`src/voynich_bench/metrics.py`](src/voynich_bench/metrics.py). `z_distance` is the root-mean-square of per-test normalized distances.

| Metric key | Description | Pass rule |
| :--- | :--- | :--- |
| `h2_cond` | Second-order conditional character entropy $H(X_t \mid X_{t-1})$ with spaces | `±0.25` bits |
| `h3_cond` | Third-order conditional character entropy $H(X_t \mid X_{t-1}, X_{t-2})$ with spaces | `±0.25` bits |
| `zipf_alpha` | Log-log Zipf rank-frequency slope (ranks 10..1000) | `±0.20` |
| `heaps_beta` | Heaps' law vocabulary growth exponent (20 checkpoints) | `±0.12` |
| `word_len_cv` | Word-length coefficient of variation ($\sigma / \mu$) | `±0.10` |
| `pos_rigidity` | Positional character rigidity $1 - \bar{H}_{\text{pos}} / \log_2 3$ | `±0.10` |
| `adj_exact_rep_pct` | Adjacent identical token pairs (%) | `±0.50` pp |
| `adj_quasi_rep_pct` | Adjacent edit-distance-1 token pairs (%) | `±1.50` pp |
| `line_end_enrichment` | Max line-final vs. line-interior final-char ratio (`count >= 50`) | `>=3.0` (one-sided) |
| `excess_page_mi` | Cross-page mutual information minus 5-shuffle null (first 20k tokens, 50 pages) | `±0.12` bits |

## Methodological caveats

- **Line-end enrichment**: `line_end_enrichment` takes the maximum enrichment ratio over any final character occurring at least 50 times at line ends. On `voynich_ZL3b-n.txt`, EVA `'g'` reaches `19.86×` (108 line-end vs. 34 interior) and `'m'` reaches `14.27×` (717 vs. 314). Plain-text natural controls are wrapped at fixed line widths and therefore lack scribal line-boundary effects.
- **Topicality window**: `excess_page_mi` evaluates the first 20,000 tokens split into 50 equal chunks so candidate corpora of varying length share a uniform window.
- **Evolutionary search**: `optimizer.py` runs on a single fixed seed (`seed=42`); its high `z_distance` (`4.97`) reflects over-generation of exact adjacent repeats (`8.62%`).

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Run the full benchmark across bundled corpora and all 8 generators
voynich-bench run --corpora-dir data/corpora --output results/benchmark_results.json

# Run Currier A/B and Davis (2020) Scribes 1-5 stratification
voynich-bench stratify --output results/stratification_results.json

# Evaluate and score your own candidate text (auto-detects data/corpora/voynich_ZL3b-n.txt)
voynich-bench eval path/to/your_candidate.txt

# Raw metrics only (without scoring against Voynich)
voynich-bench eval path/to/your_candidate.txt --no-score --json

# Run the adversarial evolutionary optimizer and ablation suite
python3 -m voynich_bench.optimizer

# Regenerate the master figure and GitHub Pages leaderboard (docs/index.html)
python3 scripts/generate_figures.py
python3 scripts/build_leaderboard_html.py

# Run unit tests
python3 -m unittest discover -s tests -v
```

## Repository structure

```text
voynich-bench/
├── pyproject.toml                  # Package metadata, package-data, and CLI entrypoint
├── .github/workflows/ci.yml        # Automated unittest CI (Python 3.10 and 3.12)
├── src/voynich_bench/
│   ├── data/naibbe_tables.csv      # Official 6-table Naibbe glyph mappings (Greshko 2025)
│   ├── parser.py                   # IVTFF 2.0 and plain-text corpus parsers
│   ├── metrics.py                  # 12 forensic metrics and 10-test scoring engine
│   ├── generators.py               # 8 cipher and hoax contenders (incl. Naibbe Latin/Italian)
│   ├── stratification.py           # Currier A/B and Davis (2020) Scribes 1-5 analysis
│   ├── optimizer.py                # Adversarial evolutionary search and ablation suite
│   └── cli.py                      # `voynich-bench run`, `eval`, and `stratify`
├── data/corpora/                   # Voynich ZL3b-n and 6 matched public-domain controls
├── results/                        # Reproducible JSON outputs (benchmark, evolution, stratification)
├── scripts/                        # Figure and interactive leaderboard builders
├── docs/
│   ├── index.html                  # Standalone GitHub Pages interactive leaderboard
│   ├── REFERENCES.md               # Bibliography and metric traceability
│   └── figures/                    # Master summary PNG figure
└── tests/                          # Unit tests for parser, metrics, generators, stratification, CLI
```

## Contributing a contender

1. Generate a ~39,000-word space-delimited text file preserving realistic line breaks (~8–10 words per line).
2. Run `voynich-bench eval your_file.txt --json`.
3. Open a PR adding your generator to `src/voynich_bench/generators.py` with a deterministic seed.

## References and data attribution

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for verified citations to Currier (1976), Bennett (1976), Landini (2001), Rugg (2004), Montemurro & Zanette (2013), Timm & Schinner (2020), Davis (2020), Bowern & Lindemann (2021), and Greshko (2025/2026).

- **Code**: MIT License. See [`LICENSE`](LICENSE).
- **Naibbe cipher tables and rules (`src/voynich_bench/data/naibbe_tables.csv`, `gen_naibbe_cipher`)**: adapted from Michael A. Greshko (2025), [`greshko/naibbe-cipher`](https://github.com/greshko/naibbe-cipher) (MIT License; DOI: `10.1080/01611194.2025.2566408`).
- **Voynich transliteration (`data/corpora/voynich_ZL3b-n.txt`)**: Zandbergen-Landini IVTFF transliteration (`ZL3b-n.txt`), credited to René Zandbergen and Gabriel Landini via [voynich.nu](https://www.voynich.nu/).
- **Natural-language control corpora**: derived from Project Gutenberg public-domain editions (see [`data/corpora/corpus_manifest.json`](data/corpora/corpus_manifest.json)).
