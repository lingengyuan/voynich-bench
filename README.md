# voynich-bench

Reproducible, alphabet-agnostic forensic benchmark for evaluating Voynich Manuscript decipherment, linguistic, and hoax hypotheses against 10 structural constraints.

Interactive leaderboard: https://lingengyuan.github.io/voynich-bench/

![voynich-bench Master Results](docs/figures/voynich_impossibility_frontier.png)

## Why `voynich-bench`

Published Voynich hypotheses often validate against two or three favorable statistics (such as Zipf's law or low conditional entropy $H_2$) while omitting constraints that falsify them.

`voynich-bench` scores every candidate text on the exact same 10 constraints computed on the Zandbergen-Landini IVTFF EVA transliteration (`data/corpora/voynich_ZL3b-n.txt`, 38,982 tokens across 227 folios after splitting IVTFF drawing gaps `<->` and `<~>`):

- **Alphabet-agnostic**: runs on any space-delimited Unicode or ASCII text without assuming EVA letter identities.
- **Deterministic**: all corpora, synthetic generators, shuffle nulls, and evolutionary runs are seeded (`seed=42`).
- **Adversarial stress-test**: includes an 8-parameter evolutionary optimizer and 4-way ablation suite to measure the minimum generative mechanisms needed to pass the benchmark.

## Key findings (14 systems benchmarked)

1. **No classical hypothesis passes more than 4/10 tests.** Across 5 natural-language controls (Latin, Italian, English Herbal, Finnish, Mandarin Pinyin), 4 historical ciphers (strict 1-to-1 Monoalphabetic, Vigenère, simplified Naibbe-style slot cipher, Word-Level Nomenclature), and 3 hoax generators (Single Cardan Grille, 5-Section Cardan Grille, Timm-style Self-Citation), the top classical score is **4/10** (tied between Mandarin Pinyin and the Naibbe-style slot cipher).
2. **The $H_2$ vs. cross-page topicality trade-off**:
   - Sub-word slot ciphers and single Cardan grilles reproduce Voynich's low conditional entropy ($H_2$ 2.02–2.29 vs. 2.15 bits) and slot rigidity (0.62–0.66 vs. 0.58), but collapse cross-page topicality (`Excess MI` 0.022–0.045 vs. 0.324 bits).
   - Natural European languages and whole-word codebooks preserve vocabulary growth and topicality, but miss low $H_2$, slot rigidity, and strong line-end enrichment (19.86× for EVA `'g'`, 14.27× for `'m'`).
   - **Mandarin Pinyin** (*Dream of the Red Chamber*) passes $H_2$, $H_3$, slot rigidity, and topicality (4/10), but collapses on Heaps' $\beta$ (`0.11` vs. `0.76`) because it is represented as toneless syllables drawn from a closed ~388-syllable pool.
3. **Adversarial evolution and ablation**:
   - Searching an 8-parameter generator reaches **9/10** (`z_distance = 4.97`), converging on `n_sections = 2` (mirroring Currier A/B), rigid slot grammar (`slot_rigidity_p = 0.91`), local copy-mutate self-citation (`copy_prob = 0.06`, `mutate_prob = 0.67`), and an explicit line-end glyph rule (`line_end_m_prob = 0.20`).
   - It still fails immediate exact repetition (`8.62%` vs. `0.81%`), driving its high `z_distance` (`4.97`).
   - Removing any single mechanism drops survival: no line-end rule (`7/10`), no self-citation (`7/10`), no section switching (`6/10`), and no slot rigidity (`4/10`).

## Leaderboard

| System | Category | Pass | Z-Dist | H2 | H3 | Zipf | Heaps β | LenCV | Rigid | ExRep% | QRep% | LineEnr | ExMI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich MS (`ZL3b-n`)** | **Reference** | **REF** | **0.00** | **2.15** | **1.89** | **-1.08** | **0.76** | **0.37** | **0.58** | **0.81** | **3.67** | **19.86×** | **0.324** |
| **Evolved 4-Mech Hybrid** | Adversarial | **9/10** | 4.97 | 2.37 | 1.65 | -1.12 | 0.84 | 0.34 | 0.58 | 8.62 | 3.39 | 23.71× | 0.414 |
| Mandarin Pinyin | Natural | **4/10** | 2.11 | 2.27 | 1.93 | -1.64 | 0.11 | 0.29 | 0.56 | 1.32 | 5.17 | 1.07× | 0.187 |
| Naibbe-style Slot Cipher | Cipher | **4/10** | 2.17 | 2.02 | 1.65 | -1.62 | 0.15 | 0.24 | 0.62 | 0.24 | 3.94 | 1.20× | 0.022 |
| Word Nomenclature | Cipher | **3/10** | **1.41** | 2.56 | 2.19 | -0.78 | 0.83 | 0.29 | 0.64 | 0.01 | 1.06 | 1.09× | 0.120 |
| Finnish (*Kalevala*) | Natural | **3/10** | 2.17 | 3.20 | 2.77 | -0.71 | 0.77 | 0.40 | 0.38 | 0.20 | 0.24 | 1.26× | 0.357 |
| Cardan Grille (Single) | Hoax | **3/10** | 2.44 | 2.29 | 1.98 | -0.60 | 0.18 | 0.25 | 0.66 | 2.66 | 7.28 | 1.24× | 0.045 |
| Italian (*Divina Commedia*) | Natural | **2/10** | 2.23 | 3.09 | 2.63 | -1.03 | 0.72 | 0.54 | 0.26 | 0.05 | 1.49 | 1.03× | 0.055 |
| Latin (Caesar + Virgil) | Natural | **2/10** | 2.46 | 3.35 | 2.80 | -0.78 | 0.83 | 0.44 | 0.31 | 0.01 | 0.20 | 1.16× | 0.120 |
| Monoalphabetic Cipher | Cipher | **2/10** | 2.46 | 3.35 | 2.80 | -0.78 | 0.83 | 0.44 | 0.31 | 0.01 | 0.20 | 1.18× | 0.120 |
| Self-Citation Hoax (Timm) | Hoax | **2/10** | 3.23 | 3.38 | 3.14 | -0.38 | 0.94 | 0.37 | 0.43 | 2.70 | 10.41 | 1.16× | 0.429 |
| Cardan Grille (5-Section) | Hoax | **2/10** | 3.74 | 2.08 | 1.64 | -1.31 | 0.39 | 0.26 | 0.66 | 5.87 | 6.64 | 1.17× | 0.809 |
| English (*Culpeper Herbal*) | Natural | **1/10** | 2.28 | 3.24 | 2.50 | -1.05 | 0.51 | 0.49 | 0.25 | 0.03 | 1.06 | 1.17× | 0.158 |
| Vigenère Cipher | Cipher | **1/10** | 3.91 | 4.27 | 3.57 | -0.68 | 0.88 | 0.44 | 0.23 | 0.01 | 0.11 | 1.18× | 0.024 |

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

- **Line-end enrichment**: `line_end_enrichment` takes the maximum enrichment ratio over any final character occurring at least 50 times at line ends. On `voynich_ZL3b-n.txt`, EVA `'g'` reaches `19.86×` (108 line-end vs. 34 interior) and `'m'` reaches `14.27×` (717 vs. 314). Plain-text natural controls are line-wrapped at fixed widths and therefore lack scribal line-boundary effects.
- **Topicality window**: `excess_page_mi` evaluates the first 20,000 tokens split into 50 equal chunks so candidate corpora of varying length share a uniform window.
- **Control corpus preprocessing**: `mandarin_pinyin.txt` uses toneless space-separated syllables rather than segmented multi-syllable words; `finnish.txt` is ASCII-folded (`ä/ö` to `a/o`); `english_herbal.txt` starts with Culpeper's index and splits apostrophes.
- **Cipher simplifications**: `naibbe_slot_cipher` is a simplified 2-homophone bigram/unigram slot model (~695 types), not a full reproduction of Greshko's 6-table card-driven Naibbe cipher (~4,500+ types).
- **Evolutionary search**: `optimizer.py` runs on a single fixed seed (`seed=42`) and tests whether an interpretable 8-knob mechanism can reach the target region; its high `z_distance` (`4.97`) reflects over-generation of exact adjacent repeats (`8.62%`).

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Run the full benchmark across bundled corpora and all 7 generators
voynich-bench run --corpora-dir data/corpora --output results/benchmark_results.json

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
├── pyproject.toml                  # Package metadata and CLI entrypoint
├── src/voynich_bench/
│   ├── parser.py                   # IVTFF 2.0 and plain-text corpus parsers
│   ├── metrics.py                  # 12 forensic metrics and 10-test scoring engine
│   ├── generators.py               # 7 cipher and hoax contenders
│   ├── optimizer.py                # Adversarial evolutionary search and ablation suite
│   └── cli.py                      # `voynich-bench run` and `voynich-bench eval`
├── data/corpora/                   # Voynich ZL3b-n and 5 matched public-domain controls
├── results/                        # Reproducible JSON outputs (benchmark and evolution)
├── scripts/                        # Figure and interactive leaderboard builders
├── docs/
│   ├── index.html                  # Standalone GitHub Pages interactive leaderboard
│   ├── REFERENCES.md               # Bibliography and metric traceability
│   └── figures/                    # Master summary PNG figure
└── tests/                          # Unit tests for parser, metrics, generators, and CLI
```

## Contributing a contender

1. Generate a ~39,000-word space-delimited text file preserving realistic line breaks (~8–10 words per line).
2. Run `voynich-bench eval your_file.txt --json`.
3. Open a PR adding your generator to `src/voynich_bench/generators.py` with a deterministic seed.

## References and data attribution

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for verified citations to Currier (1976), Bennett (1976), Landini (2001), Rugg (2004), Montemurro & Zanette (2013), Timm & Schinner (2020), Davis (2020), Bowern & Lindemann (2021), and Greshko (2025/2026).

- **Code**: MIT License. See [`LICENSE`](LICENSE).
- **Voynich transliteration (`data/corpora/voynich_ZL3b-n.txt`)**: Zandbergen-Landini IVTFF transliteration (`ZL3b-n.txt`), credited to René Zandbergen and Gabriel Landini via [voynich.nu](https://www.voynich.nu/).
- **Natural-language control corpora**: derived from Project Gutenberg public-domain editions (see [`data/corpora/corpus_manifest.json`](data/corpora/corpus_manifest.json)).
