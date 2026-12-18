# References and Methodology Mapping

This document provides verified bibliographic citations, core empirical findings, and accurate mappings between foundational Voynich studies and what `voynich-bench` v0.1 actually implements.

## Benchmark traceability matrix

| Reference | Primary domain | Core verified finding | Implemented in `voynich-bench` v0.1 | Planned / out of scope in v0.1 |
| :--- | :--- | :--- | :--- | :--- |
| Currier (1976) | Dialect stratification and positional anomalies | Two statistically distinct "languages" (Currier A/B), strong line-boundary constraints, and consecutive word repeats | `line_end_enrichment`, `pos_rigidity`, `adj_exact_rep_pct`; `parser.py` extracts `$L` folio metadata | Automated Currier A/B split divergence scoring; line-initial bias |
| Bennett (1976) | Information theory ($h_2$) | Second-order conditional character entropy ($h_2$) of Voynichese is far lower than European natural languages | `h1_char`, `h2_cond`, `h3_cond` | Alternative non-EVA transliteration runs |
| Landini (2001) | Spectral analysis and Zipf's law | Voynichese obeys Zipf's law and exhibits language-like long-range structure distinct from random text | `zipf_alpha`, `word_len_mean`, `word_len_cv` | Spectral / power-spectrum correlation metrics |
| Rugg (2004) | Cardan grille hoax | A 16th-century-plausible Cardan grille over syllable tables rapidly produces Voynich-like morphology and low $h_2$ | `cardan_grille_single` and `cardan_grille_multisection` contenders | Historical physical grille layout variants |
| Montemurro & Zanette (2013) | Macro-scale information theory | Informative keywords cluster within thematic manuscript sections relative to shuffled baselines | `excess_page_mi` (50 equal chunks over first 20k tokens minus 5-shuffle null) | Keyword co-occurrence network extraction |
| Timm & Schinner (2020) | Self-citation hoax | Tool-free copy-and-modify generation reproduces Zipf's laws, binomial-like word lengths, and local self-similarity | `self_citation_hoax` contender; `adj_quasi_rep_pct` | Full edit-distance decay curve across longer lags |
| Davis (2020) | Digital paleography | Identified five scribal hands (Scribes 1–5) across 18 quires aligning with Currier A/B distributions | `parser.py` parses `$H` (hand) and `$Q` (quire) folio metadata | Scribe- and quire-stratified benchmark scoring |
| Bowern & Lindemann (2021) | Cross-linguistic typology | Voynichese $h_2$ falls below ~250 natural languages across writing systems and persists across transliterations | 5 matched natural-language control corpora (Latin, Italian, English, Finnish, Mandarin Pinyin) | Broad 250-language calibration; transcription-sensitivity ablations |
| Greshko (2025/2026) | Verbose homophonic substitution cipher | Hand-executable card-driven Naibbe cipher encrypts Latin and Italian into Voynich-like $h_2$ and word grammar | `naibbe_slot_cipher` (simplified 2-homophone bigram/unigram slot model on Latin) | Full 6-table card/dice Naibbe implementation on Latin and Italian |

---

## Foundational papers

### 1. Currier (1976)

- **Citation**: Currier, Prescott H. (1976). *Papers on the Voynich Manuscript*. In M. E. D'Imperio (Ed.), *New Research on the Voynich Manuscript: Proceedings of a Seminar* (Washington, D.C., 30 November 1976). Transcribed and edited by Jacques Guy and Jim Reeds (January 1992).
- **Verified findings**:
  - Identified two statistically distinguishable dialects (Currier A and Currier B) across folios based on character, bigram, and high-frequency word distributions.
  - Documented strong positional constraints at paragraph starts, line starts, and line ends, along with unusual consecutive full-word repetitions.
  - Proposed multiple scribal hands working on different sections of the codex.
- **Mapping to `voynich-bench` v0.1**: directly grounds `pos_rigidity`, `line_end_enrichment`, and `adj_exact_rep_pct`. `parse_voynich_ivtff` extracts `$L` metadata and paragraph-start lines for downstream stratification.

### 2. Bennett (1976)

- **Citation**: Bennett, William Ralph, Jr. (1976). *Scientific and Engineering Problem-Solving with the Computer*. Englewood Cliffs, NJ: Prentice-Hall, 457 pp. ISBN-10: `0137958072` / ISBN-13: `9780137958078`.
- **Verified findings**:
  - Conducted the earliest detailed computer-based entropy analysis of the Voynich Manuscript.
  - Showed that second-order conditional character entropy ($h_2 = H(X \mid Y)$) in Voynichese is far lower than in modern European alphabetic languages.
- **Mapping to `voynich-bench` v0.1**: directly grounds `h1_char`, `h2_cond`, and `h3_cond`.

### 3. Landini (2001)

- **Citation**: Landini, Gabriel (2001). "Evidence of Linguistic Structure in the Voynich Manuscript Using Spectral Analysis." *Cryptologia*, 25(4), 275–295. DOI: `10.1080/0161-110191889932`.
- **Verified findings**:
  - Applied spectral analysis and Zipf's law tests to the Voynich text and compared it with natural-language, random, and encoded controls.
  - Showed that Voynichese conforms to Zipf's law and exhibits non-random spectral structure.
- **Mapping to `voynich-bench` v0.1**: directly grounds `zipf_alpha`, `word_len_mean`, and `word_len_cv`. Spectral correlation metrics are not implemented in v0.1.

### 4. Rugg (2004)

- **Citation**: Rugg, Gordon (2004). "An Elegant Hoax? A Possible Solution to the Voynich Manuscript." *Cryptologia*, 28(1), 31–46. DOI: `10.1080/0161-110491892755`.
- **Verified findings**:
  - Proposed that moving a 16th-century Cardan grille over tables of prefixes, stems, and suffixes rapidly generates meaningless Voynich-like text.
  - Showed that tabular grille output mimics Voynich word-internal slot morphology and low $h_2$.
- **Mapping to `voynich-bench` v0.1**: implemented via `gen_cardan_grille_single` and `gen_cardan_grille_multisection` in `src/voynich_bench/generators.py`.

### 5. Montemurro & Zanette (2013)

- **Citation**: Montemurro, Marcelo A., & Zanette, Damián H. (2013). "Keywords and Co-Occurrence Patterns in the Voynich Manuscript: An Information-Theoretic Analysis." *PLoS ONE*, 8(6), e66344. DOI: `10.1371/journal.pone.0066344` (PMCID: `PMC3689824`; PMID: `23805215`).
- **Verified findings**:
  - Measured word information content across manuscript partitions relative to randomly shuffled baselines.
  - Extracted co-occurrence networks of the 100 most informative words aligned with thematic manuscript sections.
- **Mapping to `voynich-bench` v0.1**: implemented as `excess_page_mi` (partition mutual information minus 5-shuffle null across 50 equal chunks of the first 20,000 tokens).

### 6. Timm & Schinner (2020)

- **Citation**: Timm, Torsten, & Schinner, Andreas (2020; published online 25 May 2019). "A possible generating algorithm of the Voynich manuscript." *Cryptologia*, 44(1), 1–19. DOI: `10.1080/01611194.2019.1596999`.
- **Verified findings**:
  - Analyzed local token self-similarity and introduced the self-citation hoax hypothesis, where a scribe copies nearby previous words with simple glyph edits.
  - Showed that self-citation reproduces Zipf's laws and binomial-like word lengths without underlying natural language.
- **Mapping to `voynich-bench` v0.1**: implemented via `gen_self_citation_hoax` and evaluated with `adj_quasi_rep_pct` alongside all 10 constraints.

### 7. Davis (2020)

- **Citation**: Davis, Lisa Fagin (2020). "How Many Glyphs and How Many Scribes? Digital Paleography and the Voynich Manuscript." *Manuscript Studies: A Journal of the Schoenberg Institute for Manuscript Studies*, 5(1), 164–180. DOI: `10.1353/mns.2020.0011`.
- **Verified findings**:
  - Used digital paleography to identify five distinct scribal hands (Scribes 1–5) across 18 quires correlating with Currier A/B statistical distributions.
- **Mapping to `voynich-bench` v0.1**: `parse_voynich_ivtff` extracts `$H` (hand) and `$Q` (quire) folio headers; stratified scribe/quire benchmark splits are left for future work.

### 8. Bowern & Lindemann (2021)

- **Citation**: Bowern, Claire L., & Lindemann, Luke (2021; published online 11 November 2020). "The Linguistics of the Voynich Manuscript." *Annual Review of Linguistics*, 7, 285–308. DOI: `10.1146/annurev-linguistics-011619-030613`.
- **Verified findings**:
  - Compared Voynichese against roughly 250 modern and historical natural languages across scripts, confirming that Voynich $h_2$ is lower than every natural-language sample tested and persists across transliteration schemes.
- **Mapping to `voynich-bench` v0.1**: motivates the cross-linguistic control suite (`latin.txt`, `italian.txt`, `english_herbal.txt`, `finnish.txt`, `mandarin_pinyin.txt`). Broad 250-language baselines and multi-transliteration ablations are out of scope in v0.1.

### 9. Greshko (2025/2026)

- **Citation**: Greshko, Michael A. (2026; published online 26 November 2025). "The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext." *Cryptologia*, 50(6), 573–609. DOI: `10.1080/01611194.2025.2566408`.
- **Verified findings**:
  - Introduced the hand-executable Naibbe cipher using a 52-card or 78-card deck to select among six substitution tables ($\alpha, \beta_1, \beta_2, \beta_3, \gamma_1, \gamma_2$) with die-driven unigram/bigram respacing.
  - Showed across 20 runs on Latin and Italian plaintexts that Naibbe ciphertexts reproduce low $h_2$, Voynich-like word grammar, and ~4,500+ unique word types while retaining detectable plaintext topic differences.
- **Mapping to `voynich-bench` v0.1**: `gen_naibbe_slot_cipher` implements a simplified 2-homophone bigram/unigram slot cipher on Latin (~695 types) as a lightweight structural proxy; implementing the full 6-table card/dice Naibbe cipher on both Latin and Italian is left as a community PR target.
