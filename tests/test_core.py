"""Comprehensive unit tests for voynich-bench."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from voynich_bench import (
    ALL_GENERATORS,
    CORE_TOLERANCES,
    V2_TOLERANCES,
    __version__,
    collapse_eva_digraphs,
    compute_all_metrics,
    compute_heldout_audit,
    compute_stratification,
    compute_transcription_sensitivity,
    compute_voynich_calibration,
    gen_cardan_grille_multisection,
    gen_cardan_grille_single,
    gen_chained_markov_grille,
    gen_monoalphabetic_cipher,
    gen_morph_shorthand_cipher,
    gen_morph_shorthand_finnish,
    gen_naibbe_cipher,
    gen_self_citation_hoax,
    gen_vigenere_cipher,
    gen_word_nomenclature,
    parse_plain_text,
    parse_voynich_ivtff,
    score_against_voynich,
)
from voynich_bench.cli import main as cli_main
from voynich_bench.generators import TARGET_WORDS
from voynich_bench.heldout import (
    _pair_mi,
    _word_bigram_mi_from_ids,
    evaluate_chained_grille_multiseed,
)
from voynich_bench.metrics import (
    _boundary_char_mi,
    _char_entropies,
    _encode_boundary_chars,
    _encode_word_ids,
    _mi_from_int_pairs,
    _page_mi,
)
from voynich_bench.optimizer import MedievalParams, ParameterizedMedievalGenerator, run_adversarial_evolution

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPORA_DIR = REPO_ROOT / "data" / "corpora"
REAL_VOYNICH = CORPORA_DIR / "voynich_ZL3b-n.txt"
REAL_LATIN = CORPORA_DIR / "latin.txt"

EXPECTED_METRICS = {
    "h1_char",
    "h2_cond",
    "h3_cond",
    "zipf_alpha",
    "zipf_len_freq_corr",
    "heaps_beta",
    "word_len_mean",
    "word_len_cv",
    "word_len_skew",
    "pos_rigidity",
    "adj_exact_rep_pct",
    "adj_quasi_rep_pct",
    "line_end_enrichment",
    "line_start_enrichment",
    "excess_page_mi",
    "excess_boundary_mi",
}


class TestParsers(unittest.TestCase):
    def test_parse_voynich_ivtff_synthetic(self) -> None:
        sample = """#=IVTFF Eva- 2.0
# comment line
<f1r>      <! $Q=A $P=A $I=H $L=A $H=1>
<f1r.1,@P0>       <%>fachys.ykal.[cth:oto]res.sholdy<!@254;>
<f1r.2,+P0>       sory.{ck}har.or,y.@192;kair
<f1r.3,*P0>       <%>odar<->shol<~>daiin
<f1r.4,=Pt>       otol.daiin<$>
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.txt"
            p.write_text(sample, encoding="utf-8")
            parsed = parse_voynich_ivtff(p)

        self.assertEqual(parsed["folio_meta"]["f1r"]["I"], "H")
        self.assertEqual(parsed["folio_meta"]["f1r"]["L"], "A")
        self.assertEqual(parsed["folio_meta"]["f1r"]["H"], "1")
        self.assertEqual(len(parsed["lines"]), 4)
        self.assertEqual(parsed["lines"][0], ["fachys", "ykal", "cthres", "sholdy"])
        self.assertEqual(parsed["lines"][1], ["sory", "ckhar", "or", "y", "kair"])
        self.assertEqual(parsed["lines"][2], ["odar", "shol", "daiin"])
        self.assertEqual(len(parsed["para_start_lines"]["start"]), 2)
        self.assertEqual(len(parsed["para_start_lines"]["continuation"]), 1)
        self.assertEqual(parsed["folios"]["f1r"], parsed["words"])

    def test_parse_plain_text_preserves_and_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "lines.txt"
            lines_txt = "\n".join(f"gallia est omnis divisa in partes" for _ in range(15))
            p1.write_text(lines_txt, encoding="utf-8")
            res1 = parse_plain_text(p1, max_words=50)
            self.assertEqual(len(res1["words"]), 50)
            self.assertEqual(len(res1["lines"][0]), 6)

            p2 = Path(tmp) / "flat.txt"
            p2.write_text(" ".join(["verbum"] * 25), encoding="utf-8")
            res2 = parse_plain_text(p2, max_words=25, words_per_line=8)
            self.assertEqual(len(res2["words"]), 25)
            self.assertEqual([len(ln) for ln in res2["lines"]], [8, 8, 8, 1])

            p3 = Path(tmp) / "gutenberg.txt"
            p3.write_text(
                "Header noise\n*** START OF THE PROJECT GUTENBERG EBOOK ***\n"
                "Über Straße café naïve λόγος\n*** END OF THE PROJECT GUTENBERG EBOOK ***\nFooter noise\n",
                encoding="utf-8",
            )
            res3 = parse_plain_text(p3, max_words=100)
            self.assertEqual(res3["words"], ["über", "straße", "café", "naïve", "λόγος"])


class TestMetricsAndScoring(unittest.TestCase):
    def test_all_16_metrics_analytical_properties(self) -> None:
        rng = np.random.default_rng(7)
        locked = [
            f"{rng.choice(['a', 'b'])}{rng.choice(['c', 'd'])}{rng.choice(['e', 'f'])}"
            for _ in range(600)
        ]
        m = compute_all_metrics(locked, seed=42)
        self.assertEqual(set(m.keys()), EXPECTED_METRICS)
        self.assertGreaterEqual(m["h1_char"], m["h2_cond"])
        self.assertGreaterEqual(m["h2_cond"], m["h3_cond"])
        self.assertGreaterEqual(m["h3_cond"], 0.0)
        self.assertAlmostEqual(m["pos_rigidity"], 1.0, places=5)
        self.assertAlmostEqual(m["word_len_mean"], 3.0, places=5)
        self.assertAlmostEqual(m["word_len_cv"], 0.0, places=5)

    def test_exact_and_quasi_repeats(self) -> None:
        words = ["cat", "cat", "cot", "dog", "dogs"]
        m = compute_all_metrics(words, seed=42)
        self.assertAlmostEqual(m["adj_exact_rep_pct"], 25.0, places=5)
        self.assertAlmostEqual(m["adj_quasi_rep_pct"], 50.0, places=5)

    def test_line_end_enrichment_signal(self) -> None:
        lines = []
        for i in range(100):
            interior = ["baa", "bee", "caa", "cee", "daa"]
            end_w = "bam" if i < 80 else "baa"
            lines.append(interior + [end_w])
        lines[0][0] = "bam"
        words = [w for ln in lines for w in ln]
        m = compute_all_metrics(words, lines=lines, seed=42)
        self.assertAlmostEqual(m["line_end_enrichment"], 400.0, places=2)

    def test_excess_page_mi_topical_vs_random(self) -> None:
        rng = np.random.default_rng(123)
        topical = [f"p{p}w{int(rng.integers(0, 20))}" for p in range(50) for _ in range(100)]
        shuffled = list(topical)
        rng.shuffle(shuffled)
        m_top = compute_all_metrics(topical, seed=42)
        m_rnd = compute_all_metrics(shuffled, seed=42)
        self.assertGreater(m_top["excess_page_mi"], 1.0)
        self.assertLess(abs(m_rnd["excess_page_mi"]), 0.05)

    def test_collapse_eva_digraphs(self) -> None:
        collapsed = collapse_eva_digraphs(["cthres", "sholdy", "qokeedy", "daiiin"])
        self.assertEqual(collapsed, ["Cres", "Soldy", "qokEdy", "daIn"])

    def test_v2_score_against_voynich(self) -> None:
        voy = {k: 0.5 for k in EXPECTED_METRICS}
        voy["line_end_enrichment"] = 19.0
        voy["line_start_enrichment"] = 14.0
        perfect = score_against_voynich(voy, voy, tolerances=V2_TOLERANCES)
        self.assertEqual(perfect["passed_count"], 14)
        self.assertEqual(perfect["total_tests"], len(V2_TOLERANCES))
        self.assertAlmostEqual(perfect["z_distance"], 0.0)

        cand = dict(voy)
        cand["excess_boundary_mi"] = 0.0
        cand["line_start_enrichment"] = 1.1
        sc = score_against_voynich(cand, voy, tolerances=V2_TOLERANCES)
        self.assertEqual(sc["passed_count"], 12)
        self.assertFalse(sc["tests"]["excess_boundary_mi"]["passed"])
        self.assertFalse(sc["tests"]["line_start_enrichment"]["passed"])
    def test_score_against_voynich(self) -> None:
        voy = {
            "h1_char": 3.85,
            "h2_cond": 2.15,
            "h3_cond": 1.65,
            "zipf_alpha": -0.95,
            "zipf_len_freq_corr": -0.25,
            "heaps_beta": 0.72,
            "word_len_mean": 5.10,
            "word_len_cv": 0.37,
            "word_len_skew": 0.03,
            "pos_rigidity": 0.42,
            "adj_exact_rep_pct": 0.65,
            "adj_quasi_rep_pct": 3.40,
            "line_end_enrichment": 14.8,
            "line_start_enrichment": 14.0,
            "excess_page_mi": 0.45,
            "excess_boundary_mi": 0.15,
        }
        perfect = score_against_voynich(voy, voy)
        self.assertEqual(perfect["passed_count"], 10)
        self.assertEqual(perfect["total_tests"], len(CORE_TOLERANCES))
        self.assertAlmostEqual(perfect["survival_score"], 100.0)
        self.assertAlmostEqual(perfect["z_distance"], 0.0)

        cand = dict(voy)
        cand["h2_cond"] = 3.15
        cand["line_end_enrichment"] = 1.1
        sc = score_against_voynich(cand, voy)
        self.assertEqual(sc["passed_count"], 8)
        self.assertAlmostEqual(sc["survival_score"], 80.0)
        self.assertFalse(sc["tests"]["h2_cond"]["passed"])
        self.assertFalse(sc["tests"]["line_end_enrichment"]["passed"])
        self.assertGreater(sc["z_distance"], 0.0)


class TestGenerators(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if REAL_LATIN.exists():
            cls.latin_words = parse_plain_text(REAL_LATIN, max_words=TARGET_WORDS)["words"]
        else:
            stems = ["gallia", "est", "omnis", "divisa", "in", "partes", "tres", "quarum", "unam", "incolunt"]
            cls.latin_words = [stems[i % len(stems)] for i in range(5000)]

    def test_all_eleven_generators_deterministic_and_sized(self) -> None:
        self.assertEqual(len(ALL_GENERATORS), 11)
        for name, (mode, fn) in ALL_GENERATORS.items():
            with self.subTest(generator=name):
                if mode != "standalone":
                    w1, l1 = fn(self.latin_words, seed=42)
                    w2, l2 = fn(self.latin_words, seed=42)
                else:
                    w1, l1 = fn(n_words=TARGET_WORDS, seed=42)
                    w2, l2 = fn(n_words=TARGET_WORDS, seed=42)
                self.assertEqual(len(w1), TARGET_WORDS)
                self.assertEqual(w1, w2)
                self.assertEqual(l1, l2)
                self.assertEqual(sum(len(ln) for ln in l1), len(w1))
                self.assertTrue(all(len(w) > 0 for w in w1))

    def test_naibbe_cipher_vocabulary_and_low_h2(self) -> None:
        w_naibbe, _ = gen_naibbe_cipher(self.latin_words, seed=42)
        self.assertGreater(len(set(w_naibbe)), 3000)
        m = compute_all_metrics(w_naibbe, seed=42)
        self.assertLess(m["h2_cond"], 2.4)
        self.assertGreater(m["pos_rigidity"], 0.50)

        w_2sec, _ = gen_naibbe_cipher(self.latin_words, seed=42, section_decks=2)
        m_2sec = compute_all_metrics(w_2sec, seed=42)
        self.assertGreater(m_2sec["excess_page_mi"], m["excess_page_mi"] + 0.02)

    def test_chained_markov_grille_and_morph_shorthand_behaviors(self) -> None:
        w_chain, l_chain = gen_chained_markov_grille(n_words=TARGET_WORDS, seed=42)
        m_chain = compute_all_metrics(w_chain, lines=l_chain, seed=42)
        self.assertGreater(m_chain["excess_boundary_mi"], 0.10)
        self.assertGreater(m_chain["line_start_enrichment"], 3.0)
        self.assertGreater(m_chain["line_end_enrichment"], 3.0)
        self.assertLess(abs(m_chain["word_len_skew"]), 0.25)

        w_morph, l_morph = gen_morph_shorthand_cipher(self.latin_words, seed=42, language="latin")
        m_morph = compute_all_metrics(w_morph, lines=l_morph, seed=42)
        self.assertGreater(m_morph["excess_boundary_mi"], 0.10)
        self.assertGreater(m_morph["pos_rigidity"], 0.50)

    def test_repeat_suppression_reduces_exact_repeats(self) -> None:
        base_params = MedievalParams(
            n_sections=2,
            zipf_s=2.3,
            slot_rigidity_p=0.91,
            copy_prob=0.10,
            mutate_prob=0.55,
            exact_rep_prob=0.0,
            line_end_m_prob=0.10,
            novel_word_rate=0.15,
            repeat_suppression_p=0.0,
        )
        sup_params = MedievalParams(**{**base_params.__dict__, "repeat_suppression_p": 0.95})
        w_base, l_base = ParameterizedMedievalGenerator(base_params).generate(n_words=10000, seed=42)
        w_sup, l_sup = ParameterizedMedievalGenerator(sup_params).generate(n_words=10000, seed=42)
        m_base = compute_all_metrics(w_base, lines=l_base, seed=42)
        m_sup = compute_all_metrics(w_sup, lines=l_sup, seed=42)
        self.assertGreater(m_base["adj_exact_rep_pct"], m_sup["adj_exact_rep_pct"] * 3.0)

    def test_monoalphabetic_preserves_h2_exactly(self) -> None:
        w_mono, _ = gen_monoalphabetic_cipher(self.latin_words, seed=42)
        m_latin = compute_all_metrics(self.latin_words[:TARGET_WORDS], seed=42)
        m_mono = compute_all_metrics(w_mono, seed=42)
        self.assertEqual(len(set(w_mono)), len(set(self.latin_words[:TARGET_WORDS])))
        self.assertAlmostEqual(m_mono["h2_cond"], m_latin["h2_cond"], places=10)

    def test_generator_mechanisms_differentiate_metrics(self) -> None:
        w_single, l_single = gen_cardan_grille_single(n_words=10000, seed=42)
        w_multi, l_multi = gen_cardan_grille_multisection(n_words=10000, n_sections=5, seed=42)
        w_self, l_self = gen_self_citation_hoax(n_words=10000, seed=42)

        m_single = compute_all_metrics(w_single, lines=l_single, seed=42)
        m_multi = compute_all_metrics(w_multi, lines=l_multi, seed=42)
        m_self = compute_all_metrics(w_self, lines=l_self, seed=42)

        self.assertGreater(m_multi["excess_page_mi"], m_single["excess_page_mi"] + 0.10)
        self.assertGreater(m_self["adj_quasi_rep_pct"], 2.0)

        w_mono, _ = gen_monoalphabetic_cipher(self.latin_words[:5000], seed=42)
        w_vig, _ = gen_vigenere_cipher(self.latin_words[:5000], key="voynich", seed=42)
        m_mono = compute_all_metrics(w_mono[:5000], seed=42)
        m_vig = compute_all_metrics(w_vig[:5000], seed=42)
        self.assertGreater(m_vig["h2_cond"], m_mono["h2_cond"] + 0.3)

        w_naibbe, _ = gen_naibbe_cipher(self.latin_words, seed=42, n_words=5000)
        w_nom, _ = gen_word_nomenclature(self.latin_words, seed=42)
        self.assertGreater(compute_all_metrics(w_naibbe, seed=42)["pos_rigidity"], 0.45)
        self.assertGreater(compute_all_metrics(w_nom[:5000], seed=42)["pos_rigidity"], 0.30)


class TestRealCorporaAndCLI(unittest.TestCase):
    @unittest.skipUnless(REAL_VOYNICH.exists(), "Real ZL3b-n.txt not present")
    def test_real_voynich_reference_metrics(self) -> None:
        parsed = parse_voynich_ivtff(REAL_VOYNICH)
        self.assertGreater(len(parsed["words"]), 35000)
        self.assertGreater(len(parsed["folios"]), 200)
        self.assertGreater(len(parsed["para_start_lines"]["start"]), 150)
        self.assertGreater(len(parsed["para_start_lines"]["continuation"]), 3000)

        m = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=42)
        self.assertGreater(m["line_end_enrichment"], 10.0)
        self.assertLess(m["h2_cond"], 2.6)
        self.assertGreater(m["pos_rigidity"], 0.35)
        self.assertGreater(m["excess_page_mi"], 0.20)

    @unittest.skipUnless(REAL_VOYNICH.exists(), "Real ZL3b-n.txt not present")
    def test_stratification_currier_and_scribes(self) -> None:
        parsed = parse_voynich_ivtff(REAL_VOYNICH)
        strat = compute_stratification(parsed, seed=42)
        self.assertEqual(set(strat["currier_dialects"].keys()), {"A", "B"})
        self.assertEqual(set(strat["scribes"].keys()), {f"scribe_{i}" for i in range(1, 6)})
        self.assertGreater(strat["currier_divergence"]["unsupervised_svd"]["accuracy"], 0.90)
        self.assertGreater(strat["currier_divergence"]["jensen_shannon_bits"], 0.30)
        self.assertLess(
            strat["currier_dialects"]["B"]["metrics"]["h2_cond"],
            strat["currier_dialects"]["A"]["metrics"]["h2_cond"],
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["stratify", "--voynich", str(REAL_VOYNICH), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("currier_divergence", payload)
        self.assertIn("scribes", payload)

    @unittest.skipUnless(REAL_VOYNICH.exists(), "Real ZL3b-n.txt not present")
    def test_calibration_and_eva_sensitivity(self) -> None:
        parsed = parse_voynich_ivtff(REAL_VOYNICH)
        calib = compute_voynich_calibration(parsed, n_bootstrap=5, n_permutations=10, seed=42)
        self.assertGreaterEqual(calib["config"]["n_quires"], 18)
        self.assertLess(calib["permutation_tests"]["excess_page_mi"]["p_value"], 0.15)
        self.assertLess(calib["permutation_tests"]["excess_boundary_mi"]["p_value"], 0.15)
        self.assertGreater(calib["permutation_tests"]["excess_boundary_mi"]["z_score"], 50.0)

        latin_m = compute_all_metrics(parse_plain_text(REAL_LATIN, max_words=5000)["words"], seed=42)
        sens = compute_transcription_sensitivity(
            parsed,
            eva_contenders={},
            natural_baselines={"latin": latin_m},
            seed=42,
        )
        self.assertLess(sens["voynich_single_glyph"]["h2_cond"], 2.5)
        self.assertGreater(sens["natural_vs_collapsed"]["latin"]["h2_gap_vs_collapsed"], 0.8)

    @unittest.skipUnless(REAL_VOYNICH.exists(), "Real ZL3b-n.txt not present")
    def test_heldout_audit_unmasks_14_of_14_hoax(self) -> None:
        parsed = parse_voynich_ivtff(REAL_VOYNICH)
        vm = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=42)
        w_chain, l_chain = gen_chained_markov_grille(n_words=TARGET_WORDS, seed=42)
        m_chain = compute_all_metrics(w_chain, lines=l_chain, seed=42)
        sc = score_against_voynich(m_chain, vm, tolerances=V2_TOLERANCES)
        self.assertEqual(sc["passed_count"], 14)

        h_voy = compute_heldout_audit(parsed["words"], parsed["lines"], seed=42)
        h_hoax = compute_heldout_audit(w_chain, l_chain, seed=42)
        self.assertGreater(h_voy["word_len_lag1_autocorr"], 0.12)
        self.assertLess(h_hoax["word_len_lag1_autocorr"], 0.06)
        self.assertGreater(h_voy["line_init_final_len_ratio"], 1.10)
        self.assertLess(h_hoax["line_init_final_len_ratio"], 1.02)

    def test_cli_eval_json(self) -> None:
        self.assertEqual(__version__, "0.7.0")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.txt"
            p.write_text(" ".join(["daiin", "chol", "shol", "qokain", "chedy"] * 60), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["eval", str(p), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(set(payload["metrics"].keys()), EXPECTED_METRICS)
            self.assertEqual(payload["tokens"], 300)
            self.assertIn("score", payload)

            buf_no_score = io.StringIO()
            with redirect_stdout(buf_no_score):
                rc2 = cli_main(["eval", str(p), "--no-score"])
            self.assertEqual(rc2, 0)
            out_table = buf_no_score.getvalue()
            self.assertIn("N/A", out_table)
            self.assertNotIn("REF", out_table)


class TestV05StatisticalGatesAndDeterminism(unittest.TestCase):
    def test_vectorized_metrics_match_pure_python_reference(self) -> None:
        from collections import Counter
        import math

        sample_ascii = ["qokain", "chedy", "daiin", "shol", "otar", "qokeedy", "chedy", "aiin"] * 40
        sample_unicode = ["über", "straße", "café", "naïve", "λόγος", "über", "café"] * 30

        def ref_ent(ws: list[str]) -> tuple[float, float, float]:
            seq = " ".join(ws)
            n = len(seq)
            def ent(c: Counter, tot: int) -> float:
                return -sum((v / tot) * math.log2(v / tot) for v in c.values() if v > 0)
            h1 = ent(Counter(seq), n)
            h2 = max(0.0, ent(Counter(zip(seq[:-1], seq[1:])), n - 1) - ent(Counter(seq[:-1]), n - 1))
            h3 = max(0.0, ent(Counter(zip(seq[:-2], seq[1:-1], seq[2:])), n - 2) - ent(Counter(zip(seq[:-2], seq[1:-1])), n - 2))
            return h1, h2, h3

        for corpus in (sample_ascii, sample_unicode):
            got = _char_entropies(corpus)
            exp = ref_ent(corpus)
            for a, b in zip(got, exp):
                self.assertAlmostEqual(a, b, delta=1e-12)

        # Reference boundary MI via _pair_mi
        ref_bmi = _pair_mi([(a[-1], b[0]) for a, b in zip(sample_ascii[:-1], sample_ascii[1:])])
        self.assertAlmostEqual(_boundary_char_mi(sample_ascii), ref_bmi, delta=1e-12)

        # Reference word bigram MI
        wids, v = _encode_word_ids(sample_ascii)
        ref_wb = _pair_mi(list(zip(sample_ascii[:-1], sample_ascii[1:])))
        self.assertAlmostEqual(_word_bigram_mi_from_ids(wids, v), ref_wb, delta=1e-12)

        # Reference page MI
        k_pages = 8
        sz = len(sample_ascii) // k_pages
        trimmed = sample_ascii[: sz * k_pages]
        wt = Counter(trimmed)
        ref_pmi = 0.0
        for p in range(k_pages):
            pc = Counter(trimmed[p * sz : (p + 1) * sz])
            for w, cnt in pc.items():
                p_wp = cnt / len(trimmed)
                ref_pmi += p_wp * math.log2(p_wp / ((wt[w] / len(trimmed)) * (1.0 / k_pages)))
        self.assertAlmostEqual(_page_mi(sample_ascii, k_pages), ref_pmi, delta=1e-12)

    def test_iid_null_recovery_and_pvalue_calibration(self) -> None:
        rng = np.random.default_rng(1234)
        vocab = [f"{a}{b}{c}" for a in "abcdefghij" for b in "aeiou" for c in "klmnrst"]
        words = [vocab[int(i)] for i in rng.integers(0, len(vocab), size=12000)]
        lines = [words[i : i + 8] for i in range(0, len(words), 8)]
        h = compute_heldout_audit(words, lines, seed=42, n_shuffles=40, n_bmi_shuffles=60, workers=1)

        # Bias-corrected excess MI must recover ~0 on i.i.d. text regardless of within/cross sample-size ratio
        self.assertLess(abs(h["excess_within_line_bmi"]), 0.01)
        self.assertLess(abs(h["excess_cross_line_bmi"]), 0.01)
        self.assertLess(abs(h["bmi_line_reset_drop"]), 0.01)
        self.assertLess(abs(h["word_len_lag1_autocorr"]), 0.03)

        # Permutation p-value calibration under the null (60 independent null draws x 49 perms)
        ends, starts, k = _encode_boundary_chars(words[:2000])
        pvals = []
        for _ in range(60):
            obs_p = rng.permutation(len(ends))
            obs_mi = _mi_from_int_pairs(ends[obs_p[:-1]], starts[obs_p[1:]], k, k)
            exceed = 0
            for _ in range(49):
                p = rng.permutation(len(ends))
                if _mi_from_int_pairs(ends[p[:-1]], starts[p[1:]], k, k) >= obs_mi:
                    exceed += 1
            pvals.append((exceed + 1) / 50.0)
        mean_p = float(np.mean(pvals))
        self.assertGreater(mean_p, 0.35)
        self.assertLess(mean_p, 0.65)
        self.assertLessEqual(float(np.mean(np.array(pvals) <= 0.05)), 0.15)

    @unittest.skipUnless(REAL_VOYNICH.exists(), "Real ZL3b-n.txt not present")
    def test_parallel_determinism_workers_1_vs_2(self) -> None:
        parsed = parse_voynich_ivtff(REAL_VOYNICH)
        c1 = compute_voynich_calibration(
            parsed, n_bootstrap=6, n_subsamples=6, n_permutations=600, n_stratified_permutations=40, seed=42, workers=1
        )
        c2 = compute_voynich_calibration(
            parsed, n_bootstrap=6, n_subsamples=6, n_permutations=600, n_stratified_permutations=40, seed=42, workers=2
        )
        c1["config"]["workers"] = c2["config"]["workers"] = 0
        self.assertEqual(c1, c2)

        h1 = compute_heldout_audit(parsed["words"], parsed["lines"], seed=42, n_shuffles=220, n_bmi_shuffles=20, workers=1)
        h2 = compute_heldout_audit(parsed["words"], parsed["lines"], seed=42, n_shuffles=220, n_bmi_shuffles=20, workers=2)
        self.assertEqual(h1, h2)

        vm = compute_all_metrics(parsed["words"], lines=parsed["lines"], seed=42)
        m1 = evaluate_chained_grille_multiseed(vm, seeds=(0, 1, 2, 3), n_words=4000, workers=1)
        m2 = evaluate_chained_grille_multiseed(vm, seeds=(0, 1, 2, 3), n_words=4000, workers=2)
        self.assertEqual(m1, m2)

        e1 = run_adversarial_evolution(
            vm, n_generations=2, pop_size=4, seed=42, search_words=3000, full_words=3000,
            eval_seeds=(10, 11, 12, 13), n_restarts=2, crn_k=2, workers=1
        )
        e2 = run_adversarial_evolution(
            vm, n_generations=2, pop_size=4, seed=42, search_words=3000, full_words=3000,
            eval_seeds=(10, 11, 12, 13), n_restarts=2, crn_k=2, workers=2
        )
        e1["config"]["workers"] = e2["config"]["workers"] = 0
        e1["config"]["elapsed_seconds"] = e2["config"]["elapsed_seconds"] = 0.0
        self.assertEqual(e1, e2)


class TestV06FrontierAudits(unittest.TestCase):
    def test_representation_robustness_flags_skew_and_preserves_invariants(self) -> None:
        from voynich_bench.representation import run_representation_robustness

        voy_path = REPO_ROOT / "data" / "corpora" / "voynich_ZL3b-n.txt"
        if not voy_path.exists():
            self.skipTest("Bundled Voynich corpus not found.")
        rep = run_representation_robustness(voy_path, seed=42, n_shuffles=10, workers=1)
        self.assertGreater(rep["ivtff_inventory"]["uncertain_spaces_comma"], 2000)
        self.assertIn("word_len_skew", rep["fragile_metrics"])
        self.assertIn("line_mid_final_len_ratio", rep["fragile_metrics"])
        # Core deep residuals survive single-glyph collapse
        eva_s2 = rep["representations"]["default_eva"]["residuals"]["char_skip2_MI"]
        sg_s2 = rep["representations"]["eva_single_glyph"]["residuals"]["char_skip2_MI"]
        self.assertGreater(eva_s2, 0.80)
        self.assertGreater(sg_s2, 0.80)

    def test_cipher_frontier_lossless_roundtrip_and_abjad_ambiguity(self) -> None:
        from voynich_bench.cipher_frontier import evaluate_language_frontier

        lat_path = REPO_ROOT / "data" / "corpora" / "latin.txt"
        if not lat_path.exists():
            self.skipTest("Latin corpus not found.")
        words = lat_path.read_text(encoding="utf-8").split()[:6000]
        res = evaluate_language_frontier(words, "LatinTest", seed=42)
        by_key = {p["key"]: p for p in res["points"]}
        # Every lossless point passes 100% roundtrip decode with zero ambiguity
        for k in ("lossless_1.0x_mono", "lossless_1.5x_pf", "lossless_2.0x_cv", "lossless_3.0x_cvc"):
            self.assertTrue(by_key[k]["lossless_verified"])
            self.assertEqual(by_key[k]["ambiguity_bits_per_word"], 0.0)
        # 2.0x lossless CV reaches Voynich-level H2 (~2.1) at ~2x length expansion
        self.assertLess(by_key["lossless_2.0x_cv"]["h2_cond"], 2.30)
        self.assertGreater(by_key["lossless_2.0x_cv"]["expansion_ratio"], 1.8)
        # Lossy Abjad achieves short length & low H2 at positive ambiguity entropy
        self.assertGreater(by_key["lossy_abjad_cv"]["ambiguity_bits_per_word"], 0.5)
        self.assertLess(by_key["lossy_abjad_cv"]["h2_cond"], 2.15)

    def test_greedy_char_wrap_reproduces_inspection_paradox_while_lenac1_invariant(self) -> None:
        from voynich_bench.heldout import compute_char_wrap_fair_audit

        lat_path = REPO_ROOT / "data" / "corpora" / "latin.txt"
        if not lat_path.exists():
            self.skipTest("Latin corpus not found.")
        words = [w.lower() for w in lat_path.read_text(encoding="utf-8").split() if w.isalpha()][:8000]
        fixed_lines = [words[i : i + 7] for i in range(0, len(words), 7)]
        audit = compute_char_wrap_fair_audit({"lat": ("Latin", words, fixed_lines, False)}, max_chars=43, seed=42)
        row = audit["systems"]["lat"]
        self.assertGreater(row["char_wrap"]["line_init_final_len_ratio"], 1.10)
        self.assertAlmostEqual(
            row["orig"]["word_len_lag1_autocorr"],
            row["char_wrap"]["word_len_lag1_autocorr"],
            places=6,
        )

    def test_historical_controls_and_alphabet_blind_residuals(self) -> None:
        from voynich_bench.residuals import run_residual_audit

        corpora_dir = REPO_ROOT / "data" / "corpora"
        if not (corpora_dir / "medieval_latin_cremma.txt").exists():
            self.skipTest("Historical controls not found.")
        res = run_residual_audit(corpora_dir, seed=42, n_words=12000)
        self.assertIn("medieval_latin_cremma", res["systems"])
        self.assertIn("copiale_plain_de", res["systems"])
        self.assertIsNotNone(res["copiale_cipher_glyph_control"])
        # char_skip2_MI and intra_word_FL_given_M separate Voynich from Chained Grille cleanly above AUC_internal
        cg_res = res["systems"]["chained_markov_grille"]["residuals"]
        self.assertGreater(cg_res["char_skip2_MI"]["auc_vs_voynich"], 0.95)
        self.assertGreater(cg_res["intra_word_FL_given_M"]["auc_vs_voynich"], 0.95)
        self.assertLess(res["internal_calibration_auc"]["char_skip2_MI"], 0.75)


class TestV07NaturalExperiments(unittest.TestCase):
    def test_drawing_gap_decouples_bmi_from_lenac1_and_preserves_label_invariants(self) -> None:
        from voynich_bench.natural_experiments import run_drawing_gap_experiment

        voy_path = REPO_ROOT / "data" / "corpora" / "voynich_ZL3b-n.txt"
        if not voy_path.exists():
            self.skipTest("Voynich corpus not found.")
        res = run_drawing_gap_experiment(voy_path, seed=42, n_shuffles=100, n_boot=100)
        pc = res["pair_comparisons"]
        # Mid-line drawing gaps collapse Excess BMI by > 75% to match cross-line breaks
        self.assertGreater(res["gap_bmi_drop_pct_vs_matched"], 75.0)
        self.assertLess(pc["drawing_gap_same_line"]["excess_bmi"], 0.05)
        self.assertGreater(pc["unbroken_folio_matched_n"]["excess_bmi"], 0.14)
        # LenAC1 survives across drawing gaps & line breaks
        self.assertGreater(pc["drawing_gap_same_line"]["len_ac1"], 0.05)
        # Isolated @L0 labels retain low FL|M and high LenAC1
        lbl = res["non_prose_slices"]["labels"]
        self.assertLess(lbl["intra_word_FL_given_M"], 0.10)
        self.assertGreater(lbl["len_AC_lag1"], 0.25)

    def test_five_independent_transliterations_and_homophone_context_rank(self) -> None:
        from voynich_bench.natural_experiments import (
            run_cross_transliteration_audit,
            run_homophone_context_audit,
        )

        corpora_dir = REPO_ROOT / "data" / "corpora"
        if not (corpora_dir / "transliterations" / "CD2a-n.txt").exists():
            self.skipTest("Independent transliterations not found.")
        ct = run_cross_transliteration_audit(corpora_dir, seed=42)
        self.assertEqual(ct["n_transliterations"], 5)
        for tid, v in ct["transliterations"].items():
            # Every independent transliteration keeps strong reset drop, LenAC1, skip2_MI, and low FL|M
            self.assertGreater(v["heldout"]["bmi_line_reset_drop"], 0.10, tid)
            self.assertGreater(v["heldout"]["word_len_lag1_autocorr"], 0.12, tid)
            self.assertGreater(v["residuals"]["char_skip2_MI"], 0.60, tid)
            self.assertLess(v["residuals"]["intra_word_FL_given_M"], 0.12, tid)

        hc = run_homophone_context_audit(corpora_dir, seed=42)["systems"]
        # Copiale homophonic cipher compresses K=85 into EffR/K < 0.22; v101 collapses allographs onto eff_rank ~ 5-7
        self.assertLess(hc["copiale_cipher_1730s"]["eff_rank_ratio"], 0.22)
        self.assertGreater(hc["voynich_v101_gc"]["frac_homophone_gt085"], 0.70)
        self.assertLess(hc["voynich_v101_gc"]["eff_rank"], 8.0)


if __name__ == "__main__":
    unittest.main()
