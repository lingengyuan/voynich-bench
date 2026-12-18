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
    __version__,
    compute_all_metrics,
    compute_stratification,
    gen_cardan_grille_multisection,
    gen_cardan_grille_single,
    gen_monoalphabetic_cipher,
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

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPORA_DIR = REPO_ROOT / "data" / "corpora"
REAL_VOYNICH = CORPORA_DIR / "voynich_ZL3b-n.txt"
REAL_LATIN = CORPORA_DIR / "latin.txt"

EXPECTED_METRICS = {
    "h1_char",
    "h2_cond",
    "h3_cond",
    "zipf_alpha",
    "heaps_beta",
    "word_len_mean",
    "word_len_cv",
    "pos_rigidity",
    "adj_exact_rep_pct",
    "adj_quasi_rep_pct",
    "line_end_enrichment",
    "excess_page_mi",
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
    def test_all_12_metrics_analytical_properties(self) -> None:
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

    def test_score_against_voynich(self) -> None:
        voy = {
            "h1_char": 3.85,
            "h2_cond": 2.15,
            "h3_cond": 1.65,
            "zipf_alpha": -0.95,
            "heaps_beta": 0.72,
            "word_len_mean": 5.10,
            "word_len_cv": 0.37,
            "pos_rigidity": 0.42,
            "adj_exact_rep_pct": 0.65,
            "adj_quasi_rep_pct": 3.40,
            "line_end_enrichment": 14.8,
            "excess_page_mi": 0.45,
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

    def test_all_eight_generators_deterministic_and_sized(self) -> None:
        self.assertEqual(len(ALL_GENERATORS), 8)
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

    def test_cli_eval_json(self) -> None:
        self.assertEqual(__version__, "0.2.0")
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


if __name__ == "__main__":
    unittest.main()
