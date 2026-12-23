"""voynich-bench: Alphabet-agnostic forensic benchmark for the Voynich Manuscript."""

from voynich_bench.calibration import (
    compute_transcription_sensitivity,
    compute_voynich_calibration,
)
from voynich_bench.generators import (
    ALL_GENERATORS,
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
)
from voynich_bench.cipher_frontier import evaluate_language_frontier, run_cipher_frontier
from voynich_bench.heldout import (
    compute_char_wrap_fair_audit,
    compute_heldout_audit,
    compute_voynich_heldout_confounders,
    evaluate_chained_grille_multiseed,
    evaluate_generator_heldout_multiseed,
    greedy_char_wrap,
)
from voynich_bench.natural_experiments import (
    parse_ivtff_native,
    run_all_v07_natural_experiments,
    run_cross_transliteration_audit,
    run_drawing_gap_experiment,
    run_homophone_context_audit,
    symbol_context_structure,
)
from voynich_bench.representation import inspect_ivtff_inventory, run_representation_robustness
from voynich_bench.residuals import extract_multiscale_residuals, run_residual_audit
from voynich_bench.metrics import (
    CORE_TOLERANCES,
    V2_TOLERANCES,
    compute_all_metrics,
    score_against_voynich,
)
from voynich_bench.parser import (
    collapse_eva_digraphs,
    collapse_eva_lines,
    parse_plain_text,
    parse_voynich_ivtff,
)
from voynich_bench.stratification import compute_stratification

__version__ = "0.7.0"

__all__ = [
    "__version__",
    "parse_voynich_ivtff",
    "parse_plain_text",
    "collapse_eva_digraphs",
    "collapse_eva_lines",
    "compute_all_metrics",
    "score_against_voynich",
    "compute_stratification",
    "compute_voynich_calibration",
    "compute_transcription_sensitivity",
    "compute_char_wrap_fair_audit",
    "compute_heldout_audit",
    "compute_voynich_heldout_confounders",
    "evaluate_chained_grille_multiseed",
    "evaluate_generator_heldout_multiseed",
    "evaluate_language_frontier",
    "extract_multiscale_residuals",
    "greedy_char_wrap",
    "inspect_ivtff_inventory",
    "parse_ivtff_native",
    "run_all_v07_natural_experiments",
    "run_cipher_frontier",
    "run_cross_transliteration_audit",
    "run_drawing_gap_experiment",
    "run_homophone_context_audit",
    "run_representation_robustness",
    "run_residual_audit",
    "symbol_context_structure",
    "CORE_TOLERANCES",
    "V2_TOLERANCES",
    "gen_monoalphabetic_cipher",
    "gen_vigenere_cipher",
    "gen_naibbe_cipher",
    "gen_word_nomenclature",
    "gen_morph_shorthand_cipher",
    "gen_morph_shorthand_finnish",
    "gen_cardan_grille_single",
    "gen_cardan_grille_multisection",
    "gen_self_citation_hoax",
    "gen_chained_markov_grille",
    "ALL_GENERATORS",
]
