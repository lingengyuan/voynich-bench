"""voynich-bench: Alphabet-agnostic forensic benchmark for the Voynich Manuscript."""

from voynich_bench.generators import (
    ALL_GENERATORS,
    gen_cardan_grille_multisection,
    gen_cardan_grille_single,
    gen_monoalphabetic_cipher,
    gen_naibbe_cipher,
    gen_self_citation_hoax,
    gen_vigenere_cipher,
    gen_word_nomenclature,
)
from voynich_bench.metrics import (
    CORE_TOLERANCES,
    compute_all_metrics,
    score_against_voynich,
)
from voynich_bench.parser import parse_plain_text, parse_voynich_ivtff
from voynich_bench.stratification import compute_stratification

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "parse_voynich_ivtff",
    "parse_plain_text",
    "compute_all_metrics",
    "score_against_voynich",
    "compute_stratification",
    "CORE_TOLERANCES",
    "gen_monoalphabetic_cipher",
    "gen_vigenere_cipher",
    "gen_naibbe_cipher",
    "gen_word_nomenclature",
    "gen_cardan_grille_single",
    "gen_cardan_grille_multisection",
    "gen_self_citation_hoax",
    "ALL_GENERATORS",
]
