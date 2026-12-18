"""Deterministic, seeded Voynich Manuscript cipher and hoax contenders.

The 6-table Naibbe cipher implementation (`gen_naibbe_cipher`) adapts the
substitution tables and deck-driven encryption rules from Michael A. Greshko
(2025), "The Naibbe cipher: a substitution cipher that encrypts Latin and
Italian as Voynich Manuscript-like ciphertext," Cryptologia,
https://doi.org/10.1080/01611194.2025.2566408 (MIT License, Copyright (c) 2025
Michael A. Greshko).
"""

from __future__ import annotations

import csv
import functools
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

TARGET_WORDS = 38982
DEFAULT_WORDS_PER_LINE = 8

_BIJECTIVE_ALPHABET = list("abcdefghijklmnopqrstuvwxyz")

_NAIBBE_CARD_WEIGHTS: dict[bool, dict[str, int]] = {
    False: {"alpha": 20, "beta1": 8, "beta2": 8, "beta3": 8, "gamma1": 4, "gamma2": 4},
    True: {"alpha": 28, "beta1": 14, "beta2": 11, "beta3": 11, "gamma1": 7, "gamma2": 7},
}
_NAIBBE_RESPACING = 17
_NAIBBE_MAX_RETRIES = 10000
_NAIBBE_DIACRITIC_MAP = {
    "æ": "ae",
    "œ": "oe",
    "ð": "d",
    "þ": "th",
    "ł": "l",
    "ß": "ss",
    "ø": "o",
}

_SLOT_PREFIXES = ["", "q", "qo", "o", "ch", "sh", "d", "s", "cth", "ok", "ot", "y"]
_SLOT_CORES = ["a", "e", "ee", "o", "eo", "k", "t", "ch", "sh", "ai", "aii", "ol", "or", "al"]
_SLOT_SUFFIXES = ["", "y", "dy", "n", "in", "iin", "l", "r", "s", "m", "ey", "hy", "ky"]


def _chunk_lines(words: list[str], words_per_line: int = DEFAULT_WORDS_PER_LINE) -> list[list[str]]:
    step = max(1, int(words_per_line))
    return [words[i : i + step] for i in range(0, len(words), step)]


def _prepare_source_words(latin_words: Sequence[str], target_n: int = TARGET_WORDS) -> list[str]:
    cleaned = [w.lower() for w in latin_words if w]
    if not cleaned:
        raise ValueError("latin_words must be a non-empty sequence of words.")
    if len(cleaned) >= target_n:
        return cleaned[:target_n]
    out: list[str] = []
    while len(out) < target_n:
        need = target_n - len(out)
        out.extend(cleaned[:need])
    return out


def _build_slot_pool(rng: np.random.Generator) -> list[str]:
    canon_prefs = ["d", "o", "ch", "sh", "qo", "ok", "ot", "s", ""]
    canon_cores = ["ai", "aii", "e", "ee", "o", "k", "t", "ch", "ol", "or"]
    canon_suffs = ["n", "y", "dy", "l", "r", "s", ""]

    canon_pool: list[str] = []
    seen: set[str] = set()
    for p in canon_prefs:
        for c in canon_cores:
            for s in canon_suffs:
                w = p + c + s
                if 2 <= len(w) <= 7 and w not in seen:
                    canon_pool.append(w)
                    seen.add(w)

    extra_pool: list[str] = []
    for p in _SLOT_PREFIXES:
        for c in _SLOT_CORES:
            for s in _SLOT_SUFFIXES:
                w = p + c + s
                if 2 <= len(w) <= 8 and w not in seen:
                    extra_pool.append(w)
                    seen.add(w)
    rng.shuffle(extra_pool)

    ext_pool: list[str] = []
    ext_prefs = ["q", "qo", "o", "ch", "sh", "d", "ok", "ot", "cth", "cph", "y", "s", "l", "k", "t"]
    ext_mids = ["ch", "sh", "k", "t", "e", "ee", "o", "eo", "a", "ai", "ol", "or", "d", "l", "r"]
    ext_suffs = ["y", "dy", "n", "in", "iin", "l", "r", "s", "ey", "hy", "ky", "al", "ol", "ar", "or"]
    for p in ext_prefs:
        for m1 in ext_mids:
            for m2 in ("e", "o", "a", "k", "t", "ch"):
                for s in ext_suffs:
                    w = p + m1 + m2 + s
                    if w not in seen:
                        ext_pool.append(w)
                        seen.add(w)
                        if len(canon_pool) + len(extra_pool) + len(ext_pool) >= 16000:
                            break
                if len(canon_pool) + len(extra_pool) + len(ext_pool) >= 16000:
                    break
            if len(canon_pool) + len(extra_pool) + len(ext_pool) >= 16000:
                break
        if len(canon_pool) + len(extra_pool) + len(ext_pool) >= 16000:
            break
    rng.shuffle(ext_pool)

    return canon_pool + extra_pool + ext_pool


def gen_monoalphabetic_cipher(
    latin_words: Sequence[str],
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Strict 1-to-1 monoalphabetic substitution cipher preserving character H2."""
    rng = np.random.default_rng(seed)
    src = _prepare_source_words(latin_words, TARGET_WORDS)
    chars = sorted({ch for w in src for ch in w})
    target_alphabet = list(_BIJECTIVE_ALPHABET)
    if len(chars) > len(target_alphabet):
        extras = [ch for ch in chars if ch not in target_alphabet]
        target_alphabet.extend(extras)
    rng.shuffle(target_alphabet)
    sub_map = {ch: target_alphabet[i] for i, ch in enumerate(chars)}
    words = ["".join(sub_map[c] for c in w) for w in src]
    return words, _chunk_lines(words)


def gen_vigenere_cipher(
    latin_words: Sequence[str],
    key: str = "voynich",
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Polyalphabetic Vigenere cipher on Latin plaintext preserving word boundaries."""
    del seed
    src = _prepare_source_words(latin_words, TARGET_WORDS)
    key_clean = [ord(c) - 97 for c in key.lower() if "a" <= c <= "z"]
    if not key_clean:
        key_clean = [ord(c) - 97 for c in "voynich"]

    klen = len(key_clean)
    kpos = 0
    words: list[str] = []
    for w in src:
        out_chars: list[str] = []
        for ch in w:
            if "a" <= ch <= "z":
                shifted = (ord(ch) - 97 + key_clean[kpos % klen]) % 26
                out_chars.append(chr(97 + shifted))
                kpos += 1
            else:
                out_chars.append(ch)
        words.append("".join(out_chars))
    return words, _chunk_lines(words)


@functools.lru_cache(maxsize=1)
def _load_naibbe_tables() -> tuple[dict[str, str], set[str], dict[str, set[tuple[str, str]]]]:
    csv_path = Path(__file__).resolve().parent / "data" / "naibbe_tables.csv"
    glyph_map: dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            glyph_map[row["code"].strip()] = row["glyphs"].strip()

    unigram_glyphs = {g for code, g in glyph_map.items() if code.startswith("unigram_")}

    prefix_items = [(code, g) for code, g in glyph_map.items() if code.startswith("prefix_")]
    suffix_items = [(code, g) for code, g in glyph_map.items() if code.startswith("suffix_")]
    bigram_catalog: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for p_code, p_glyph in prefix_items:
        for s_code, s_glyph in suffix_items:
            bigram_catalog[p_glyph + s_glyph].add((p_code, s_code))

    return glyph_map, unigram_glyphs, dict(bigram_catalog)


def _normalize_naibbe_stream(words: Sequence[str]) -> str:
    raw = "".join(words).lower()
    normalized = unicodedata.normalize("NFD", raw)
    no_marks = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    mapped = "".join(_NAIBBE_DIACRITIC_MAP.get(c, c) for c in no_marks)
    letters = "".join(c for c in mapped if "a" <= c <= "z")
    return letters.replace("w", "uu").replace("j", "i").replace("k", "c")


_NAIBBE_TABLE_ORDER = ("alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2")


def _new_shuffled_deck(
    rng: np.random.Generator,
    use_78_card_deck: bool,
    table_shift: int = 0,
) -> list[str]:
    base_weights = _NAIBBE_CARD_WEIGHTS[use_78_card_deck]
    ordered_counts = [base_weights[t] for t in _NAIBBE_TABLE_ORDER]
    shift = table_shift % len(_NAIBBE_TABLE_ORDER)
    deck: list[str] = []
    for i, count in enumerate(ordered_counts):
        table = _NAIBBE_TABLE_ORDER[(i + shift) % len(_NAIBBE_TABLE_ORDER)]
        deck.extend([table] * count)
    order = rng.permutation(len(deck))
    return [deck[int(i)] for i in order]


def gen_naibbe_cipher(
    source_words: Sequence[str],
    seed: int = 42,
    use_78_card_deck: bool = True,
    unambiguous: bool = True,
    n_words: int = TARGET_WORDS,
    section_decks: int = 1,
    line_end_m_prob: float = 0.0,
) -> tuple[list[str], list[list[str]]]:
    """Greshko (2025/2026) 6-table card-driven Naibbe homophonic substitution cipher."""
    rng = np.random.default_rng(seed)
    glyph_map, unigram_glyphs, bigram_catalog = _load_naibbe_tables()

    base_stream = _normalize_naibbe_stream(source_words)
    if not base_stream:
        raise ValueError("source_words yielded no encipherable Latin/Italian letters.")

    min_chars_needed = max(len(base_stream), n_words * 2 + 16)
    repeats = (min_chars_needed // len(base_stream)) + 1
    stream = (base_stream * repeats)[:min_chars_needed]

    ngrams: list[str] = []
    idx = 0
    unigram_prob = _NAIBBE_RESPACING / 36.0
    n_stream = len(stream)
    while idx < n_stream and len(ngrams) < n_words:
        if idx == n_stream - 1 or rng.random() < unigram_prob:
            ngrams.append(stream[idx])
            idx += 1
        else:
            ngrams.append(stream[idx : idx + 2])
            idx += 2

    n_sec = max(1, int(section_decks))
    sec_block_len = max(1, min(n_words, 20000) // n_sec)
    current_sec = 0
    deck = _new_shuffled_deck(rng, use_78_card_deck, table_shift=0)
    deck_idx = 0

    def draw_table(sec: int) -> str:
        nonlocal deck, deck_idx, current_sec
        if sec != current_sec or deck_idx >= len(deck):
            current_sec = sec
            deck = _new_shuffled_deck(rng, use_78_card_deck, table_shift=sec)
            deck_idx = 0
        t = deck[deck_idx]
        deck_idx += 1
        return t

    words: list[str] = []
    for pos, tok in enumerate(ngrams):
        sec = (pos // sec_block_len) % n_sec if n_sec > 1 else 0
        if len(tok) == 1:
            t = draw_table(sec)
            w = glyph_map[f"unigram_{t}_{tok}"]
        else:
            a, b = tok[0], tok[1]
            if not unambiguous:
                t1, t2 = draw_table(sec), draw_table(sec)
                w = glyph_map[f"prefix_{t1}_{a}"] + glyph_map[f"suffix_{t2}_{b}"]
            else:
                chosen = ""
                for _ in range(_NAIBBE_MAX_RETRIES):
                    t1, t2 = draw_table(sec), draw_table(sec)
                    p_code = f"prefix_{t1}_{a}"
                    s_code = f"suffix_{t2}_{b}"
                    combined = glyph_map[p_code] + glyph_map[s_code]
                    if combined in unigram_glyphs:
                        continue
                    pairs = bigram_catalog.get(combined, ())
                    if any(pair != (p_code, s_code) for pair in pairs):
                        continue
                    chosen = combined
                    break
                if not chosen:
                    chosen = glyph_map[f"prefix_{draw_table(sec)}_{a}"] + glyph_map[f"suffix_{draw_table(sec)}_{b}"]
                w = chosen

        if line_end_m_prob > 0.0 and ((pos + 1) % DEFAULT_WORDS_PER_LINE == 0) and rng.random() < line_end_m_prob:
            w = (w[:-1] + "m") if len(w) >= 2 else (w + "m")
        words.append(w)

    return words, _chunk_lines(words)


def gen_word_nomenclature(
    latin_words: Sequence[str],
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Whole-word slot codebook / shorthand preserving Latin word identity."""
    rng = np.random.default_rng(seed)
    src = _prepare_source_words(latin_words, TARGET_WORDS)
    full_pool = _build_slot_pool(rng)

    vocab_ranked = [w for w, _ in Counter(src).most_common()]
    codebook = {w: full_pool[i % len(full_pool)] for i, w in enumerate(vocab_ranked)}
    words = [codebook[w] for w in src]
    return words, _chunk_lines(words)


def gen_cardan_grille_single(
    n_words: int = TARGET_WORDS,
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Gordon Rugg's single-table sliding Cardan grille hoax generator."""
    rng = np.random.default_rng(seed)

    g_pref = ["q", "qo", "o", "ch", "sh", "d", "s", "ok", "ot", "y", "c", ""]
    g_pref_w = np.array([0.10, 0.12, 0.14, 0.13, 0.09, 0.11, 0.07, 0.07, 0.06, 0.04, 0.03, 0.04])
    g_pref_w /= g_pref_w.sum()

    g_core = ["a", "e", "ee", "o", "eo", "k", "t", "ch", "sh", "aii", "ai", "ol", "or", "al"]
    g_core_w = np.array([0.08, 0.14, 0.09, 0.13, 0.07, 0.08, 0.06, 0.07, 0.05, 0.08, 0.05, 0.04, 0.03, 0.03])
    g_core_w /= g_core_w.sum()

    g_suff = ["y", "dy", "n", "in", "iin", "l", "r", "s", "m", "ey", ""]
    g_suff_w = np.array([0.22, 0.15, 0.14, 0.08, 0.07, 0.10, 0.08, 0.06, 0.02, 0.04, 0.04])
    g_suff_w /= g_suff_w.sum()

    words: list[str] = []
    prev_p = str(rng.choice(g_pref, p=g_pref_w))
    prev_c = str(rng.choice(g_core, p=g_core_w))
    prev_s = str(rng.choice(g_suff, p=g_suff_w))

    for _ in range(n_words):
        r = rng.random()
        if r < 0.008:
            p, c, s = prev_p, prev_c, prev_s
        elif r < 0.09:
            p, c = prev_p, prev_c
            s = str(rng.choice(g_suff, p=g_suff_w))
        elif r < 0.15:
            c, s = prev_c, prev_s
            p = str(rng.choice(g_pref, p=g_pref_w))
        else:
            p = str(rng.choice(g_pref, p=g_pref_w))
            c = str(rng.choice(g_core, p=g_core_w))
            s = str(rng.choice(g_suff, p=g_suff_w))
        w = p + c + s
        if not w:
            w = "ol"
        words.append(w)
        prev_p, prev_c, prev_s = p, c, s

    return words, _chunk_lines(words)


def gen_cardan_grille_multisection(
    n_words: int = TARGET_WORDS,
    n_sections: int = 5,
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Multi-section Cardan grille switching between section-specific slot tables."""
    rng = np.random.default_rng(seed)

    base_pref = ["q", "qo", "o", "ch", "sh", "d", "s", "ok", "ot", "y", "cth", ""]
    base_core = ["a", "e", "ee", "o", "eo", "k", "t", "ch", "sh", "aii", "ai", "ol", "or", "al"]
    base_suff = ["y", "dy", "n", "in", "iin", "l", "r", "s", "m", "ey", ""]

    section_tables = []
    for sec in range(n_sections):
        pw = rng.dirichlet(np.full(len(base_pref), 0.35))
        cw = rng.dirichlet(np.full(len(base_core), 0.35))
        sw = rng.dirichlet(np.full(len(base_suff), 0.40))
        section_tables.append((pw, cw, sw))

    words: list[str] = []
    sec_len = max(1, n_words // n_sections)
    for sec in range(n_sections):
        count = n_words - len(words) if sec == n_sections - 1 else sec_len
        pw, cw, sw = section_tables[sec]
        prev_p = str(rng.choice(base_pref, p=pw))
        prev_c = str(rng.choice(base_core, p=cw))
        prev_s = str(rng.choice(base_suff, p=sw))
        for _ in range(count):
            r = rng.random()
            if r < 0.008:
                p, c, s = prev_p, prev_c, prev_s
            elif r < 0.09:
                p, c = prev_p, prev_c
                s = str(rng.choice(base_suff, p=sw))
            elif r < 0.15:
                c, s = prev_c, prev_s
                p = str(rng.choice(base_pref, p=pw))
            else:
                p = str(rng.choice(base_pref, p=pw))
                c = str(rng.choice(base_core, p=cw))
                s = str(rng.choice(base_suff, p=sw))
            w = p + c + s
            if not w:
                w = "ol"
            words.append(w)
            prev_p, prev_c, prev_s = p, c, s

    return words, _chunk_lines(words)


def gen_self_citation_hoax(
    n_words: int = TARGET_WORDS,
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Torsten Timm's self-citation hoax model (copy recent word + mutate 1 glyph/slot)."""
    rng = np.random.default_rng(seed)

    prefixes = ["q", "qo", "o", "ch", "sh", "d", "s", "ok", "ot", "y", ""]
    cores = ["a", "e", "ee", "o", "eo", "k", "t", "ch", "ai", "aii", "ol", "or"]
    suffixes = ["y", "dy", "n", "in", "iin", "l", "r", "s", "ey", ""]
    mut_chars = list("oeaykthdcsnlr")

    def fresh_seed_word() -> str:
        w = str(rng.choice(prefixes)) + str(rng.choice(cores)) + str(rng.choice(suffixes))
        return w if len(w) >= 2 else "ol"

    def mutate_one_step(word: str) -> str:
        if rng.random() < 0.55 and len(word) >= 2:
            op = rng.random()
            pos = int(rng.integers(0, len(word)))
            if op < 0.65:
                ch = mut_chars[int(rng.integers(0, len(mut_chars)))]
                return word[:pos] + ch + word[pos + 1 :]
            elif op < 0.85 and len(word) < 9:
                ch = mut_chars[int(rng.integers(0, len(mut_chars)))]
                return word[:pos] + ch + word[pos:]
            elif len(word) > 2:
                return word[:pos] + word[pos + 1 :]
        if rng.random() < 0.5:
            new_s = str(rng.choice(suffixes))
            base = word[:-1] if len(word) > 2 else word
            return (base + new_s) or "ol"
        new_p = str(rng.choice(prefixes))
        base = word[1:] if len(word) > 2 else word
        return (new_p + base) or "ol"

    words: list[str] = [fresh_seed_word() for _ in range(min(25, n_words))]
    window = 40

    while len(words) < n_words:
        r = rng.random()
        if r < 0.08:
            words.append(fresh_seed_word())
        else:
            lo = max(0, len(words) - window)
            span = len(words) - lo
            offset = min(span - 1, int(rng.exponential(scale=8.0)))
            src_word = words[len(words) - 1 - offset]
            if r < 0.22:
                words.append(src_word)
            else:
                words.append(mutate_one_step(src_word))

    return words[:n_words], _chunk_lines(words[:n_words])


_CHAIN_PREFIX_GROUPS: dict[int, list[str]] = {
    0: ["qo", "qok", "qot", "ch"],
    1: ["ch", "sh", "ok", "ot"],
    2: ["o", "ot", "ok", "d"],
    3: ["a", "ok", "ch", "sh"],
}
_CHAIN_PREFIXES = ["qo", "qok", "qot", "ch", "sh", "ok", "ot", "o", "d", "s", "a", "cth", "p", ""]
_CHAIN_CORES = ["e", "ee", "a", "ai", "aii", "o", "eo", "k", "t", "ch", "sh", "ke", "te", "ol", "or"]
_CHAIN_MEDIALS = ["e", "ee", "o", "a", "ai", "ch", "sh", "k", "t", "ol"]
_CHAIN_SUFFIXES = ["y", "dy", "ey", "n", "in", "iin", "l", "r", "s", "al", "ol", "ar", "m", ""]
_CHAIN_SHORT_WORDS = ["y", "s", "d", "o", "r", "l", "ol", "or", "ar", "al", "dy", "ey", "am", "ot", "ok", "ch", "sh"]
_CHAIN_END_TO_GROUP = {"y": 0, "d": 0, "n": 1, "l": 2, "r": 3, "s": 3}

_MORPH_ENDINGS: dict[str, tuple[str, ...]] = {
    "latin": (
        "orum", "arum", "ibus", "atur", "etur", "ntur", "erat", "erant", "isse",
        "mus", "tis", "tur", "rum", "bus", "que", "ium", "ion", "ant", "ent",
        "unt", "ere", "are", "ire", "um", "us", "is", "em", "am", "ae", "os",
        "as", "er", "nt", "et", "it", "at", "es", "en", "in", "on", "a", "e",
        "i", "o", "u", "s", "t", "m", "n", "r",
    ),
    "finnish": (
        "ssaan", "llaan", "staan", "hansa", "kseen", "mahan", "sehen", "ltaan",
        "ssa", "ssä", "sta", "stä", "lla", "llä", "lta", "ltä", "lle", "ksi",
        "tta", "ttä", "nsa", "nsä", "hin", "hun", "hen", "hon", "hyn", "hän",
        "nen", "sen", "set", "sia", "siä", "vat", "vät", "nut", "nyt", "isi",
        "ni", "si", "na", "nä", "ta", "tä", "an", "än", "en", "in", "on", "un",
        "yn", "aa", "ää", "a", "ä", "e", "i", "o", "ö", "u", "y", "n", "t", "s",
    ),
}


def gen_morph_shorthand_cipher(
    source_words: Sequence[str],
    seed: int = 42,
    language: str = "latin",
    scribal_rules: bool = True,
) -> tuple[list[str], list[list[str]]]:
    """Syntactic stem-and-ending shorthand cipher preserving natural-language word boundaries."""
    rng = np.random.default_rng(seed)
    src = _prepare_source_words(source_words, TARGET_WORDS)
    endings = _MORPH_ENDINGS.get(language, _MORPH_ENDINGS["latin"])

    splits: list[tuple[str, str]] = []
    for w in src:
        matched = ""
        for end in endings:
            if len(w) > len(end) + 1 and w.endswith(end):
                matched = end
                break
        splits.append((w[: -len(matched)] if matched else w, matched))

    stem_freq = [s for s, _ in Counter(st for st, _ in splits).most_common()]
    end_freq = [e for e, _ in Counter(en for _, en in splits).most_common()]

    p_blocks = ["", "o", "ch", "sh", "qo", "ok", "ot", "d", "qok", "qot", "cth", "cph", "s", "lk", "p"]
    c_blocks = ["e", "ee", "a", "ai", "aii", "o", "eo", "ol", "or", "al", "ar", "ch", "sh", "k", "t", "ke", "te", "che", "she", "oke", "ote"]
    m_blocks = ["", "e", "ee", "o", "a", "ai", "ch", "sh", "k", "t", "ol", "or", "ke", "te", "che", "she"]

    by_len: dict[int, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for p in p_blocks:
        for c in c_blocks:
            for m in m_blocks:
                st = p + c + m
                if 1 <= len(st) <= 8 and st not in seen:
                    seen.add(st)
                    by_len[len(st)].append(st)
    for p in p_blocks[1:]:
        for c1 in c_blocks[:12]:
            for c2 in c_blocks[:10]:
                st = p + c1 + c2
                if 4 <= len(st) <= 8 and st not in seen:
                    seen.add(st)
                    by_len[len(st)].append(st)

    for bucket in by_len.values():
        rng.shuffle(bucket)

    ptrs: dict[int, int] = defaultdict(int)

    def take_stem(target_l: int) -> str:
        for dl in (0, 1, -1, 2, -2, 3):
            cand_l = target_l + dl
            if cand_l in by_len and ptrs[cand_l] < len(by_len[cand_l]):
                val = by_len[cand_l][ptrs[cand_l]]
                ptrs[cand_l] += 1
                return val
        return "choke"

    stem_map: dict[str, str] = {}
    bell_hi = [1, 2, 3, 4, 5]
    bell_hi_p = [0.06, 0.16, 0.30, 0.32, 0.16]
    bell_lo = [2, 3, 4, 5, 6, 7]
    bell_lo_p = [0.05, 0.18, 0.30, 0.26, 0.15, 0.06]
    for rank, st in enumerate(stem_freq):
        tl = int(rng.choice(bell_hi, p=bell_hi_p)) if rank < 350 else int(rng.choice(bell_lo, p=bell_lo_p))
        stem_map[st] = take_stem(tl)

    suffs = ["y", "dy", "n", "in", "iin", "l", "r", "s", "ey", "ol", "or", "al", "ar", "m", ""]
    end_map = {e: suffs[i % len(suffs)] for i, e in enumerate(end_freq)}
    lig_map = {"y": "q", "d": "q", "n": "c", "l": "o", "r": "a", "s": "a"}

    words: list[str] = []
    wpl = DEFAULT_WORDS_PER_LINE
    for idx, (st, en) in enumerate(splits):
        w = stem_map[st] + end_map[en]
        pos_in_line = idx % wpl
        if scribal_rules:
            if pos_in_line > 0 and rng.random() < 0.28:
                lp = lig_map.get(words[-1][-1])
                if lp and len(w) >= 3:
                    w = lp + w[1:]
            if pos_in_line == 0 and rng.random() < 0.08:
                w = "p" + (w[1:] if len(w) >= 3 else w)
            elif pos_in_line == wpl - 1 and rng.random() < 0.13:
                w = (w[:-1] + "m") if len(w) >= 2 else (w + "m")
        words.append(w)

    return words, _chunk_lines(words, wpl)


def gen_morph_shorthand_finnish(
    source_words: Sequence[str],
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Syntactic morphological shorthand cipher on Finnish plaintext."""
    return gen_morph_shorthand_cipher(source_words, seed=seed, language="finnish", scribal_rules=True)


def gen_chained_markov_grille(
    n_words: int = TARGET_WORDS,
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """15th-century hand-executable chained Markov-slot grille with line-reset coupling."""
    rng = np.random.default_rng(seed)
    wpl = DEFAULT_WORDS_PER_LINE
    n_sections = 2
    zipf_s = 1.24
    chain_prob = 0.45
    copy_prob = 0.025
    mutate_prob = 0.92
    exact_rep_prob = 0.006
    suppress_p = 0.92
    novel_rate = 0.22
    line_start_p_prob = 0.08
    line_end_m_prob = 0.13

    sec_base_pw = [
        np.array([0.05, 0.04, 0.03, 0.22, 0.14, 0.10, 0.08, 0.12, 0.10, 0.04, 0.03, 0.025, 0.005, 0.02]),
        np.array([0.16, 0.14, 0.10, 0.14, 0.14, 0.08, 0.06, 0.06, 0.04, 0.03, 0.02, 0.015, 0.005, 0.01]),
    ]
    sec_base_cw = [
        np.array([0.10, 0.06, 0.11, 0.12, 0.10, 0.12, 0.05, 0.06, 0.05, 0.05, 0.04, 0.03, 0.03, 0.04, 0.04]),
        np.array([0.18, 0.14, 0.05, 0.06, 0.05, 0.08, 0.06, 0.08, 0.06, 0.06, 0.05, 0.05, 0.04, 0.02, 0.02]),
    ]
    sec_base_sw = [
        np.array([0.15, 0.04, 0.04, 0.13, 0.10, 0.11, 0.12, 0.10, 0.05, 0.04, 0.04, 0.03, 0.01, 0.04]),
        np.array([0.21, 0.25, 0.12, 0.06, 0.04, 0.04, 0.06, 0.05, 0.04, 0.04, 0.03, 0.02, 0.01, 0.03]),
    ]

    def sample_word(
        pw: np.ndarray,
        cw: np.ndarray,
        sw: np.ndarray,
        forced_pref: str | None = None,
        target_len: int | None = None,
    ) -> str:
        if target_len == 1 and forced_pref is None:
            return _CHAIN_SHORT_WORDS[int(rng.integers(0, 6))]
        best_w: str | None = None
        best_diff = 99
        tries = 8 if target_len is not None else 1
        for _ in range(tries):
            p = forced_pref if forced_pref is not None else _CHAIN_PREFIXES[int(rng.choice(len(_CHAIN_PREFIXES), p=pw))]
            c = _CHAIN_CORES[int(rng.choice(len(_CHAIN_CORES), p=cw))]
            need_med = (target_len is not None and target_len >= 6) or (target_len is None and rng.random() < 0.35)
            m = _CHAIN_MEDIALS[int(rng.integers(0, len(_CHAIN_MEDIALS)))] if need_med else ""
            if target_len is not None and target_len >= 8:
                m = m + _CHAIN_MEDIALS[int(rng.integers(0, 8))]
            s = _CHAIN_SUFFIXES[int(rng.choice(len(_CHAIN_SUFFIXES), p=sw))]
            w = p + c + m + s
            if not w or len(w) > 10:
                continue
            if target_len is None:
                return w
            d = abs(len(w) - target_len)
            if d < best_diff:
                best_diff = d
                best_w = w
                if d == 0:
                    break
        return best_w or "chedy"

    bell_lens = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    lex_lp = [0.035, 0.070, 0.105, 0.180, 0.235, 0.185, 0.115, 0.055, 0.020]
    nov_lp = [0.005, 0.020, 0.075, 0.155, 0.240, 0.230, 0.155, 0.085, 0.035]

    avg_pw = 0.5 * (sec_base_pw[0] + sec_base_pw[1])
    avg_cw = 0.5 * (sec_base_cw[0] + sec_base_cw[1])
    avg_sw = 0.5 * (sec_base_sw[0] + sec_base_sw[1])

    shared_core = list(_CHAIN_SHORT_WORDS)
    seen_sh = set(shared_core)
    while len(shared_core) < 55:
        tl = int(rng.choice([2, 3, 4, 5, 6], p=[0.12, 0.20, 0.30, 0.26, 0.12]))
        w = sample_word(avg_pw, avg_cw, avg_sw, target_len=tl)
        if w not in seen_sh:
            seen_sh.add(w)
            shared_core.append(w)

    sec_weights: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    sec_lexicons: list[list[str]] = []
    sec_group_lex: list[dict[int, list[str]]] = []

    lex_size = 520
    ranks = np.arange(1, lex_size + 1, dtype=float)
    z_w = 1.0 / ((ranks + 2.6) ** zipf_s)
    z_cdf = np.cumsum(z_w / z_w.sum())
    z_cdf[-1] = 1.0

    for sec in range(n_sections):
        pw = rng.dirichlet(sec_base_pw[sec % 2] * 35.0)
        cw = rng.dirichlet(sec_base_cw[sec % 2] * 35.0)
        sw = rng.dirichlet(sec_base_sw[sec % 2] * 35.0)
        sec_weights.append((pw, cw, sw))

        pool = list(shared_core)
        seen = set(pool)
        att = 0
        while len(pool) < lex_size and att < 30000:
            att += 1
            tl = int(rng.choice(bell_lens, p=lex_lp))
            w = sample_word(pw, cw, sw, target_len=tl)
            if w not in seen:
                seen.add(w)
                pool.append(w)
        keys = [len(w) + rng.normal(0.0, 3.2) for w in pool]
        sec_lexicons.append([pool[int(i)] for i in np.argsort(keys)])

        g_lexes: dict[int, list[str]] = {}
        non_one_p = [x / (1.0 - lex_lp[0]) for x in lex_lp[1:]]
        for g, g_prefs in _CHAIN_PREFIX_GROUPS.items():
            g_pool = [w for w in shared_core if any(w.startswith(fp) for fp in g_prefs)]
            g_seen = set(g_pool)
            att = 0
            while len(g_pool) < 130 and att < 12000:
                att += 1
                fp = g_prefs[int(rng.integers(0, len(g_prefs)))]
                tl = int(rng.choice(bell_lens[1:], p=non_one_p))
                w = sample_word(pw, cw, sw, forced_pref=fp, target_len=tl)
                if w not in g_seen:
                    g_seen.add(w)
                    g_pool.append(w)
            gk = [len(w) + rng.normal(0.0, 3.2) for w in g_pool]
            g_lexes[g] = [g_pool[int(i)] for i in np.argsort(gk)]
        sec_group_lex.append(g_lexes)

    g_ranks = np.arange(1, 131, dtype=float)
    g_zw = 1.0 / ((g_ranks + 2.4) ** zipf_s)
    g_cdf = np.cumsum(g_zw / g_zw.sum())
    g_cdf[-1] = 1.0

    start_mut, mid_mut, end_mut = list("qocsdkt"), list("eoaihkted"), list("ynlrs")

    def mut1(w: str) -> str:
        pos = int(rng.integers(0, len(w)))
        pool = start_mut if pos == 0 else (end_mut if pos == len(w) - 1 else mid_mut)
        ch = pool[int(rng.integers(0, len(pool)))]
        if ch == w[pos]:
            ch = pool[(pool.index(ch) + 1) % len(pool)]
        return w[:pos] + ch + w[pos + 1 :]

    sec_block = max(1, min(n_words, 20000) // n_sections)
    words: list[str] = []
    for t in range(n_words):
        sec = (t // sec_block) % n_sections
        pw, cw, sw = sec_weights[sec]
        lex = sec_lexicons[sec]
        pos_in_line = t % wpl

        r = rng.random()
        intentional_exact = False
        if t > 0 and r < exact_rep_prob:
            w = words[-1]
            intentional_exact = True
        elif t > 0 and r < exact_rep_prob + copy_prob:
            if rng.random() < 0.60:
                src = words[-1]
            else:
                win = min(t, 20)
                src = words[t - 1 - min(win - 1, int(rng.exponential(4.5)))]
            w = mut1(src) if rng.random() < mutate_prob else src
        elif r < exact_rep_prob + copy_prob + novel_rate:
            tl = int(rng.choice(bell_lens, p=nov_lp))
            if pos_in_line > 0 and rng.random() < chain_prob and tl >= 2:
                g = _CHAIN_END_TO_GROUP.get(words[-1][-1], 1)
                fp = _CHAIN_PREFIX_GROUPS[g][int(rng.integers(0, len(_CHAIN_PREFIX_GROUPS[g])))]
                w = sample_word(pw, cw, sw, forced_pref=fp, target_len=tl)
            else:
                w = sample_word(pw, cw, sw, target_len=tl)
        else:
            if pos_in_line > 0 and rng.random() < chain_prob:
                g = _CHAIN_END_TO_GROUP.get(words[-1][-1], 1)
                glex = sec_group_lex[sec][g]
                w = glex[min(len(glex) - 1, int(np.searchsorted(g_cdf, rng.random())))]
            else:
                w = lex[min(len(lex) - 1, int(np.searchsorted(z_cdf, rng.random())))]

        if not intentional_exact and t > 0 and w == words[-1] and rng.random() < suppress_p:
            idx = min(len(lex) - 1, int(np.searchsorted(z_cdf, rng.random())))
            if lex[idx] == words[-1]:
                idx = (idx + 1) % len(lex)
            w = lex[idx]

        if pos_in_line == 0 and rng.random() < line_start_p_prob:
            w = "p" + (w[1:] if len(w) >= 3 else w)
        elif pos_in_line == wpl - 1 and rng.random() < line_end_m_prob:
            w = (w[:-1] + "m") if len(w) >= 2 else (w + "m")

        words.append(w)

    return words, _chunk_lines(words, wpl)


ALL_GENERATORS: dict[str, tuple[str, Callable[..., tuple[list[str], list[list[str]]]]]] = {
    "monoalphabetic_cipher": ("latin", gen_monoalphabetic_cipher),
    "vigenere_cipher": ("latin", gen_vigenere_cipher),
    "naibbe_cipher_latin": ("latin", gen_naibbe_cipher),
    "naibbe_cipher_italian": ("italian", gen_naibbe_cipher),
    "word_nomenclature": ("latin", gen_word_nomenclature),
    "morph_shorthand_latin": ("latin", gen_morph_shorthand_cipher),
    "morph_shorthand_finnish": ("finnish", gen_morph_shorthand_finnish),
    "cardan_grille_single": ("standalone", gen_cardan_grille_single),
    "cardan_grille_multisection": ("standalone", gen_cardan_grille_multisection),
    "self_citation_hoax": ("standalone", gen_self_citation_hoax),
    "chained_markov_grille": ("standalone", gen_chained_markov_grille),
}
