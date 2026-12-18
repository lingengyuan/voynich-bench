"""Deterministic, seeded Voynich Manuscript cipher and hoax contenders."""

from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import numpy as np

TARGET_WORDS = 38982
DEFAULT_WORDS_PER_LINE = 8

_EVA_ALPHABET = list("oeyhacdklrstnqipfgmb")
_BIJECTIVE_ALPHABET = list("abcdefghijklmnopqrstuvwxyz")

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


def gen_naibbe_slot_cipher(
    latin_words: Sequence[str],
    seed: int = 42,
) -> tuple[list[str], list[list[str]]]:
    """Greshko (2025)-inspired bigram/unigram homophonic slot-table cipher on Latin."""
    rng = np.random.default_rng(seed)
    src = _prepare_source_words(latin_words, TARGET_WORDS)
    stream = "".join(src)

    chunks: list[str] = []
    i = 0
    n_stream = len(stream)
    while i < n_stream and len(chunks) < TARGET_WORDS:
        step = 2 if (i + 1 < n_stream and rng.random() < 0.72) else 1
        chunks.append(stream[i : i + step])
        i += step

    full_pool = _build_slot_pool(rng)
    chunk_freq = [ch for ch, _ in Counter(chunks).most_common()]

    homophone_table: dict[str, tuple[str, str]] = {}
    ptr = 0
    for ch in chunk_freq:
        h1 = full_pool[ptr % len(full_pool)]
        h2 = full_pool[(ptr + 1) % len(full_pool)]
        homophone_table[ch] = (h1, h2)
        ptr += 2

    words: list[str] = []
    for ch in chunks:
        h1, h2 = homophone_table[ch]
        words.append(h1 if rng.random() < 0.70 else h2)

    words = words[:TARGET_WORDS]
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


ALL_GENERATORS: dict[str, tuple[str, Callable[..., tuple[list[str], list[list[str]]]]]] = {
    "monoalphabetic_cipher": ("latin", gen_monoalphabetic_cipher),
    "vigenere_cipher": ("latin", gen_vigenere_cipher),
    "naibbe_slot_cipher": ("latin", gen_naibbe_slot_cipher),
    "word_nomenclature": ("latin", gen_word_nomenclature),
    "cardan_grille_single": ("standalone", gen_cardan_grille_single),
    "cardan_grille_multisection": ("standalone", gen_cardan_grille_multisection),
    "self_citation_hoax": ("standalone", gen_self_citation_hoax),
}
