"""Parsers for Voynich IVTFF 2.0 transliterations and plain-text corpora."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_FOLIO_HEADER_RE = re.compile(r"^<([a-zA-Z0-9]+)>\s+<!(.+?)>")
_META_KV_RE = re.compile(r"\$([A-Z])=([A-Za-z0-9?]+)")
_TEXT_LINE_RE = re.compile(r"^<([a-zA-Z0-9]+)\.[^,>]+,([^>]+)>\s+(.*)$")
_TEXT_LINE_FALLBACK_RE = re.compile(r"^<([a-zA-Z0-9]+)\.[^>]+>\s+(.*)$")
_INLINE_COMMENT_RE = re.compile(r"<![^>]*>")
_GAP_TAG_RE = re.compile(r"<[-~]>")
_ANGLE_TAG_RE = re.compile(r"<[^>]*>")
_ALT_READING_RE = re.compile(r"\[([^:\]]+):[^\]]+\]")
_HIGH_ASCII_RE = re.compile(r"@\d+;")
_WORD_SPLIT_RE = re.compile(r"[.,\s]+")
_NON_EVA_RE = re.compile(r"[^a-z]")
_UNICODE_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_EVA_COMPOUND_GLYPHS: tuple[tuple[str, str], ...] = (
    ("cth", "C"),
    ("cph", "P"),
    ("ckh", "K"),
    ("cfh", "F"),
    ("iii", "I"),
    ("ii", "J"),
    ("ee", "E"),
    ("ch", "H"),
    ("sh", "S"),
)


def collapse_eva_digraphs(words: list[str] | tuple[str, ...]) -> list[str]:
    """Collapse multi-letter EVA compound glyphs (ch, sh, ee, cth, etc.) to single symbols."""
    collapsed: list[str] = []
    for w in words:
        s = w
        for src, dst in _EVA_COMPOUND_GLYPHS:
            s = s.replace(src, dst)
        if s:
            collapsed.append(s)
    return collapsed


def collapse_eva_lines(lines: list[list[str]]) -> list[list[str]]:
    """Apply EVA compound-glyph collapse while preserving line boundaries."""
    return [collapse_eva_digraphs(ln) for ln in lines if ln]


def _clean_ivtff_line(text: str) -> list[str]:
    text = _INLINE_COMMENT_RE.sub("", text)
    text = _GAP_TAG_RE.sub(" ", text)
    text = _ANGLE_TAG_RE.sub("", text)
    text = text.replace("{", "").replace("}", "")
    text = _ALT_READING_RE.sub(r"\1", text)
    text = _HIGH_ASCII_RE.sub("", text)
    tokens: list[str] = []
    for raw_tok in _WORD_SPLIT_RE.split(text):
        clean = _NON_EVA_RE.sub("", raw_tok)
        if clean:
            tokens.append(clean)
    return tokens


def parse_voynich_ivtff(path: str | Path) -> dict[str, Any]:
    """Parse an IVTFF 2.0 Voynich transliteration file (e.g. ZL3b-n.txt).

    Returns a dictionary containing:
        - ``words``: flat list of all cleaned EVA tokens
        - ``lines``: list of lines, each a list of tokens
        - ``folios``: mapping ``folio_id -> list[str]``
        - ``folio_meta``: mapping ``folio_id -> dict[str, str]`` (``$I``, ``$L``, ``$H``, ...)
        - ``para_start_lines``: dict separating paragraph-start lines (``@P0``/``*P0``)
          from continuation lines (``+P0``), with keys ``start``, ``continuation``,
          ``start_tokens``, and ``continuation_tokens``.
    """
    folios: dict[str, list[str]] = {}
    folio_lines: dict[str, list[list[str]]] = {}
    folio_meta: dict[str, dict[str, str]] = {}
    all_lines: list[list[str]] = []
    all_words: list[str] = []
    para_start: list[list[str]] = []
    para_cont: list[list[str]] = []
    para_start_tokens: list[str] = []
    para_cont_tokens: list[str] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            m_folio = _FOLIO_HEADER_RE.match(line)
            if m_folio:
                fid = m_folio.group(1)
                folio_meta[fid] = dict(_META_KV_RE.findall(m_folio.group(2)))
                folios.setdefault(fid, [])
                folio_lines.setdefault(fid, [])
                continue

            tag = ""
            m_line = _TEXT_LINE_RE.match(line)
            if m_line:
                fid, tag, text = m_line.group(1), m_line.group(2).strip(), m_line.group(3)
            else:
                m_fb = _TEXT_LINE_FALLBACK_RE.match(line)
                if not m_fb:
                    continue
                fid, text = m_fb.group(1), m_fb.group(2)

            tokens = _clean_ivtff_line(text)
            if not tokens:
                continue

            folios.setdefault(fid, []).extend(tokens)
            folio_lines.setdefault(fid, []).append(tokens)
            all_lines.append(tokens)
            all_words.extend(tokens)

            if tag in ("@P0", "*P0"):
                para_start.append(tokens)
                para_start_tokens.extend(tokens)
            elif tag == "+P0":
                para_cont.append(tokens)
                para_cont_tokens.extend(tokens)

    return {
        "words": all_words,
        "lines": all_lines,
        "folios": folios,
        "folio_lines": folio_lines,
        "folio_meta": folio_meta,
        "para_start_lines": {
            "start": para_start,
            "continuation": para_cont,
            "start_tokens": para_start_tokens,
            "continuation_tokens": para_cont_tokens,
        },
    }


def _strip_gutenberg_boilerplate(text: str) -> str:
    start_idx = text.find("*** START OF")
    if start_idx != -1:
        newline_idx = text.find("\n", start_idx)
        text = text[newline_idx + 1 :] if newline_idx != -1 else text[start_idx + 12 :]
    end_idx = text.find("*** END OF")
    if end_idx != -1:
        text = text[:end_idx]
    return text


def parse_plain_text(
    path: str | Path,
    max_words: int = 38982,
    words_per_line: int = 8,
) -> dict[str, Any]:
    """Parse a plain-text corpus (alphabet-agnostic Unicode words).

    Preserves existing line breaks when the file contains reasonable line lengths
    (at least 10 non-empty lines with mean length between 3 and 25 words);
    otherwise chunks the word stream into fixed lines of ``words_per_line`` tokens.

    Returns ``{"words": list[str], "lines": list[list[str]]}``.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        raw_text = fh.read()

    text = _strip_gutenberg_boilerplate(raw_text)

    raw_lines: list[list[str]] = []
    for raw_line in text.splitlines():
        toks = _UNICODE_WORD_RE.findall(raw_line.lower())
        if toks:
            raw_lines.append(toks)

    use_existing_lines = False
    if len(raw_lines) >= 10:
        mean_len = sum(len(ln) for ln in raw_lines) / len(raw_lines)
        if 3.0 <= mean_len <= 25.0:
            use_existing_lines = True

    if use_existing_lines:
        words: list[str] = []
        lines: list[list[str]] = []
        for ln in raw_lines:
            if max_words is not None and len(words) >= max_words:
                break
            if max_words is not None and len(words) + len(ln) > max_words:
                trimmed = ln[: max_words - len(words)]
                if trimmed:
                    lines.append(trimmed)
                    words.extend(trimmed)
                break
            lines.append(ln)
            words.extend(ln)
    else:
        all_tokens = [tok for ln in raw_lines for tok in ln]
        words = all_tokens[:max_words] if max_words is not None else all_tokens
        step = max(1, int(words_per_line))
        lines = [words[i : i + step] for i in range(0, len(words), step)]

    return {
        "words": words,
        "lines": lines,
    }
