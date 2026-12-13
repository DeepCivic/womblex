"""OCR / native-text normalisation transforms (downstream cleaning op).

Extraction is **verbatim by policy** — whatever the producing extractor
emits lands on the element ``text`` unchanged (see CLAUDE.md and
``docs/decisions-dead-ends.md`` "Verbatim policy"). Systematic cleanup belongs to
*this* downstream op, never to a normalisation pass at the extraction
boundary.

This module is the pure-function core: each transform takes a string and
returns ``(new_text, n_changes)``. :func:`normalise_text` composes the
enabled transforms in a fixed order for one element's text. The per-stage
driver (:mod:`womblex.process.normalise_stage`) applies it across a shard
directory and writes a ``*.normalised_text.parquet`` sibling — a drop-in
text layer over the narrative elements, mirroring the ``clean_text``
sidecar the PII stage writes.

v1 scope (intra-element):

- :func:`normalise_unicode` — fold unicode whitespace (NBSP, en/em spaces,
  U+2028/9 separators) to ASCII space/newline and strip zero-width marks,
  BOM and stray control chars. Smart quotes / dashes are preserved.
- :func:`collapse_whitespace` — collapse runs of spaces/tabs to one and
  strip per-line trailing whitespace, without touching newlines.
- :func:`despace_page_marker` — heal sub-glyph-kerning ``3|P age`` footers
  (the documented native-text artefact) back to ``3|Page``.
- :func:`apply_substitutions` — literal replacements for known
  letterhead / font-map typos. Empty by default: corpus-driven, never
  hardcoded into core.
- :func:`drop_footnote_markers` — remove the raised runs the extractor
  recorded (``meta["superscript"]``), and the superscript digits a producer
  wrote as characters (``satisfactory²``, as an OCR engine does), that read as
  footnote markers, so ``satisfactory2`` reads ``satisfactory``. Off by default.

Deferred (cross-element, needs a reassembly join-hint): re-joining
redaction-induced paragraph breaks — the PDF text layer returns text either side of
a mid-paragraph redaction bar as separate blocks. See
``docs/decisions-dead-ends.md`` "Deferred / backlog".
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from womblex.ingest.inline_marks import tidy_ranges

# Horizontal-whitespace runs (never newlines — line structure is meaningful
# for page mapping and table rejoin). Collapsed to a single space; a lone tab
# counts because it changes, a lone space does not.
_INLINE_WS_RE = re.compile(r"[^\S\n]+")
# Trailing non-newline whitespace at the end of each line.
_TRAILING_WS_RE = re.compile(r"[^\S\n]+(?=\n|$)")

# Sub-glyph-kerning footer artefact: "P age" / "Pa ge" / "P a g e" → "Page".
# Anchored on the literal word so it can't despace arbitrary prose; matches
# the documented "3|P age" native-text footer case only.
_PAGE_MARKER_RE = re.compile(r"\bP\s*a\s*g\s*e\b", re.IGNORECASE)

# Unicode whitespace hygiene (see `normalise_unicode`). Visible unicode spaces
# fold to an ASCII space; line/paragraph separators fold to a newline;
# zero-width marks and the BOM are removed. Punctuation (smart quotes, em/en
# dashes, bullets) is deliberately NOT touched — it is valid, tokeniser-safe
# typography. The producing code points are kept explicit so the transform is
# auditable and the codebook can enumerate them.
_UC_SPACE = frozenset({
    0x00A0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006,
    0x2007, 0x2008, 0x2009, 0x200A, 0x202F, 0x205F, 0x3000,
})
_UC_NEWLINE = frozenset({0x2028, 0x2029})
_UC_REMOVE = frozenset({0x200B, 0x200C, 0x200D, 0xFEFF})  # zero-width / BOM


@dataclass
class NormaliseTransforms:
    """Which transforms run, in fixed compose order. Mirrors config toggles."""

    unicode_hygiene: bool = True
    collapse_whitespace: bool = True
    despace_page_marker: bool = True
    substitutions: dict[str, str] = field(default_factory=dict)
    footnote_markers: bool = False


def collapse_whitespace(text: str) -> tuple[str, int]:
    """Collapse inline whitespace runs and strip per-line trailing whitespace.

    Every horizontal-whitespace run (including a lone tab) becomes a single
    space; trailing whitespace is then stripped per line. Newlines are
    preserved — paragraph/line structure carries page-mapping and table
    semantics downstream. Only runs that actually change are counted, so
    already-clean text returns ``n_changes == 0``. Returns ``(text, n_changes)``.
    """
    count = 0

    def _collapse(m: re.Match[str]) -> str:
        nonlocal count
        if m.group(0) != " ":
            count += 1
        return " "

    def _strip(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return ""

    text = _INLINE_WS_RE.sub(_collapse, text)
    text = _TRAILING_WS_RE.sub(_strip, text)
    return text, count


def despace_page_marker(text: str) -> tuple[str, int]:
    """Heal the spaced-glyph ``P age`` footer artefact back to ``Page``.

    Preserves the case of the leading ``P``. Returns ``(text, n_changes)``.
    """
    def _repl(m: re.Match[str]) -> str:
        return "Page" if m.group(0)[0] == "P" else "page"

    return _PAGE_MARKER_RE.subn(_repl, text)


def normalise_unicode(text: str) -> tuple[str, int]:
    """Fold unicode whitespace to ASCII; strip stray control chars.

    Visible unicode spaces (NBSP, en/em spaces, ideographic space, …) become a
    single ASCII space; line/paragraph separators (U+2028/U+2029) become a
    newline; zero-width marks and the BOM are removed; other control chars
    (except newline/tab) are dropped. Punctuation such as smart quotes and
    em/en dashes is preserved — it is valid, tokeniser-safe typography.
    Returns ``(text, n_changes)`` counting each char folded or removed.
    """
    out: list[str] = []
    n = 0
    for ch in text:
        cp = ord(ch)
        if cp in _UC_SPACE:
            out.append(" ")
            n += 1
        elif cp in _UC_NEWLINE:
            out.append("\n")
            n += 1
        elif cp in _UC_REMOVE:
            n += 1
        elif ch in "\n\t" or unicodedata.category(ch)[0] != "C":
            out.append(ch)
        else:
            n += 1  # stray control char
    return "".join(out), n


def apply_substitutions(text: str, substitutions: dict[str, str]) -> tuple[str, int]:
    """Apply literal ``{find: replace}`` substitutions (longest find first).

    Longest-first avoids a shorter key shadowing a longer overlapping one.
    Returns ``(text, n_changes)`` where ``n_changes`` counts replacements.
    """
    n = 0
    for find in sorted(substitutions, key=len, reverse=True):
        if not find:
            continue
        count = text.count(find)
        if count:
            text = text.replace(find, substitutions[find])
            n += count
    return text, n

# Footnote markers (see `drop_footnote_markers`). What a raised run must be to
# read as one: a bare number or list of them (`1,2`, `1-3`), a bracketed number
# or letter, footnote symbols, or a single letter. The section sign is left out: a raised one is rare and it is
# kept out of this repository's text.
_NOTE_NUMBER = re.compile(r"\d{1,3}(?:[,–-]\d{1,3})*,?")
_NOTE_BRACKETED = re.compile(r"\[\d{1,3}\]|\(\d{1,3}\)|\([a-z]\)|[*†‡¶#]{1,3}")
_NOTE_LETTER = re.compile(r"[a-z]")
# A word's closing punctuation, which a marker may follow as it follows a letter.
_CLOSERS = frozenset(".,;:!?)]}%'\"’”…")
# A unit a raised 2 or 3 is the power of (`40 m2` is square metres, not a note).
_UNIT_BEFORE = re.compile(r"(?<![^\W\d_])(?:m|cm|mm|km|ft)$", re.IGNORECASE)
# A sign before a raised number makes it a power (`10⁻⁹`, written with a minus or a macron).
_EXPONENT_SIGNS = frozenset("⁻⁺ˉ")
_NUMBER_BEFORE = re.compile(r"[\d.,]+$")
# Superscript digits written as characters. No extractor records a range for
# them: the producer chose the character (PP-OCRv5 emits `²` for a raised 2 it
# reads as one, a DOCX may be typed with `¹`), so they are raised runs already.
_SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
# A comma between them is part of the run, as in a recorded list (`²,³` is `2,3`).
_SUPERSCRIPT_RUN = re.compile(f"[{_SUPERSCRIPT_DIGITS}]+(?:,[{_SUPERSCRIPT_DIGITS}]+)*")
_ASCII_DIGITS = str.maketrans(_SUPERSCRIPT_DIGITS, "0123456789")


def superscript_characters(text: str) -> list[tuple[int, int]]:
    """The ranges of *text* written in superscript digits."""
    return [m.span() for m in _SUPERSCRIPT_RUN.finditer(text)]


def _is_footnote_marker(text: str, start: int, end: int) -> bool:
    if start <= 0 or end > len(text):
        return False  # at a block's start it is a footnote's own label, which is kept
    mark, before = text[start:end].translate(_ASCII_DIGITS), text[start - 1]
    if before.isspace() or before in _EXPONENT_SIGNS or mark.strip("0") == "":
        return False  # no word to mark, a signed power, or a degree sign (no note is numbered 0)
    if _NOTE_BRACKETED.fullmatch(mark):
        return True
    word_end = before.isalpha() or before in _CLOSERS
    if _NOTE_LETTER.fullmatch(mark):
        return word_end  # after a digit it is an ordinal or a part (`1st`, `4a`)
    if not _NOTE_NUMBER.fullmatch(mark):
        return False
    if before.isdigit():
        # A power is short and raised over a short base (`10`, `2`); after a
        # longer number (`2020`, `597.0`), or three digits long, it is a note.
        base = _NUMBER_BEFORE.search(text, 0, start)
        return len(mark) > 2 or (base is not None and len(base.group()) > 2)
    if mark in ("2", "3") and _UNIT_BEFORE.search(text, 0, start):
        return False
    return word_end


def drop_footnote_markers(text: str, superscripts: Sequence[tuple[int, int]]) -> tuple[str, int]:
    """Remove each superscript range of *text* that reads as a footnote marker.

    *superscripts* are the extractor's ``meta["superscript"]`` ranges into
    *text* (``ingest/inline_marks.py``). A marker is footnote symbols, a
    bracketed number or letter, or a bare number, number list or letter raised
    directly after a word. A raised 2 or 3 after a unit (``m2``) and a short
    number over a short base (``106``, ten to the sixth) are powers, a letter after a digit is an ordinal
    or a part, and a raised number opening a block is a footnote's own label;
    those stay. A marker with a word straight after it (``agency)1is``) leaves a
    space; otherwise nothing.
    """
    out: list[str] = []
    last = n = 0
    for start, end in sorted(superscripts):
        if start < last or not _is_footnote_marker(text, start, end):
            continue
        after = text[end:end + 1]
        out.append(text[last:start] + (" " if after.isalnum() else ""))
        last = end
        n += 1
    out.append(text[last:])
    return "".join(out), n


def normalise_text(
    text: str, kind: str, transforms: NormaliseTransforms,
    superscripts: Sequence[tuple[int, int]] = (),
) -> tuple[str, int]:
    """Apply the enabled transforms to one element's text in fixed order.

    ``kind`` is the element kind (``ElementKind``); ``despace_page_marker``
    only fires on page-furniture kinds (``footer`` / ``header``) where the
    spaced-glyph artefact occurs, so it can't damage body prose containing
    the word "page". *superscripts* are the element's raised ranges, read by
    ``footnote_markers`` first, while they still index *text*, together with
    the superscript digits *text* is written in.
    """
    if not text:
        return text, 0

    total = 0
    if transforms.footnote_markers:
        raised = tidy_ranges(text, [*superscripts, *superscript_characters(text)])
        if raised:
            text, n = drop_footnote_markers(text, raised)
            total += n
    if transforms.unicode_hygiene:
        text, n = normalise_unicode(text)
        total += n
    if transforms.substitutions:
        text, n = apply_substitutions(text, transforms.substitutions)
        total += n
    if transforms.despace_page_marker and kind in ("footer", "header"):
        text, n = despace_page_marker(text)
        total += n
    if transforms.collapse_whitespace:
        text, n = collapse_whitespace(text)
        total += n
    return text, total


__all__ = [
    "NormaliseTransforms",
    "apply_substitutions",
    "collapse_whitespace",
    "despace_page_marker",
    "drop_footnote_markers",
    "normalise_text",
    "normalise_unicode",
    "superscript_characters",
]
