"""Superscript and subscript character ranges, carried in ``Element.meta``.

An extractor that sees a run of raised or lowered text (HTML ``<sup>`` /
``<sub>``, a DOCX run set superscript, a smaller PDF span above or below the
line's baseline) records where it sits in the element's ``text`` and leaves the
text itself verbatim: ``satisfactory2`` stays ``satisfactory2``, with
``meta["superscript"] = "12-13"``. What a mark means (a footnote marker, an
exponent, an ordinal) is a downstream decision (``process/normalise.py``).

Ranges are half-open ``start-end`` pairs of string indices into ``text``,
sorted, merged where they touch, trimmed of whitespace, joined by commas.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

SUPERSCRIPT = "superscript"
SUBSCRIPT = "subscript"
MARK_KEYS = (SUPERSCRIPT, SUBSCRIPT)

Range = tuple[int, int]

_WS = re.compile(r"\s+")


def encode_ranges(ranges: Iterable[Range]) -> str:
    return ",".join(f"{start}-{end}" for start, end in ranges)


def decode_ranges(value: str | None) -> list[Range]:
    """The ranges a ``meta`` value holds; an empty or missing value holds none."""
    out: list[Range] = []
    for part in (value or "").split(","):
        start, sep, end = part.strip().partition("-")
        if sep and start.isdigit() and end.isdigit() and int(start) < int(end):
            out.append((int(start), int(end)))
    return out


def tidy_ranges(text: str, ranges: Iterable[Range]) -> list[Range]:
    """*ranges* clipped to *text*, trimmed of whitespace, sorted and merged."""
    trimmed: list[Range] = []
    for start, end in ranges:
        start, end = max(0, start), min(len(text), end)
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            trimmed.append((start, end))
    merged: list[Range] = []
    for start, end in sorted(trimmed):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def marks_meta(text: str, marks: dict[str, list[Range]]) -> dict[str, str]:
    """The ``meta`` entries for *marks* over *text*; a key with no range is left out."""
    out: dict[str, str] = {}
    for key in MARK_KEYS:
        ranges = tidy_ranges(text, marks.get(key, ()))
        if ranges:
            out[key] = encode_ranges(ranges)
    return out


def shift_ranges(ranges: Iterable[Range], by: int) -> list[Range]:
    return [(start + by, end + by) for start, end in ranges]


def collapse_with_ranges(
    raw: str, marks: dict[str, list[Range]], *, collapse: bool = True,
) -> tuple[str, dict[str, list[Range]]]:
    """``_WS.sub(" ", raw).strip()`` (or ``raw.strip()`` without *collapse*), with
    each range moved onto the text that results.

    Every non-space character survives the collapse unchanged, so a range maps
    exactly through the positions of the non-space characters it covers.
    """
    pos: list[int] = [0] * (len(raw) + 1)
    parts: list[str] = []
    out_len = 0
    last = 0
    pieces = _WS.finditer(raw) if collapse else iter(())
    for match in pieces:
        for i in range(last, match.start()):
            pos[i] = out_len + i - last
        out_len += match.start() - last
        parts.append(raw[last:match.start()])
        for i in range(match.start(), match.end()):
            pos[i] = out_len
        parts.append(" ")
        out_len += 1
        last = match.end()
    for i in range(last, len(raw)):
        pos[i] = out_len + i - last
    parts.append(raw[last:])
    pos[len(raw)] = out_len + len(raw) - last
    text = "".join(parts)
    lead = len(text) - len(text.lstrip())
    text = text.strip()

    moved: dict[str, list[Range]] = {}
    for key, ranges in marks.items():
        kept: list[Range] = []
        for start, end in ranges:
            covered = [pos[i] - lead for i in range(max(0, start), min(len(raw), end)) if not raw[i].isspace()]
            if covered:
                kept.append((covered[0], covered[-1] + 1))
        moved[key] = tidy_ranges(text, kept)
    return text, moved
