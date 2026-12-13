"""Which cells of a native PDF table hold raised or lowered text.

A cell's ``value`` is the string the table finder builds from the characters in
its box, so a character range into it would index text this code did not
assemble. The cell's position is recorded instead, on the table element's
``meta``: ``superscript_cells`` / ``subscript_cells``, ``row:col`` pairs in the
element's own grid (``Cell.row`` / ``Cell.col``), comma-separated. The value is
unchanged; what the mark means is a downstream call, as for a text element
(``ingest/inline_marks.py``).

The test is the native text path's own (``extract._span_marks``), run over the
part of each line that falls in one cell, so a cell's body size is its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from womblex.ingest.extract import _span_marks
from womblex.ingest.inline_marks import SUBSCRIPT, SUPERSCRIPT
from womblex.ingest.pdf.types import Block, Matrix, Rect, Span

SUPERSCRIPT_CELLS = "superscript_cells"
SUBSCRIPT_CELLS = "subscript_cells"

Grid = Sequence[Sequence[Rect | None]]


def _cell_of(span: Span, grid: Grid, matrix: Matrix | None) -> tuple[int, int] | None:
    box = span.bbox.transform(matrix) if matrix is not None else span.bbox
    cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell is not None and cell.x0 <= cx <= cell.x1 and cell.y0 <= cy <= cell.y1:
                return r, c
    return None


def encode_cells(cells: Iterable[tuple[int, int]]) -> str:
    return ",".join(f"{r}:{c}" for r, c in sorted(set(cells)))


def decode_cells(value: str | None) -> list[tuple[int, int]]:
    """The ``(row, col)`` pairs a ``meta`` value holds; an empty or missing value holds none."""
    out: list[tuple[int, int]] = []
    for part in (value or "").split(","):
        row, sep, col = part.strip().partition(":")
        if sep and row.isdigit() and col.isdigit():
            out.append((int(row), int(col)))
    return out


def cell_marks(blocks: Iterable[Block], grid: Grid, matrix: Matrix | None = None) -> dict[str, str]:
    """``meta`` naming the cells of *grid* that hold a raised or lowered span.

    *blocks* are the page's ``text_dict()``, in unrotated page space; *grid* is
    the finder's cell boxes in the displayed frame, *matrix* the page's
    ``rotation_matrix`` when it is rotated. A key with no cell is left out.
    """
    found: dict[str, set[tuple[int, int]]] = {SUPERSCRIPT: set(), SUBSCRIPT: set()}
    for block in blocks:
        for line in block.lines:
            by_cell: dict[tuple[int, int], list[Span]] = {}
            for span in line.spans:
                cell = _cell_of(span, grid, matrix)
                if cell is not None:
                    by_cell.setdefault(cell, []).append(span)
            for cell, spans in by_cell.items():
                for mark in _span_marks(spans):
                    if mark is not None:
                        found[mark].add(cell)
    out: dict[str, str] = {}
    if found[SUPERSCRIPT]:
        out[SUPERSCRIPT_CELLS] = encode_cells(found[SUPERSCRIPT])
    if found[SUBSCRIPT]:
        out[SUBSCRIPT_CELLS] = encode_cells(found[SUBSCRIPT])
    return out
