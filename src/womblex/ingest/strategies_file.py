"""Extraction strategies for non-PDF file formats.

Covers DOCX, plain text, and a non-textual fallback. The
``SpreadsheetExtractor`` lives in ``spreadsheet.py``.

Each strategy emits an ordered element stream
(``ExtractionResult.elements``) and a single concatenated
``PageResult`` so downstream consumers that still read ``pages`` /
``full_text`` keep working without change.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from womblex.ingest.elements import Cell, Element, ElementKind
from womblex.ingest.extract import (
    ExtractionMetadata,
    ExtractionResult,
    PageResult,
)
from womblex.ingest.inline_marks import SUBSCRIPT, SUPERSCRIPT, Range, marks_meta

if TYPE_CHECKING:
    from collections.abc import Iterator

    from womblex.ingest.pdf.types import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------


class DocxExtractor:
    """Extract elements from a Word document in document order.

    Paragraphs and tables are interleaved as they appear in the source
    body — required for budget-statement / portfolio-document style
    files where prose and tables alternate and downstream consumers
    care which table follows which paragraph.

    A run set superscript or subscript keeps its text in place; its range is
    recorded on the paragraph's ``meta`` (``ingest/inline_marks.py``).
    """

    def extract_path(self, path: Path) -> ExtractionResult:
        try:
            from docx import Document
            from docx.oxml.ns import qn
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError:
            return _docx_error("python-docx not installed; cannot extract DOCX.")

        try:
            doc = Document(str(path))
        except Exception as e:
            return _docx_error(f"Failed to read DOCX: {e}")

        # python-docx returns paragraphs and tables in separate collections
        # that omit anything inside a content control, so the body is walked
        # as XML (descending into ``w:sdtContent``) and each block wrapped.
        elements: list[Element] = []
        order = 0
        for child in _body_blocks(doc.element.body, qn):
            if child.tag == qn("w:p"):
                para = Paragraph(child, doc._body)
                if not para.text.strip():
                    continue
                kind = cast("ElementKind", (
                    "heading"
                    if para.style and "heading" in para.style.name.lower()
                    else "paragraph"
                ))
                elements.append(Element(
                    order=order, kind=kind, extractor="docx",
                    text=para.text, confidence=0.9, meta=_run_marks(para),
                ))
                order += 1
            elif child.tag == qn("w:tbl"):
                tbl = Table(child, doc._body)
                cells: list[Cell] = []
                for row_idx, row in enumerate(tbl.rows):
                    for col_idx, cell in enumerate(row.cells):
                        cells.append(Cell(row=row_idx, col=col_idx, value=cell.text))
                header_rows = _docx_header_rows(tbl, qn) if cells else []
                elements.append(Element(
                    order=order, kind="table", extractor="docx",
                    cells=cells, header_rows=header_rows, confidence=0.85,
                ))
                order += 1

        page_text = "\n\n".join(e.text for e in elements if e.text)
        return ExtractionResult(
            pages=[PageResult(page_number=0, text=page_text, method="docx")],
            elements=elements,
            method="docx",
            metadata=ExtractionMetadata(
                extraction_strategy="docx",
                confidence=0.9,
                processing_time=0.0,
                page_count=1,
                text_coverage=1.0 if page_text else 0.0,
            ),
        )


def _run_marks(para: Any) -> dict[str, str]:
    """``meta`` for *para*'s superscript and subscript runs, offsets into ``para.text``.

    Empty where the runs do not join to exactly that text (content python-docx
    reads another way), so a range never points at the wrong characters.
    """
    from docx.text.run import Run

    marks: dict[str, list[Range]] = {}
    pieces: list[str] = []
    pos = 0
    for item in para.iter_inner_content():
        for run in [item] if isinstance(item, Run) else item.runs:
            text = run.text
            key = _vertical(run)
            if key and text:
                marks.setdefault(key, []).append((pos, pos + len(text)))
            pieces.append(text)
            pos += len(text)
    if not marks or "".join(pieces) != para.text:
        return {}
    return marks_meta(para.text, marks)


def _vertical(run: Any) -> str | None:
    """A run's vertical alignment: its own, else its character style's, else that style's base's."""
    fonts = [run.font]
    style = run.style
    while style is not None:
        fonts.append(style.font)
        style = style.base_style
    for font in fonts:
        if font.superscript:
            return SUPERSCRIPT
        if font.subscript:
            return SUBSCRIPT
        if font.superscript is False or font.subscript is False:
            return None  # set to the baseline here, whatever a style says
    return None


def _body_blocks(parent: object, qn: object) -> Iterator[Any]:
    """Paragraph and table XML elements under *parent*, in order, through content controls."""
    sdt, content = qn("w:sdt"), qn("w:sdtContent")  # type: ignore[operator]
    for child in parent.iterchildren():  # type: ignore[attr-defined]
        if child.tag == sdt:
            for inner in child.iterchildren(content):
                yield from _body_blocks(inner, qn)
        else:
            yield child


def _docx_header_rows(tbl: object, qn: object) -> list[int]:
    """Header row indices for a Word table, from the ``w:tblHeader`` property.

    Word marks every row of a header band with ``w:tblHeader`` (the "repeat as
    header row at the top of each page" property) — an *authored* declaration,
    not a heuristic, so a two-row hierarchical header (``Budget`` over
    ``$'000`` / ``%``) is recoverable without guessing. Only the leading
    contiguous run of declared rows is taken as the header: a stray
    ``tblHeader`` deeper in the body (Word occasionally sets it on a mid-table
    repeat row) does not fold arbitrary data rows into the header band.

    Falls back to ``[0]`` when no row declares the property, preserving the
    single-header-row behaviour every existing DOCX table relies on.
    """
    header_tag = qn("w:tblHeader")  # type: ignore[operator]
    trpr_tag = qn("w:trPr")  # type: ignore[operator]
    header_rows: list[int] = []
    for row_idx, row in enumerate(tbl.rows):  # type: ignore[attr-defined]
        trpr = row._tr.find(trpr_tag)
        if trpr is not None and trpr.find(header_tag) is not None:
            header_rows.append(row_idx)
            continue
        break  # only the leading contiguous run of header rows counts
    return header_rows or [0]


def _docx_error(msg: str) -> ExtractionResult:
    return ExtractionResult(
        pages=[], method="docx", error=msg,
        metadata=ExtractionMetadata(
            extraction_strategy="docx",
            confidence=0.0, processing_time=0.0,
            page_count=0, text_coverage=0.0,
        ),
    )


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------


class TextExtractor:
    """Plain text passthrough. One paragraph element per blank-line-separated block."""

    def extract_path(self, path: Path) -> ExtractionResult:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="latin-1")

        blocks = [b for b in text.split("\n\n") if b.strip()]
        elements = [
            Element(order=i, kind="paragraph", extractor="text", text=b, confidence=1.0)
            for i, b in enumerate(blocks)
        ]
        return ExtractionResult(
            pages=[PageResult(page_number=0, text=text, method="text")],
            elements=elements,
            method="text",
            metadata=ExtractionMetadata(
                extraction_strategy="text",
                confidence=1.0,
                processing_time=0.0,
                page_count=1,
                text_coverage=1.0 if text.strip() else 0.0,
            ),
        )


# ---------------------------------------------------------------------------
# Non-textual fallback
# ---------------------------------------------------------------------------


class NonTextualExtractor:
    """Placeholder for documents that cannot be extracted — flags for manual review."""

    def extract(self, doc: Document) -> ExtractionResult:
        return ExtractionResult(
            pages=[], method="non_textual",
            error="Document flagged as non-textual; requires manual review.",
            metadata=ExtractionMetadata(
                extraction_strategy="non_textual",
                confidence=0.0,
                processing_time=0.0,
                page_count=len(doc),
                text_coverage=0.0,
            ),
        )
