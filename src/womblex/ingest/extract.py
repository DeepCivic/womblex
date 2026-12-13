"""Text extraction strategies for different document types.

Each strategy implements the ExtractionStrategy protocol and returns
an ExtractionResult with per-page text, structured content, and metadata.
Output is designed to map directly to the Parquet output schema.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from womblex.ingest.detect import DocumentProfile, DocumentType
from womblex.ingest.elements import Cell, Element, FieldEntry  # noqa: F401 (re-exported)
from womblex.ingest.inline_marks import SUBSCRIPT, SUPERSCRIPT, Range, marks_meta, shift_ranges
from womblex.ingest.views import (  # re-exported for back-compat
    ExtractionMetadata,  # noqa: F401
    ExtractionResult,
    FormField,  # noqa: F401
    ImageData,
    PageResult,
    Position,
    TableData,
    TextBlock,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from womblex.ingest.layout_step import LayoutSettings
    from womblex.ingest.pdf.types import Document, FoundTable, Page, Rect, Span

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class ExtractionStrategy(Protocol):
    """Protocol for document extraction strategies (PDF-based)."""

    def extract(self, doc: Document) -> ExtractionResult: ...


class PathExtractionStrategy(Protocol):
    """Protocol for file-path-based extraction (DOCX, spreadsheet, text)."""

    def extract_path(self, path: Path) -> ExtractionResult | list[ExtractionResult]: ...


# ---------------------------------------------------------------------------
# Utility helpers shared by strategies
# ---------------------------------------------------------------------------


def _text_coverage(pages: list[PageResult]) -> float:
    """Fraction of pages with meaningful text (>50 chars)."""
    if not pages:
        return 0.0
    filled = sum(1 for p in pages if len(p.text.strip()) > 50)
    return filled / len(pages)


def _page_to_gray(page: Page, dpi: int = 150) -> np.ndarray:
    """Render a page to a grayscale numpy array."""
    import cv2

    return cv2.cvtColor(page.render(dpi=dpi), cv2.COLOR_RGB2GRAY)


def _avg_ocr_confidence(results: list[tuple], *, scale: float = 1.0) -> float:
    """Mean confidence across non-empty OCR results.

    `results` is an EasyOCR-style ``(bbox, text, confidence)`` list.
    ``scale=1`` returns 0–1; ``scale=100`` returns 0–100.
    """
    confs = [float(r[2]) for r in results if r[1].strip()]
    if not confs:
        return 0.0
    return (sum(confs) / len(confs)) * scale


def _normalise_rect(rect: Rect, page_width: float, page_height: float) -> Position:
    """Convert a `Rect` to normalised 0-1 coordinates."""
    return Position(
        x=rect.x0 / page_width if page_width else 0.0,
        y=rect.y0 / page_height if page_height else 0.0,
        width=(rect.x1 - rect.x0) / page_width if page_width else 0.0,
        height=(rect.y1 - rect.y0) / page_height if page_height else 0.0,
    )


def _cell_boxes(tbl: FoundTable, page_width: float, page_height: float) -> dict[tuple[int, int], Position]:
    """The finder's per-cell rectangles, normalised, keyed by (row, col)."""
    return {
        (r, c): _normalise_rect(box, page_width, page_height)
        for r, row in enumerate(tbl.cell_boxes)
        for c, box in enumerate(row)
        if box is not None
    }


def _normalise_bbox(
    bbox: tuple[float, float, float, float], page_width: float, page_height: float
) -> Position:
    """Convert (x0, y0, x1, y1) to normalised 0-1 coordinates."""
    x0, y0, x1, y1 = bbox
    return Position(
        x=x0 / page_width if page_width else 0.0,
        y=y0 / page_height if page_height else 0.0,
        width=(x1 - x0) / page_width if page_width else 0.0,
        height=(y1 - y0) / page_height if page_height else 0.0,
    )


def _count_blocks_in_bbox(page: Page, bbox: Rect) -> int:
    """Count `text_dict` text blocks whose centre falls inside ``bbox``.

    Used as a cross-check against the page's `find_tables` over-firing: a
    real table has at least one natural text block per row (each cell row
    is its own paragraph in the page's block decomposition), while a prose-as-
    table over-claims rows by carving sub-block whitespace into pseudo-
    rows. The block count here is therefore a structural ceiling on how
    many real rows the table region can contain.
    """
    count = 0
    for block in page.text_dict():
        if block.kind != "text":
            continue
        cx, cy = (block.bbox.x0 + block.bbox.x1) / 2, (block.bbox.y0 + block.bbox.y1) / 2
        if bbox.x0 <= cx <= bbox.x1 and bbox.y0 <= cy <= bbox.y1:
            count += 1
    return count


def _find_native_tables(
    page: Page,
) -> list[tuple[TableData, Rect, list[list]]]:
    """Detect tables and return ``(TableData, bbox_rect, cells)`` per hit.

    The bbox lets the caller exclude table regions from prose emission;
    the raw ``cells`` (the found table's rows, including the
    header row) lets the caller emit column-major if the prose path
    would otherwise collapse cells row-major.

    Strategy precedence: ``lines`` (ruled cells) → ``text`` (whitespace
    alignment, ≥3 rows × ≥2 cols). Lines hits require non-zero row/col
    counts only — letter-format compliance notices ship a single 3-col
    ruled rules-of-the-Law table that should be captured here.

    Cross-check gate: a candidate is rejected when fewer natural text
    blocks fall inside its bbox than the row count it claims. The finder
    over-fires on prose-with-indents (text strategy) and on redaction
    boxes / form rules (lines strategy); both failure modes inflate row
    count by carving sub-block whitespace into pseudo-rows. Real tables
    decompose into ≥1 block per row in `get_text("dict")`.
    """
    import io as _io
    import sys

    from womblex.ingest.table_marks import cell_marks

    found: list[tuple[TableData, Rect, list[list]]] = []
    matrix = page.rotation_matrix if page.rotation else None
    pw, ph = page.rect.width, page.rect.height

    old_stdout = sys.stdout
    sys.stdout = _io.StringIO()
    try:
        found_lines: list = []
        try:
            found_lines = page.find_tables(strategy="lines")
        except Exception:
            pass

        found_text: list = []
        if not found_lines:
            try:
                found_text = page.find_tables(strategy="text")
            except Exception:
                pass

        for tbl in found_lines:
            if tbl.row_count < 1 or tbl.col_count < 1:
                continue
            extracted = [list(row) for row in tbl.rows]
            rect = tbl.bbox
            n_rows = len(extracted)
            if n_rows and _count_blocks_in_bbox(page, rect) < n_rows:
                continue
            headers = [str(c) if c else "" for c in extracted[0]] if extracted else []
            rows = [[str(c) if c else "" for c in row] for row in extracted[1:]] if len(extracted) > 1 else []
            pos = _normalise_rect(rect, pw, ph)
            found.append((
                TableData(
                    headers=headers, rows=rows, position=pos, confidence=0.8,
                    cell_boxes=_cell_boxes(tbl, pw, ph),
                    meta=cell_marks(page.text_dict(), tbl.cell_boxes, matrix),
                ),
                rect,
                extracted,
            ))

        for tbl in found_text:
            if tbl.row_count < 3 or tbl.col_count < 2:
                continue
            extracted = [list(row) for row in tbl.rows]
            rect = tbl.bbox
            n_rows = len(extracted)
            if n_rows and _count_blocks_in_bbox(page, rect) < n_rows:
                continue
            headers = [str(c) if c else "" for c in extracted[0]] if extracted else []
            rows = [[str(c) if c else "" for c in row] for row in extracted[1:]] if len(extracted) > 1 else []
            pos = _normalise_rect(rect, pw, ph)
            found.append((
                TableData(
                    headers=headers, rows=rows, position=pos, confidence=0.6,
                    cell_boxes=_cell_boxes(tbl, pw, ph),
                    meta=cell_marks(page.text_dict(), tbl.cell_boxes, matrix),
                ),
                rect,
                extracted,
            ))
    finally:
        sys.stdout = old_stdout

    return found


def _extract_tables_from_page(page: Page) -> list[TableData]:
    """Extract tables from a page using the page's table finder.

    Backward-compatible thin wrapper around `_find_native_tables` —
    callers that only need the structured table data (e.g. the OCR-side
    scanned-machinewritten grid fallback) keep their existing signature.
    """
    return [td for td, _rect, _cells in _find_native_tables(page)]


def _emit_table_column_major(cells: list[list]) -> str:
    """Render a 2-D cell grid column-major: each column is a paragraph.

    Mirrors the OCR-side `_table_aware_text` column emission so the
    native and OCR paths produce comparable shapes for downstream prose
    consumers. Empty/None cells are dropped within each column.
    """
    if not cells:
        return ""
    n_cols = max((len(row) for row in cells), default=0)
    if n_cols == 0:
        return ""
    parts: list[str] = []
    for c in range(n_cols):
        col_cells: list[str] = []
        for row in cells:
            if c >= len(row):
                continue
            cell = row[c]
            if cell is None:
                continue
            s = str(cell).strip()
            if s:
                col_cells.append(s)
        if col_cells:
            parts.append("\n".join(col_cells))
    return "\n\n".join(parts)


def _extract_images_from_page(page: Page) -> list[ImageData]:
    """Extract image metadata from a page, one entry per drawn instance."""
    pw, ph = page.rect.width, page.rect.height
    return [
        ImageData(alt_text="", position=_normalise_rect(image.rect, pw, ph), confidence=0.7)
        for image in page.images()
    ]


# Form-field extraction lives in womblex.ingest.forms — re-exported below
# for backward compat (the legacy strategy modules import from here).
from womblex.ingest.forms import (  # noqa: F401
    _extract_form_fields,
    _extract_form_pairs_from_lines,
    _extract_form_pairs_from_regions,
    _extract_form_pairs_from_text,
    _extract_forms,
    _looks_like_form_label,
)


def _ocr_text_block(
    page: Page, text: str, conf: float, block_type: str = "paragraph"
) -> TextBlock | None:
    """Build a TextBlock from OCR output, or None if text is empty."""
    text = text.strip()
    if not text:
        return None
    pw, ph = page.rect.width, page.rect.height
    return TextBlock(
        text=text,
        position=_normalise_bbox((0, 0, pw, ph), pw, ph),
        block_type=block_type,
        confidence=conf / 100 if conf else 0.0,
    )


_FOOTER_PAGE_RE = re.compile(r"^\s*+\d++\s*+\|?\s*+[Pｐ]\s*[aａ]\s*[gｇ]\s*[eｅ]\s*$", re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,3}\s*$")

# Bare "1. " prefix excluded — in this corpus it's almost always a numbered
# paragraph, not a list item.
_LIST_ITEM_RE = re.compile(r"^\s*(?:\([a-z]\)|\([ivx]+\)|\(\d+\)|[•·]|[-*]\s)")

_SENTENCE_TERMINATORS = (".", "?", "!", ":")


def _classify_native_block(
    text: str, max_font_size: float, is_bold: bool, y_norm: float
) -> str:
    """Classify a native PDF text block by position, typography, and content.

    Reserves `caption` and `signature` — see docs/decisions.md "Element-kind
    classification" for why a font/length heuristic for `caption` and a closing-
    phrase regex for `signature` were both removed (false-positive heavy on
    letter-style prose).
    """
    if _FOOTER_PAGE_RE.match(text) or _PAGE_NUMBER_RE.match(text):
        return "footer"
    if y_norm > 0.92 and len(text) < 100:
        return "footer"
    if y_norm < 0.08 and len(text) < 100:
        return "header"
    if _LIST_ITEM_RE.match(text):
        return "list_item"
    # Heading: explicit large size, OR bold short non-sentence text.
    # 14pt threshold lowered from 16 — letter headings are typically 13–14pt.
    if max_font_size >= 14:
        return "heading"
    if is_bold and len(text) <= 80 and not text.rstrip().endswith(_SENTENCE_TERMINATORS):
        return "heading"
    return "paragraph"


def _ends_joined(text: str) -> bool:
    """A line ending that takes the next line with no space between.

    A line carries no trailing space (the text engine strips a line's edge
    spaces), so lines in a block are joined with one. The exceptions are text
    already ending in whitespace and a line-end hyphen after a letter, which
    stays joined to its continuation as MuPDF kept it.
    """
    return text[-1].isspace() or (text.endswith("-") and len(text) > 1 and text[-2].isalpha())


def _centre_in_any(box: Rect, rects: Sequence[Rect]) -> bool:
    cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    return any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in rects)


def _build_text_blocks(
    page: Page,
    *,
    exclude_rects: Sequence[Rect] | None = None,
    displayed_rects: Sequence[Rect] | None = None,
) -> list[TextBlock]:
    """Extract text blocks with positional data and type classification.

    A block whose centre falls inside an ``exclude_rects`` rect (a table the
    page emits as its own element) is left out, so table text is not also a
    paragraph. ``displayed_rects`` are the same in the page's rotated, displayed
    frame, so a block is rotated into it before the test.
    """
    matrix = page.rotation_matrix if page.rotation else None
    blocks: list[TextBlock] = []
    pw, ph = page.rect.width, page.rect.height

    for block in page.text_dict():
        if block.kind != "text":
            continue
        if exclude_rects and _centre_in_any(block.bbox, exclude_rects):
            continue
        if displayed_rects:
            shown = block.bbox if matrix is None else block.bbox.transform(matrix)
            if _centre_in_any(shown, displayed_rects):
                continue
        pos = _normalise_bbox(block.bbox.as_tuple(), pw, ph)

        # Collect text + typography signals from spans
        block_text = ""
        max_font_size = 0.0
        any_bold = False
        marks: dict[str, list[Range]] = {}
        for line in block.lines:
            line_text = "".join(span.text for span in line.spans)
            if block_text and line_text and not _ends_joined(block_text):
                block_text += " "
            at = len(block_text)
            for span, mark in zip(line.spans, _span_marks(line.spans), strict=True):
                if mark:
                    marks.setdefault(mark, []).append((at, at + len(span.text)))
                at += len(span.text)
            block_text += line_text
            for span in line.spans:
                max_font_size = max(max_font_size, span.size)
                any_bold = any_bold or span.bold

        lead = len(block_text) - len(block_text.lstrip())
        block_text = block_text.strip()
        if not block_text:
            continue

        block_type = _classify_native_block(
            block_text, max_font_size, any_bold, pos.y
        )
        meta = marks_meta(block_text, {k: shift_ranges(v, -lead) for k, v in marks.items()})
        blocks.append(TextBlock(
            text=block_text, position=pos, block_type=block_type, confidence=0.9, meta=meta,
        ))

    return blocks


#: A span at most this fraction of its line's body size, with its baseline at
#: least _MARK_RISE body sizes above the body's (or _MARK_DROP below), is a
#: superscript (subscript). Word sets both at about two thirds of the size,
#: raised a third and lowered about a seventh; a smaller span on the body's
#: baseline (small capitals, a size change) is neither. A span raised
#: _MARK_RISE_OWN of its own size is a superscript too: a footnote marker set at
#: the body text's note size beside a large heading (8.6pt raised 3.6pt beside
#: 24pt) rises 0.42 of itself and only 0.15 of the heading.
_MARK_SIZE = 0.85
_MARK_RISE = 0.2
_MARK_RISE_OWN = 0.33
_MARK_DROP = 0.08


def _span_marks(spans: Sequence[Span]) -> list[str | None]:
    """Each span's mark (``superscript``, ``subscript`` or None) against its line's body text.

    The body is the size most of the line's visible characters are set in, and
    its baseline that of the first span in that size. Measured across the
    writing direction, so a rotated line is read the same way.
    """
    weights: dict[float, int] = {}
    for span in spans:
        weights[span.size] = weights.get(span.size, 0) + len(span.text.strip())
    out: list[str | None] = [None] * len(spans)
    if not any(weights.values()):
        return out
    body = max(weights, key=lambda size: weights[size])
    base = next(s for s in spans if s.size == body and s.text.strip())
    if base.origin is None:
        return out
    across = (-base.direction[1], base.direction[0])
    for i, span in enumerate(spans):
        if span.origin is None or not span.text.strip() or span.size > _MARK_SIZE * body:
            continue
        if span.direction != base.direction:
            continue
        offset = (span.origin[0] - base.origin[0]) * across[0] + (span.origin[1] - base.origin[1]) * across[1]
        if offset <= -_MARK_RISE * body or offset <= -_MARK_RISE_OWN * span.size:
            out[i] = SUPERSCRIPT
        elif offset >= _MARK_DROP * body:
            out[i] = SUBSCRIPT
    return out


# ---------------------------------------------------------------------------
# Strategy resolution
# ---------------------------------------------------------------------------


def get_extractor(profile: DocumentProfile) -> PathExtractionStrategy:
    """Select the legacy extractor for the path-based, non-orchestrator types.

    Only SPREADSHEET, DOCX, TEXT, MARKDOWN and HTML reach here — exactly the set
    ``extract_text`` routes to this function. Everything else, **IMAGE
    included**, is opened through the PDF seam and dispatched through
    ``extract_pdf_with_plan`` (per-page profile + orchestrator): the PDF seam
    opens a standalone image as a one-page document, the profiler marks
    that page as needing OCR, and ``_apply_ocr_page`` handles it with the
    same layout pass, table reconstruction and form extraction a scanned
    PDF page gets.
    """
    from womblex.ingest.html_doc import HtmlExtractor
    from womblex.ingest.markdown import MarkdownExtractor
    from womblex.ingest.spreadsheet import SpreadsheetExtractor
    from womblex.ingest.strategies_file import DocxExtractor, TextExtractor

    match profile.doc_type:
        case DocumentType.SPREADSHEET:
            return SpreadsheetExtractor(profile=profile)
        case DocumentType.DOCX:
            return DocxExtractor()
        case DocumentType.TEXT:
            return TextExtractor()
        case DocumentType.MARKDOWN:
            return MarkdownExtractor()
        case DocumentType.HTML:
            return HtmlExtractor()
        case _:
            raise ValueError(
                f"get_extractor() only handles SPREADSHEET/DOCX/TEXT/MARKDOWN/HTML; got "
                f"{profile.doc_type}. Everything else routes through "
                "extract_pdf_with_plan."
            )


def extract_text(
    path: Path,
    profile: DocumentProfile,
    dpi: int = 200,
    lang: str = "eng",
    max_pages: int | None = None,
    engine: str = "paddleocr",
    engine_options: dict | None = None,
    spreadsheet_print: dict | None = None,
    layout: LayoutSettings | None = None,
) -> list[ExtractionResult]:
    """Extract a document using the strategy matching its profile.

    Returns a list of ExtractionResults wrapped from each extractor's
    return value. PDFs, DOCX, and spreadsheets each return a single-element
    list (one result per source). The list shape is retained for call-site
    symmetry — callers iterate ``for extraction in extractions``.

    When *max_pages* is set, PDF extraction is limited to the first N pages.

    ``engine`` selects the OCR backend (``paddleocr`` default, or an
    LLM/VLM engine: ``mistral-ocr`` for Mistral Pixtral Large via AWS
    Bedrock, ``ollama`` for a local multimodal LLM). ``engine_options``
    forwards engine-specific kwargs (e.g. ``model``, ``region``,
    ``base_url``, ``prompt``).

    ``layout`` is the batch's one layout step (``ingest/layout_step.py``): run
    for PDFs and images, read by their OCR pages for table regions and block
    types, and recorded as not applicable on the path-based formats. Omitted,
    no layout is run or recorded and OCR pages fall back to whole-page text.
    """
    # The path-based formats keep the legacy strategy switch: the PDF seam
    # cannot open them, so there are no pages to profile. Everything it *can* open
    # falls through to the orchestrator below — images included, since a
    # standalone image opens as a one-page document.
    if profile.doc_type in (
        DocumentType.SPREADSHEET, DocumentType.DOCX, DocumentType.TEXT, DocumentType.MARKDOWN,
        DocumentType.HTML,
    ):
        extractor: PathExtractionStrategy = get_extractor(profile)
        logger.info(
            "strategy selected: doc=%s type=%s confidence=%.2f strategy=%s",
            path.name, profile.doc_type.value, profile.confidence,
            type(extractor).__name__,
        )
        t0 = time.monotonic()
        raw = extractor.extract_path(path)
        elapsed = time.monotonic() - t0
        results: list[ExtractionResult] = raw if isinstance(raw, list) else [raw]
        per = elapsed / len(results) if results else elapsed
        for r in results:
            if r.metadata:
                r.metadata.processing_time = per
            _apply_normalisation_and_warnings(r, path)
            if layout is not None:
                from womblex.ingest.layout_step import LayoutOutcome

                r.layout = LayoutOutcome(layout.fingerprint, layout.redaction_filter)
        return results

    # PDF: profile per page, summarise doc type, dispatch via orchestrator.
    from womblex.ingest.orchestrator import extract_pdf_with_plan
    from womblex.ingest.pdf import open_document

    doc = open_document(path)
    try:
        if max_pages is not None and doc.page_count > max_pages:
            doc.select(list(range(max_pages)))
        t0 = time.monotonic()
        result = extract_pdf_with_plan(
            doc, profile,
            dpi=dpi, lang=lang, engine=engine, engine_options=engine_options,
            filename=path.name, spreadsheet_print=spreadsheet_print, layout=layout,
        )
        elapsed = time.monotonic() - t0
        if result.metadata:
            result.metadata.processing_time = elapsed
        logger.info(
            "plan-driven extract: doc=%s type=%s pages=%d (%.2fs)",
            path.name, result.metadata.extraction_strategy if result.metadata else "?",
            result.page_count, elapsed,
        )
        _apply_normalisation_and_warnings(
            result, path, doc=doc, dpi=dpi, lang=lang,
            engine=engine, engine_options=engine_options,
        )
        return [result]
    finally:
        doc.close()


def _apply_normalisation_and_warnings(
    result: ExtractionResult,
    path: Path,
    doc: Document | None = None,
    dpi: int = 200,
    lang: str = "eng",
    engine: str = "paddleocr",
    engine_options: dict | None = None,
) -> None:
    """OCR-fallback for blank native pages; emit blank-page warnings.

    Text is verbatim from the producing extractor — no post-processing.
    When a native-strategy page comes back empty (typically an image-only
    cover page in an otherwise digital PDF), re-render that page and run
    the configured OCR engine over it. If OCR returns text, splice it
    back into the PageResult and tag the page method as
    ``native_ocr_fallback``.
    """
    for page in result.pages:
        if page.text.strip():
            continue

        recovered = False
        if doc is not None and page.method == "native" and 0 <= page.page_number < doc.page_count:
            try:
                from womblex.ingest.strategies_scanned import _ocr_page
                ocr_text, _conf, _steps, _native_order, _regions, _pix = _ocr_page(
                    doc[page.page_number], dpi=dpi, lang=lang,
                    engine=engine, engine_options=engine_options,
                )
                if ocr_text.strip():
                    page.text = ocr_text
                    page.method = "native_ocr_fallback"
                    recovered = True
                    result.warnings.append(
                        f"blank page {page.page_number} recovered via OCR "
                        f"(strategy={result.method})"
                    )
                    logger.info(
                        "blank page recovered via OCR: doc=%s page=%d strategy=%s chars=%d",
                        path.name, page.page_number, result.method, len(ocr_text),
                    )
            except Exception as e:
                logger.warning(
                    "OCR fallback failed: doc=%s page=%d error=%s",
                    path.name, page.page_number, e,
                )

        if not recovered:
            warning = f"blank page {page.page_number} (method={result.method})"
            result.warnings.append(warning)
            logger.warning(
                "blank page extracted — possible silent failure: doc=%s page=%d method=%s",
                path.name,
                page.page_number,
                result.method,
            )
