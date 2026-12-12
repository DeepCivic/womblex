"""HTML extraction: block-level structure via the standard-library parser.

Headings, paragraphs, list items, preformatted blocks and tables become
elements in document order, as ``MarkdownExtractor`` does for Markdown. The
standard library is enough because only block boundaries are needed, so the
format adds no dependency. Inline markup is dropped and its text kept, with
runs of whitespace collapsed as a browser would render them. ``script``,
``style`` and ``head`` content is not document text and is skipped.

``<sup>`` and ``<sub>`` text stays where it is (``satisfactory<sup>2</sup>``
is ``satisfactory2``) and its place is recorded as ``meta["superscript"]`` /
``meta["subscript"]`` ranges (``ingest/inline_marks.py``); a block's end closes
one left open. Table cells carry no ``meta``, so a mark inside one is not kept.

A page that marks its content with ``<main>`` is read inside it only: site
menus, banners and footers sit outside it and would otherwise outnumber the
content on a short page. A page without ``<main>`` is read whole. ``nav``
and ``form`` are skipped everywhere: they hold navigation and controls
(search boxes, feedback widgets), not document text. A ``button``'s own text
is a control's label and is skipped too, but a heading in it is kept: an
accordion writes its section titles as ``<button><h3>Title</h3></button>``
or ``<h3><button>Title</button></h3>``.

An ``<img>`` with alt text becomes a ``caption`` element holding that text
verbatim (``alt_text`` too, ``meta["source_tag"] = "img"``), in place, so a
diagram's description stays in the narrative where the page put it. Empty
alt, ``aria-hidden="true"`` and ``role="presentation"``/``"none"`` mark an
image as decorative, and it contributes nothing. Inside a table cell the alt
text joins the cell's text.

A heading's text may be wrapped in a container (``<h2><div>Title</div></h2>``,
as Drupal field templates write it): inside an open heading, ``div``, ``p``,
``section`` and ``article`` separate words without ending the heading.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import cast

from womblex.ingest.elements import Cell, Element, ElementKind
from womblex.ingest.extract import ExtractionMetadata, ExtractionResult, PageResult
from womblex.ingest.inline_marks import SUBSCRIPT, SUPERSCRIPT, Range, collapse_with_ranges, marks_meta

_SKIP = {"script", "style", "head", "template", "noscript", "nav", "form"}
_DECORATIVE_ROLES = {"presentation", "none"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Containers whose own text, outside any nested block, is a paragraph.
_BLOCKS = {"p", "div", "section", "article", "blockquote", "caption", "dd", "dt", "figcaption"}
# Containers a page may wrap a heading's text in (``<h2><div>Title</div></h2>``, as Drupal field templates do).
# Inside an open heading they separate words but do not end the heading; a browser renders their text as the
# heading. Lists, tables and preformatted blocks still end it.
_IN_HEADING = {"div", "p", "section", "article"}
# Tags that separate words when they occur inside a table cell, whose text is one value.
_CELL_BREAKS = _BLOCKS | _HEADINGS | {"li", "ul", "ol", "pre", "br"}
_WS = re.compile(r"\s+")
_MARK_TAGS = {"sup": SUPERSCRIPT, "sub": SUBSCRIPT}
_META_CHARSET = re.compile(rb"<meta[^>]+charset=[\"']?\s*([\w-]+)", re.IGNORECASE)


def read_html(path: Path) -> str:
    """File text: UTF-8 (BOM removed), else a declared ``<meta charset>``, else Latin-1."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    declared = _META_CHARSET.search(raw[:4096])
    for encoding in ([declared.group(1).decode("ascii")] if declared else []) + ["latin-1"]:
        try:
            return raw.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("latin-1")


class _HasMain(HTMLParser):
    """Pre-scan: does the page have a ``<main>`` element? A parser, not a regex,
    so ``<main>`` inside a script or comment does not count."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.found = self.found or tag == "main"


class _Collector(HTMLParser):
    def __init__(self, main_only: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[Element] = []
        # With main_only, only content inside <main> is read; _main counts the
        # open <main> elements (one in valid HTML; counted so a stray nested
        # one cannot end reading early).
        self._main_only = main_only
        self._main = 0
        self._skip = 0
        self._button = 0  # open <button>s: only heading text inside one is read
        self._kind: ElementKind | None = None
        self._buf: list[str] = []
        # Superscript / subscript ranges as offsets into the joined _buf, and
        # the start offsets of the <sup> / <sub> elements still open.
        self._marks: dict[str, list[Range]] = {}
        self._open_marks: dict[str, list[int]] = {}
        self._pre = False
        self._heading = False  # an <h1>-<h6> is open: _IN_HEADING containers continue it
        self._list_depth = 0
        self._table: list[list[str]] | None = None
        self._header_rows: list[int] = []
        self._cell: list[str] | None = None
        self._row_is_header = False
        # Tables inside a cell (layout tables) are flattened into that cell's
        # text: restarting the table would drop the rows already read.
        self._nested = 0

    # -- helpers -----------------------------------------------------------
    def _flush(self, carry: bool = False) -> None:
        raw = "".join(self._buf)
        for key, starts in self._open_marks.items():
            # A <sup> still open ends with the block, as a browser closes it there;
            # with *carry* (an image inside the block) it resumes in the next one.
            self._marks.setdefault(key, []).extend((start, len(raw)) for start in starts)
            self._open_marks[key] = [0] * len(starts) if carry else []
        text, marks = collapse_with_ranges(raw, self._marks, collapse=not self._pre)
        self._buf, self._marks = [], {}
        if text and self._kind:
            self.elements.append(Element(
                order=len(self.elements), kind=self._kind, extractor="html",
                text=text, confidence=0.9, meta=marks_meta(text, marks),
            ))
        self._kind = None
        self._heading = False

    def _open(self, kind: ElementKind) -> None:
        self._flush()
        self._kind = kind

    def _outside_main(self) -> bool:
        return self._main_only and not self._main

    def _image(self, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        alt = _WS.sub(" ", a.get("alt") or "").strip()
        if not alt or (a.get("aria-hidden") or "").lower() == "true" \
                or (a.get("role") or "").lower() in _DECORATIVE_ROLES:
            return
        if self._cell is not None:
            self._cell.append(f" {alt} ")
            return
        if self._table is not None:
            return  # between cells: no cell to hold it
        # The image ends the block it sits in; text after it continues a block
        # of the same kind (a list item stays a list item).
        kind, heading = self._kind, self._heading
        self._flush(carry=True)
        self.elements.append(Element(
            order=len(self.elements), kind="caption", extractor="html",
            text=alt, alt_text=alt, confidence=0.9, meta={"source_tag": "img"},
        ))
        self._kind, self._heading = kind, heading

    # -- parser callbacks --------------------------------------------------
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "main":
            self._flush()
            self._main += 1
            return
        if self._outside_main():
            return
        if tag in _SKIP:
            self._skip += 1
        if self._skip:
            return
        if tag == "button":
            self._button += 1
            return
        if self._button and not self._heading_tag_in_button(tag):
            return
        if tag in _MARK_TAGS:
            self._open_marks.setdefault(_MARK_TAGS[tag], []).append(self._buf_len())
            return
        if tag == "img":
            self._image(attrs)
        elif tag == "table" and self._table is not None:
            self._nested += 1
            self._spaced()
        elif self._nested:
            if tag in ("tr", "td", "th", "br"):
                self._spaced()
        elif tag == "table":
            self._flush()
            self._table, self._header_rows = [], []
        elif tag == "tr" and self._table is not None:
            self._end_cell()  # </td> and </tr> may be omitted
            self._table.append([])
            self._row_is_header = False
        elif tag in ("td", "th") and self._table is not None:
            self._end_cell()
            if not self._table:
                self._table.append([])  # a cell before any <tr>
            self._cell = []
            self._row_is_header = self._row_is_header or tag == "th"
        elif self._table is not None:
            if tag in _CELL_BREAKS:
                self._spaced()  # blocks inside a cell: "activity.</p><p>Methods" is two words
            return
        elif self._heading and tag in _IN_HEADING:
            self._buf.append(" ")
        elif tag in _HEADINGS:
            self._open("heading")
            self._heading = True
        elif tag == "li":
            self._open("list_item")
        elif tag in ("ul", "ol"):
            self._flush()
            self._list_depth += 1
        elif tag == "pre":
            self._open("paragraph")
            self._pre = True
        elif tag in _BLOCKS:
            self._open("list_item" if self._list_depth and tag == "p" else "paragraph")
        elif tag == "br":
            self._buf.append("\n" if self._pre else " ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "main":
            if self._table is not None:
                self._finish_table()  # a table left open at the end of <main>
            self._flush()
            self._main = max(0, self._main - 1)
            return
        if self._outside_main():
            return
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "button":
            self._button = max(0, self._button - 1)
            return
        if tag in _MARK_TAGS:
            starts = self._open_marks.get(_MARK_TAGS[tag])
            if starts:
                self._marks.setdefault(_MARK_TAGS[tag], []).append((starts.pop(), self._buf_len()))
            return
        if self._button and not (self._heading and (tag in _HEADINGS or tag in _IN_HEADING)):
            return
        if self._nested:
            if tag == "table":
                self._nested -= 1
            self._spaced()
        elif tag in ("td", "th"):
            self._end_cell()
        elif tag == "table" and self._table is not None:
            self._finish_table()
        elif self._table is not None:
            if tag in _CELL_BREAKS:
                self._spaced()
            return
        elif self._heading and tag in _IN_HEADING:
            self._buf.append(" ")
        elif tag in _HEADINGS or tag in _BLOCKS or tag in ("li", "pre"):
            self._flush()
            self._pre = False
        elif tag in ("ul", "ol"):
            self._flush()
            self._list_depth = max(0, self._list_depth - 1)

    def handle_data(self, data: str) -> None:
        if self._skip or self._outside_main() or (self._button and not self._heading):
            return
        if self._cell is not None:
            self._cell.append(data)
        elif self._table is None:
            if self._kind is None and data.strip():
                self._kind = "paragraph"  # text outside any block tag
            self._buf.append(data)

    def _heading_tag_in_button(self, tag: str) -> bool:
        """A heading (or a container continuing one) inside a button, outside a table."""
        return self._table is None and (tag in _HEADINGS or (self._heading and tag in _IN_HEADING))

    def _buf_len(self) -> int:
        return sum(len(part) for part in self._buf)

    def _spaced(self) -> None:
        if self._cell is not None:
            self._cell.append(" ")

    def _end_cell(self) -> None:
        if self._cell is None or not self._table:
            return
        self._table[-1].append(_WS.sub(" ", "".join(self._cell)).strip())
        self._cell = None
        if self._row_is_header and len(self._table) - 1 not in self._header_rows:
            self._header_rows.append(len(self._table) - 1)

    def _finish_table(self) -> None:
        self._end_cell()
        rows = self._table or []
        cells = [
            Cell(row=r, col=c, value=value)
            for r, row in enumerate(rows) for c, value in enumerate(row)
        ]
        if any(cell.value for cell in cells):
            self.elements.append(Element(
                order=len(self.elements), kind="table", extractor="html",
                cells=cells, header_rows=self._header_rows, confidence=0.85,
            ))
        self._table, self._header_rows, self._cell, self._nested = None, [], None, 0

    def close(self) -> None:
        super().close()
        if self._table is not None:
            self._finish_table()
        self._flush()


def html_elements(text: str) -> list[Element]:
    """Ordered elements for HTML *text*: inside ``<main>`` when the page has one."""
    scan = _HasMain()
    scan.feed(text)
    scan.close()
    parser = _Collector(main_only=scan.found)
    parser.feed(text)
    parser.close()
    return parser.elements


class HtmlExtractor:
    """Extract elements from an HTML file in document order."""

    def extract_path(self, path: Path) -> ExtractionResult:
        elements = html_elements(read_html(path))
        page_text = "\n\n".join(cast("str", e.text) for e in elements if e.text)
        return ExtractionResult(
            pages=[PageResult(page_number=0, text=page_text, method="html")],
            elements=elements,
            method="html",
            metadata=ExtractionMetadata(
                extraction_strategy="html",
                confidence=0.9,
                processing_time=0.0,
                page_count=1,
                text_coverage=1.0 if page_text else 0.0,
            ),
        )
