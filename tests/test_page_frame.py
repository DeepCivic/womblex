"""Every element box lies on its page, and a rotated page reads as it is displayed.

The first test runs over every synthetic fixture, whatever its format. The rest
read `rotated-pages.pdf`, four pages carrying ``/Rotate`` (90, 270, 180, and 90
with a CropBox inside the MediaBox), against the transcript written beside each
page. The PDF seam reports every box on the page as displayed; when text,
images and widgets stayed in the unrotated file frame while tables, renders and
the page box were displayed, a rotated page lost its ruled tables, OCR'd the
wrong part of the page and turned its header and footer over.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tests._synthetic import (
    AUDIT_PDF,
    AUDIT_TRANSCRIPT,
    BUDGET_DOCX,
    FOI_INDEX_PDF,
    NOTICE_PDF,
    REGISTER_CSV,
    ROTATED_PDF,
    SCANNED_PDF,
    SCANS_DIR,
    SCHEDULE_PDF,
    SPACING_PDF,
    STATISTICS_XLSX,
)
from womblex.ingest.detect import detect_file_type
from womblex.ingest.elements import BBox, Element
from womblex.ingest.extract import extract_text

_TOLERANCE = 0.005


def _extract(path: Path) -> list[Element]:
    return extract_text(path, detect_file_type(path))[0].elements


def _off_page(box: BBox) -> bool:
    lo, hi = -_TOLERANCE, 1 + _TOLERANCE
    return box.x < lo or box.y < lo or box.x + box.width > hi or box.y + box.height > hi


def _boxes(element: Element) -> list[BBox]:
    boxes = [element.bbox] if element.bbox else []
    return boxes + [cell.bbox for cell in element.cells or [] if cell.bbox]


_ON_PAGE_CASES = [
    BUDGET_DOCX, AUDIT_TRANSCRIPT, REGISTER_CSV, STATISTICS_XLSX,
    NOTICE_PDF, AUDIT_PDF, SPACING_PDF, SCHEDULE_PDF,
    FOI_INDEX_PDF, ROTATED_PDF,
    pytest.param(SCANNED_PDF, marks=pytest.mark.slow),
    *(pytest.param(png, marks=pytest.mark.slow) for png in sorted(SCANS_DIR.glob("*.png"))),
]


@pytest.mark.parametrize("path", _ON_PAGE_CASES, ids=lambda p: p.name)
def test_every_box_lies_on_its_page(path: Path) -> None:
    off = [(e.page, e.kind, (e.text or "")[:40]) for e in _extract(path) for b in _boxes(e) if _off_page(b)]
    assert off == []


# -- rotated-pages.pdf -------------------------------------------------------------------------------------------

def _transcript(number: int) -> list[str]:
    return ROTATED_PDF.with_name(f"rotated-pages-p{number}.gt.txt").read_text(encoding="utf-8").splitlines()


@pytest.fixture(scope="module")
def rotated() -> list[Element]:
    pytest.importorskip("rapidocr_onnxruntime")  # page 2's image is OCR'd
    return _extract(ROTATED_PDF)


def _page(elements: list[Element], number: int) -> list[Element]:
    return [e for e in elements if e.page == number - 1 and e.kind != "page_break"]


def _words(elements: list[Element]) -> Counter[str]:
    words: Counter[str] = Counter()
    for e in elements:
        if e.kind == "table":
            words.update(w for cell in e.cells or [] for w in cell.value.split())
        elif e.kind == "form":
            words.update(w for field in e.fields or [] for w in f"{field.name} {field.value}".split())
        else:
            words.update((e.text or "").split())
    return words


def _one(elements: list[Element], text: str) -> Element:
    (found,) = [e for e in elements if (e.text or "").strip() == text]
    return found


@pytest.mark.parametrize("number", [1, 3, 4])
def test_native_page_reads_its_transcript_once(rotated: list[Element], number: int) -> None:
    """Each word of the page once: none lost, none repeated. Holds today because a
    lost table's words come through as prose; it guards against a table that is
    found again while its text is still kept as prose too."""
    assert _words(_page(rotated, number)) == Counter(" ".join(_transcript(number)).split())


@pytest.mark.parametrize("number", [1, 4])
def test_ruled_table_is_one_table_element(rotated: list[Element], number: int) -> None:
    (table,) = [e for e in _page(rotated, number) if e.kind == "table"]
    rows = [line.split("  ") for line in _transcript(number) if "  " in line]
    grid = [[c.value for c in sorted(table.cells or [], key=lambda c: c.col) if c.row == r] for r in range(len(rows))]
    assert grid == rows


@pytest.mark.parametrize("number", [1, 2, 3, 4])
def test_header_and_footer_sit_where_displayed(rotated: list[Element], number: int) -> None:
    """The page's title, at the top as displayed, is its header (as on an upright
    page), and its page number at the bottom is its footer."""
    page = _page(rotated, number)
    title, number_line = _one(page, _transcript(number)[0]), _one(page, f"Page {number}")
    assert (title.kind, number_line.kind) == ("header", "footer")
    assert title.bbox and number_line.bbox and title.bbox.y < number_line.bbox.y


@pytest.mark.slow
def test_embedded_image_text_is_read_from_the_image(rotated: list[Element]) -> None:
    """Page 2's sign is an image with no text layer: its words come from OCR of
    the image, and nothing OCR'd elsewhere on the page is added."""
    sign = Counter(" ".join(_transcript(2)[2:4]).split())
    words = _words(_page(rotated, 2))
    assert sign - words == Counter()
    assert words - Counter(" ".join(_transcript(2)).split()) == Counter()


def test_widget_field_is_read(rotated: list[Element]) -> None:
    """Page 3's AcroForm field is read whatever the rotation."""
    (form,) = [e for e in _page(rotated, 3) if e.kind == "form"]
    assert [(f.name, f.value) for f in form.fields or []] == [("birds_seen", "2")]
