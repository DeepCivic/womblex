"""Page routing: a short text layer is read natively unless the page is a scan or vector-drawn text."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image

from tests._pdf_builders import PdfBuilder
from womblex.ingest.detect import DocumentType
from womblex.ingest.orchestrator import extract_with_plan
from womblex.ingest.page_profile import profile_pages
from womblex.ingest.pdf.types import Rect

if TYPE_CHECKING:
    from pathlib import Path

STAMP = "FOI 24/117 Document 3 Page 5 of 40"


def _grey(size: tuple[int, int]) -> Image.Image:
    return Image.new("L", size, 180)


def _profile(builder: PdfBuilder):
    with builder.open() as doc:
        return profile_pages(doc)[0]


def test_section_divider_with_small_image_is_native(tmp_path: Path) -> None:
    builder = PdfBuilder(tmp_path / "divider.pdf").page()
    builder.image(Rect(150, 40, 450, 240), _grey((300, 200)))  # a crest: 12% of the page
    builder.text(72, 400, "1 INTRODUCTION", size=28, bold=True)
    profile = _profile(builder)
    assert profile.char_count < 100
    assert profile.has_text_layer and not profile.needs_ocr
    assert profile.mode == "native"


def test_short_text_only_page_is_native_and_keeps_its_text(tmp_path: Path) -> None:
    builder = PdfBuilder(tmp_path / "blank.pdf").page()
    builder.text(72, 100, "2 This page is intentionally left blank.")
    with builder.open() as doc:
        profiles = profile_pages(doc)
        result = extract_with_plan(doc, profiles, DocumentType.NATIVE_NARRATIVE)
    assert profiles[0].has_text_layer
    assert result.pages[0].method == "native"
    texts = [e.text for e in result.elements if e.kind == "paragraph"]
    assert texts == ["2 This page is intentionally left blank."]
    assert {e.extractor for e in result.elements if e.kind == "paragraph"} == {"native_text"}


def test_stamped_scan_stays_on_ocr(tmp_path: Path) -> None:
    builder = PdfBuilder(tmp_path / "scan.pdf").page()
    builder.image(Rect(0, 0, 595, 842), _grey((595, 842)))
    builder.text(400, 822, STAMP, size=9)
    profile = _profile(builder)
    assert not profile.has_text_layer and profile.needs_ocr


def test_scan_in_tiles_stays_on_ocr(tmp_path: Path) -> None:
    # Each strip is under half the page; together they cover it.
    builder = PdfBuilder(tmp_path / "tiles.pdf").page()
    builder.image(Rect(0, 0, 595, 421), _grey((595, 421)))
    builder.image(Rect(0, 421, 595, 842), _grey((595, 421)))
    builder.text(400, 822, STAMP, size=9)
    profile = _profile(builder)
    assert not profile.has_text_layer and profile.needs_ocr


def test_vector_drawn_text_with_a_page_number_stays_on_ocr(tmp_path: Path) -> None:
    builder = PdfBuilder(tmp_path / "vector.pdf").page()
    for i in range(40):  # glyph outlines stand-in: many paths, no text layer
        builder.line(72, 100 + i * 10, 300, 100 + i * 10)
    builder.text(290, 820, "7")
    profile = _profile(builder)
    assert profile.vector_drawings >= 30
    assert not profile.has_text_layer and profile.needs_ocr


def test_image_only_page_is_unchanged(tmp_path: Path) -> None:
    builder = PdfBuilder(tmp_path / "image.pdf").page()
    builder.image(Rect(150, 40, 450, 240), _grey((300, 200)))
    profile = _profile(builder)
    assert profile.char_count == 0
    assert not profile.has_text_layer and profile.needs_ocr
