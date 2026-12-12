"""Raised and lowered PDF text: recorded as element meta ranges, the text unchanged."""

from __future__ import annotations

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from tests._pdf_builders import PdfBuilder
from womblex.ingest.extract import _build_text_blocks, _span_marks
from womblex.ingest.inline_marks import MARK_KEYS, decode_ranges
from womblex.ingest.pdf import open_document
from womblex.ingest.pdf.types import Rect, Span


def _span(text: str, size: float, baseline: float, *, direction=(1.0, 0.0), x: float = 0.0) -> Span:
    return Span(text, Rect(x, baseline - size, x + 1, baseline), size, "Helvetica", False,
                origin=(x, baseline), direction=direction)


def _marked(block) -> dict[str, list[str]]:
    return {k: [block.text[s:e] for s, e in decode_ranges(block.meta.get(k))] for k in MARK_KEYS if k in block.meta}


def _blocks(path):
    with open_document(path) as doc:
        return _build_text_blocks(doc[0])


def _inline(builder: PdfBuilder, x: float, baseline: float, parts: list[tuple[str, float, float]]) -> float:
    """Draw *parts* (text, size, rise) one after another along a baseline; returns the end x."""
    for text, size, rise in parts:
        builder.text(x, baseline - rise, text, size=size)
        x += stringWidth(text, "Helvetica", size)
    return x


class TestSpanMarks:
    def test_a_small_raised_span_is_a_superscript_and_a_lowered_one_a_subscript(self) -> None:
        spans = [_span("Area of 40 m", 11, 100), _span("2", 7, 96.3), _span(" of CO", 11, 100), _span("2", 7, 101.5)]
        assert _span_marks(spans) == [None, "superscript", None, "subscript"]

    def test_a_note_sized_marker_beside_a_large_heading_is_a_superscript(self) -> None:
        # 3.6pt is 0.15 of the 24pt heading but 0.42 of the 8.6pt marker itself.
        assert _span_marks([_span("and tax consolidated groups", 24, 200), _span("9", 8.6, 196.4)]) == [
            None, "superscript",
        ]

    def test_a_slightly_raised_small_span_is_not_a_superscript(self) -> None:
        # 1pt is under a third of the 6pt span and under 0.2 of the 11pt body.
        assert _span_marks([_span("Body text", 11, 100), _span("note", 6, 99)]) == [None, None]

    def test_small_text_on_the_baseline_is_neither(self) -> None:
        assert _span_marks([_span("Normal text ", 11, 100), _span("SMALL CAPS", 8, 100)]) == [None, None]

    def test_a_raised_span_the_body_size_is_not_a_superscript(self) -> None:
        assert _span_marks([_span("Body", 11, 100), _span("2", 11, 96)]) == [None, None]

    def test_the_body_is_the_size_most_characters_share(self) -> None:
        # A large drop capital does not make the body text a subscript of it.
        assert _span_marks([_span("T", 30, 100), _span("he report found", 11, 100)]) == [None, None]

    def test_a_line_running_up_the_page_is_measured_across_its_direction(self) -> None:
        up = (0.0, -1.0)  # text rotated to read bottom to top; its "up" is to the left
        spans = [_span("Rotated note", 11, 0, direction=up, x=200), _span("4", 7, 0, direction=up, x=196.3)]
        assert _span_marks(spans) == [None, "superscript"]

    def test_spans_with_no_text_or_origin_mark_nothing(self) -> None:
        assert _span_marks([]) == []
        no_origin = Span("2", Rect(0, 0, 1, 1), 7, "Helvetica", False)
        assert _span_marks([_span("Body", 11, 100), no_origin]) == [None, None]


class TestPdfMarks:
    def test_a_footnote_marker_keeps_the_text_and_records_its_place(self, tmp_path) -> None:
        builder = PdfBuilder(tmp_path / "fn.pdf").page()
        _inline(builder, 72, 100, [("The bids were satisfactory", 11, 0), ("2", 7, 3.7), (" overall.", 11, 0)])
        (block,) = _blocks(builder.save())
        assert block.text == "The bids were satisfactory2 overall."
        assert block.meta == {"superscript": "26-27"}

    def test_marks_on_a_second_line_index_the_joined_block_text(self, tmp_path) -> None:
        builder = PdfBuilder(tmp_path / "two.pdf").page()
        builder.text(72, 100, "The emissions of")
        _inline(builder, 72, 113, [("CO", 11, 0), ("2", 7, -1.5), (" rose by 10", 11, 0), ("6", 7, 3.7), (" tonnes.", 11, 0)])
        (block,) = _blocks(builder.save())
        assert block.text == "The emissions of CO2 rose by 106 tonnes."
        assert _marked(block) == {"superscript": ["6"], "subscript": ["2"]}

    def test_text_rise_is_read_as_well_as_a_moved_baseline(self, tmp_path) -> None:
        path = tmp_path / "rise.pdf"
        canvas = Canvas(str(path), pagesize=(400, 400), invariant=1)
        text = canvas.beginText(50, 300)
        text.setFont("Helvetica", 11)
        text.textOut("Guidelines")
        text.setFont("Helvetica", 7)
        text.setRise(3.7)
        text.textOut("3")
        text.setRise(0)
        text.setFont("Helvetica", 11)
        text.textOut(" apply.")
        canvas.drawText(text)
        canvas.save()
        (block,) = _blocks(path)
        assert block.text == "Guidelines3 apply." and _marked(block) == {"superscript": ["3"]}

    def test_a_marker_on_a_heading_is_recorded(self, tmp_path) -> None:
        builder = PdfBuilder(tmp_path / "heading.pdf").page()
        _inline(builder, 72, 200, [("and tax consolidated groups", 24, 0), ("9", 8.6, 3.6)])
        (block,) = _blocks(builder.save())
        assert block.text == "and tax consolidated groups9" and _marked(block) == {"superscript": ["9"]}

    def test_a_page_without_marks_has_no_mark_meta(self, tmp_path) -> None:
        builder = PdfBuilder(tmp_path / "plain.pdf").page()
        builder.text(72, 100, "Heading", size=16, bold=True).text(72, 130, "A body line of ordinary text.")
        assert [b.meta for b in _blocks(builder.save())] == [{}, {}]

    def test_the_seam_reports_each_span_origin_and_direction(self, tmp_path) -> None:
        builder = PdfBuilder(tmp_path / "o.pdf").page()
        _inline(builder, 72, 100, [("Word", 11, 0), ("2", 7, 3.7)])
        with open_document(builder.save()) as doc:
            spans = [s for b in doc[0].text_dict() for line in b.lines for s in line.spans]
        assert [(s.text, s.direction) for s in spans] == [("Word", (1.0, 0.0)), ("2", (1.0, 0.0))]
        assert spans[0].origin is not None and spans[1].origin is not None
        assert abs(spans[0].origin[1] - 100) < 0.5 and abs(spans[1].origin[1] - 96.3) < 0.5

    def test_the_element_carries_the_ranges(self, tmp_path) -> None:
        from womblex.ingest.detect import DetectionConfig, detect_file_type
        from womblex.ingest.extract import extract_text

        builder = PdfBuilder(tmp_path / "doc.pdf").page()
        x = _inline(builder, 72, 100, [("The audit found the controls were satisfactory", 11, 0), ("2", 7, 3.7)])
        _inline(builder, x, 100, [(" in every one of the agencies it reviewed.", 11, 0)])
        builder.text(72, 113, "It made four recommendations, which were agreed by each agency in full.")
        path = builder.save()
        result = extract_text(path, detect_file_type(path, DetectionConfig()))[0]
        (para,) = [e for e in result.elements if e.text and "satisfactory2" in e.text]
        assert [para.text[s:e] for s, e in decode_ranges(para.meta.get("superscript"))] == ["2"]
