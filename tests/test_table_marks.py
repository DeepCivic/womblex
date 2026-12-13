"""Native PDF table cells holding raised or lowered text: named on the table element's meta."""

from __future__ import annotations

from pathlib import Path

from reportlab.pdfbase.pdfmetrics import stringWidth

from tests._pdf_builders import PdfBuilder
from womblex.ingest.extract import _find_native_tables
from womblex.ingest.pdf import open_document
from womblex.ingest.table_marks import (
    SUBSCRIPT_CELLS,
    SUPERSCRIPT_CELLS,
    cell_marks,
    decode_cells,
    encode_cells,
)

# (body text, raised or lowered text, rise) per cell; a rise of 0 is plain text.
Cell = tuple[str, str, float]

_MARKED: list[list[Cell]] = [
    [("Item", "", 0), ("Amount", "", 0), ("Note", "", 0)],
    [("Revenue", "1", 3.7), ("1,200", "2", 3.7), ("plain", "", 0)],
    [("Area m", "2", 3.7), ("CO", "2", -1.5), ("x", "", 0)],
]


def _table(path: Path, rows: list[list[Cell]], *, rotation: int = 0) -> Path:
    builder = PdfBuilder(path).page(rotation=rotation)
    x0, y0, width, height = 72, 100, 150, 24
    for i in range(len(rows) + 1):
        builder.line(x0, y0 + i * height, x0 + 3 * width, y0 + i * height)
    for j in range(4):
        builder.line(x0 + j * width, y0, x0 + j * width, y0 + len(rows) * height)
    for r, row in enumerate(rows):
        for c, (body, mark, rise) in enumerate(row):
            x, baseline = x0 + c * width + 4, y0 + (r + 1) * height - 8
            builder.text(x, baseline, body)
            if mark:
                builder.text(x + stringWidth(body, "Helvetica", 11), baseline - rise, mark, size=7)
    builder.text(72, 400, "Body text for the page.")
    return builder.save()


def _found(path: Path):
    with open_document(path) as doc:
        return _find_native_tables(doc[0])


class TestCellMarks:
    def test_raised_and_lowered_cells_are_named_and_their_values_kept(self, tmp_path) -> None:
        ((table, _rect, cells),) = _found(_table(tmp_path / "t.pdf", _MARKED))
        assert table.meta == {SUPERSCRIPT_CELLS: "1:0,1:1,2:0", SUBSCRIPT_CELLS: "2:1"}
        assert cells[1][0] == "Revenue1" and cells[1][1] == "1,2002"

    def test_a_table_without_marks_has_no_mark_meta(self, tmp_path) -> None:
        plain = [[(text, "", 0.0) for text, _m, _r in row] for row in _MARKED]
        ((table, _rect, _cells),) = _found(_table(tmp_path / "p.pdf", plain))
        assert table.meta == {}

    def test_a_rotated_page_names_the_same_cells(self, tmp_path) -> None:
        # The finder works in the displayed frame and the text in unrotated space;
        # the cells are named as the finder lays them out (here a quarter turn).
        with open_document(_table(tmp_path / "r.pdf", _MARKED, rotation=90)) as doc:
            page = doc[0]
            (found,) = page.find_tables(strategy="lines")
            meta = cell_marks(page.text_dict(), found.cell_boxes, page.rotation_matrix)
        assert found.rows[0][1].startswith("Revenue")
        assert meta == {SUPERSCRIPT_CELLS: "0:0,0:1,1:1", SUBSCRIPT_CELLS: "1:0"}

    def test_the_table_element_carries_the_cells(self, tmp_path) -> None:
        from womblex.ingest.detect import DetectionConfig, detect_file_type
        from womblex.ingest.extract import extract_text

        path = _table(tmp_path / "doc.pdf", _MARKED)
        result = extract_text(path, detect_file_type(path, DetectionConfig()))[0]
        (table,) = [e for e in result.elements if e.kind == "table"]
        assert decode_cells(table.meta[SUPERSCRIPT_CELLS]) == [(1, 0), (1, 1), (2, 0)]
        assert {c.value for c in table.cells or ()} >= {"Revenue1", "1,2002", "Area m2"}

    def test_cells_round_trip(self) -> None:
        assert encode_cells([(2, 0), (1, 1), (1, 1)]) == "1:1,2:0"
        assert decode_cells("1:1,2:0") == [(1, 1), (2, 0)]
        assert decode_cells(None) == [] and decode_cells("x:1,3") == []
