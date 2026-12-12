"""Tests for HTML file extraction."""

from pathlib import Path

import pytest

from womblex.cli._shared import SUPPORTED_EXTENSIONS
from womblex.ingest.detect import DetectionConfig, DocumentType, detect_file_type
from womblex.ingest.extract import extract_text

PAGE = """<!doctype html><html><head><title>Ignored</title>
<style>p { color: red }</style><script>var x = "not text";</script></head>
<body><h1>Koala  Audit</h1>
<p>First <b>bold</b>
   paragraph &amp; more.</p>
<ul><li>one</li><li>two</li></ul>
<table><tr><th>Site</th><th>Count</th></tr><tr><td>North</td><td>12</td></tr></table>
<pre>keep
  this</pre>
<p>Last.</p></body></html>"""


def _extract(tmp_path: Path, body: str, name: str = "doc.html") -> list:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    profile = detect_file_type(path, DetectionConfig())
    return extract_text(path, profile)[0].elements


class TestHtml:
    @pytest.mark.parametrize("name", ["a.html", "a.htm", "A.HTML"])
    def test_detected_and_supported(self, tmp_path: Path, name: str) -> None:
        path = tmp_path / name
        path.write_text(PAGE, encoding="utf-8")
        profile = detect_file_type(path, DetectionConfig())
        assert profile.doc_type == DocumentType.HTML
        assert profile.has_tables is True
        assert {".html", ".htm"} <= SUPPORTED_EXTENSIONS

    def test_elements_in_document_order(self, tmp_path: Path) -> None:
        got = [(e.kind, e.text) for e in _extract(tmp_path, PAGE)]
        assert got == [
            ("heading", "Koala Audit"),
            ("paragraph", "First bold paragraph & more."),
            ("list_item", "one"),
            ("list_item", "two"),
            ("table", None),
            ("paragraph", "keep\n  this"),
            ("paragraph", "Last."),
        ]

    def test_table_cells_and_header(self, tmp_path: Path) -> None:
        table = next(e for e in _extract(tmp_path, PAGE) if e.kind == "table")
        assert table.header_rows == [0]
        assert [(c.row, c.col, c.value) for c in table.cells] == [
            (0, 0, "Site"), (0, 1, "Count"), (1, 0, "North"), (1, 1, "12"),
        ]

    def test_script_style_and_head_are_not_text(self, tmp_path: Path) -> None:
        text = " ".join(e.text or "" for e in _extract(tmp_path, PAGE))
        assert "not text" not in text and "color" not in text and "Ignored" not in text

    def test_unclosed_tags_and_bare_text_still_extract(self, tmp_path: Path) -> None:
        got = [(e.kind, e.text) for e in _extract(tmp_path, "bare<p>open<p>two")]
        assert got == [("paragraph", "bare"), ("paragraph", "open"), ("paragraph", "two")]

    def test_empty_document_has_no_elements(self, tmp_path: Path) -> None:
        assert _extract(tmp_path, "<html><body></body></html>") == []

    def test_latin1_fallback(self, tmp_path: Path) -> None:
        path = tmp_path / "l.html"
        path.write_bytes("<p>caf\xe9</p>".encode("latin-1"))
        profile = detect_file_type(path, DetectionConfig())
        assert extract_text(path, profile)[0].elements[0].text == "café"

    def test_omitted_cell_and_row_end_tags_keep_every_cell(self, tmp_path: Path) -> None:
        # </td>, </th> and </tr> are optional in HTML; an unclosed cell must not
        # be overwritten by the next one.
        body = "<table><tr><th>Site<th>Count<tr><td>North<td>12</table>"
        table = next(e for e in _extract(tmp_path, body) if e.kind == "table")
        assert [(c.row, c.col, c.value) for c in table.cells] == [
            (0, 0, "Site"), (0, 1, "Count"), (1, 0, "North"), (1, 1, "12"),
        ]
        assert table.header_rows == [0]

    def test_nested_table_text_stays_in_its_outer_cell(self, tmp_path: Path) -> None:
        # A layout table inside a cell once restarted the outer table, dropping
        # the rows read before it and the cells after it.
        body = (
            "<table><tr><td>Before</td></tr>"
            "<tr><td>Outer <table><tr><td>inner a</td><td>inner b</td></tr></table> tail</td>"
            "<td>Next</td></tr></table><p>After.</p>"
        )
        got = _extract(tmp_path, body)
        assert [e.kind for e in got] == ["table", "paragraph"]
        assert [(c.row, c.col, c.value) for c in got[0].cells] == [
            (0, 0, "Before"), (1, 0, "Outer inner a inner b tail"), (1, 1, "Next"),
        ]


SITE_PAGE = """<!doctype html><html><head><title>t</title></head><body>
<header><a href="/">Home</a><p>Site banner</p></header>
<nav><ul><li>Menu one</li><li>Menu two</li></ul></nav>
<main role="main">
<nav aria-label="breadcrumb"><ol><li>Home</li><li>Guides</li></ol></nav>
<header><h1>Contract Management Guide</h1></header>
<p>Managing contracts well matters.</p>
<form><p>Did you find this content useful?</p><button>Yes</button></form>
</main>
<footer><p>Copyright and disclaimer</p></footer>
</body></html>"""


class TestHtmlMainContent:
    def test_only_main_is_read_when_the_page_has_one(self, tmp_path: Path) -> None:
        got = [(e.kind, e.text) for e in _extract(tmp_path, SITE_PAGE)]
        assert got == [
            ("heading", "Contract Management Guide"),
            ("paragraph", "Managing contracts well matters."),
        ]

    def test_a_page_without_main_is_read_whole(self, tmp_path: Path) -> None:
        body = "<header><p>Banner</p></header><h1>Title</h1><p>Body.</p><footer><p>Foot</p></footer>"
        got = [e.text for e in _extract(tmp_path, body)]
        assert got == ["Banner", "Title", "Body.", "Foot"]

    def test_nav_form_and_button_are_skipped_without_main_too(self, tmp_path: Path) -> None:
        body = "<nav><p>Menu</p></nav><p>Body.</p><form><p>Search</p></form><button>Go</button>"
        assert [e.text for e in _extract(tmp_path, body)] == ["Body."]

    def test_main_inside_a_script_or_comment_does_not_count(self, tmp_path: Path) -> None:
        body = '<script>var s = "<main>";</script><!-- <main> --><p>Body.</p>'
        assert [e.text for e in _extract(tmp_path, body)] == ["Body."]

    def test_text_after_main_is_not_read(self, tmp_path: Path) -> None:
        body = "<p>Before.</p><main><p>Inside.</p></main><p>After.</p>"
        assert [e.text for e in _extract(tmp_path, body)] == ["Inside."]


class TestHtmlImageAltText:
    def test_alt_text_is_a_caption_in_place(self, tmp_path: Path) -> None:
        body = (
            "<main><p>Before the diagram.</p>"
            '<p><img src="flow.png" alt="A  flow chart:\n plan, approve, report"></p>'
            "<p>After it.</p></main>"
        )
        got = _extract(tmp_path, body)
        assert [(e.kind, e.text) for e in got] == [
            ("paragraph", "Before the diagram."),
            ("caption", "A flow chart: plan, approve, report"),
            ("paragraph", "After it."),
        ]
        cap = got[1]
        assert cap.alt_text == "A flow chart: plan, approve, report"
        assert cap.meta == {"source_tag": "img"}

    def test_text_after_an_inline_image_keeps_its_block_kind(self, tmp_path: Path) -> None:
        body = '<ul><li>Step one <img src="i.png" alt="tick"> done</li></ul>'
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("list_item", "Step one"), ("caption", "tick"), ("list_item", "done")]

    @pytest.mark.parametrize("img", [
        '<img src="a.png" alt="">',
        '<img src="a.png" alt="   ">',
        '<img src="a.png">',
        '<img src="a.png" alt="Logo" aria-hidden="true">',
        '<img src="a.png" alt="Logo" role="presentation">',
        '<img src="a.png" alt="Logo" role="none">',
    ])
    def test_decorative_images_contribute_nothing(self, tmp_path: Path, img: str) -> None:
        assert [e.text for e in _extract(tmp_path, f"<p>Text.</p>{img}")] == ["Text."]

    def test_image_outside_main_is_not_read(self, tmp_path: Path) -> None:
        body = '<header><img src="l.png" alt="Department crest"></header><main><p>Body.</p></main>'
        assert [e.text for e in _extract(tmp_path, body)] == ["Body."]

    def test_alt_text_in_a_table_cell_joins_the_cell(self, tmp_path: Path) -> None:
        body = '<table><tr><td>Done <img src="t.png" alt="yes"></td><td>Next</td></tr></table>'
        table = next(e for e in _extract(tmp_path, body) if e.kind == "table")
        assert [c.value for c in table.cells] == ["Done yes", "Next"]
        assert [e.kind for e in _extract(tmp_path, body)] == ["table"]


class TestHtmlCellBlocks:
    def test_blocks_inside_a_cell_are_separate_words(self, tmp_path: Path) -> None:
        body = (
            "<table><tr><td><strong>Fit for purpose</strong></td>"
            "<td><p>Proportional to the activity.</p><p>Methods differ.</p></td></tr>"
            "<tr><td>When</td><td><ul><li>a need for change, or</li><li>there has been</li></ul></td></tr></table>"
        )
        table = next(e for e in _extract(tmp_path, body) if e.kind == "table")
        assert [c.value for c in table.cells] == [
            "Fit for purpose", "Proportional to the activity. Methods differ.",
            "When", "a need for change, or there has been",
        ]

    def test_inline_markup_inside_a_cell_adds_no_space(self, tmp_path: Path) -> None:
        body = "<table><tr><td>de<b>cision</b>-making</td></tr></table>"
        table = next(e for e in _extract(tmp_path, body) if e.kind == "table")
        assert [c.value for c in table.cells] == ["decision-making"]


class TestHtmlHeadingContainers:
    def test_a_div_inside_a_heading_is_the_heading_text(self, tmp_path: Path) -> None:
        body = '<h2>\n<div class="field__item">Notifications to the market</div>\n</h2><p>Relevant entities must publish.</p>'
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Notifications to the market"), ("paragraph", "Relevant entities must publish.")]

    def test_two_containers_in_one_heading_are_one_heading(self, tmp_path: Path) -> None:
        body = "<h3><div>Part 1</div><p>Grants</p></h3><p>Body.</p>"
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Part 1 Grants"), ("paragraph", "Body.")]

    def test_containers_after_a_closed_heading_are_paragraphs(self, tmp_path: Path) -> None:
        body = "<h2>Title</h2><div>Body one.</div><div>Body two.</div>"
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Title"), ("paragraph", "Body one."), ("paragraph", "Body two.")]

    def test_a_list_still_ends_an_unclosed_heading(self, tmp_path: Path) -> None:
        body = "<h2>Title<ul><li>Item</li></ul><p>After.</p>"
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Title"), ("list_item", "Item"), ("paragraph", "After.")]

    def test_an_image_inside_a_heading_does_not_end_it(self, tmp_path: Path) -> None:
        body = '<h2><div>Before <img src="i.png" alt="icon text"> after</div></h2><p>Body.</p>'
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Before"), ("caption", "icon text"), ("heading", "after"), ("paragraph", "Body.")]


class TestHtmlButtonHeadings:
    def test_a_heading_inside_an_accordion_button_is_kept(self, tmp_path: Path) -> None:
        body = (
            '<button aria-controls="list">Collapse all</button>'
            '<div class="accordion-tile"><button type="button" aria-expanded="false">'
            '<h3 class="accordion-tile__title">\n\n  Case study 1\n</h3>'
            '<span aria-hidden="true">Open</span></button>'
            "<div><p>The entity suspended the procurement.</p></div></div>"
        )
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Case study 1"), ("paragraph", "The entity suspended the procurement.")]

    def test_a_button_inside_a_heading_is_the_heading_text(self, tmp_path: Path) -> None:
        body = '<h3><button aria-expanded="false"><span>Case study 2</span></button></h3><p>Body.</p>'
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("heading", "Case study 2"), ("paragraph", "Body.")]

    def test_a_button_label_is_still_skipped(self, tmp_path: Path) -> None:
        body = "<p>Before <button>Copy link</button> after.</p><button>Print <b>page</b></button><p>End.</p>"
        got = [(e.kind, e.text) for e in _extract(tmp_path, body)]
        assert got == [("paragraph", "Before after."), ("paragraph", "End.")]

    def test_a_button_in_a_table_cell_is_still_skipped(self, tmp_path: Path) -> None:
        body = "<table><tr><td>Value <button><h4>Sort</h4></button></td></tr></table>"
        (table,) = _extract(tmp_path, body)
        assert [c.value for c in table.cells] == ["Value"]


class TestHtmlInlineMarks:
    def _marked(self, elem) -> dict[str, list[str]]:
        from womblex.ingest.inline_marks import MARK_KEYS, decode_ranges

        return {k: [elem.text[s:e] for s, e in decode_ranges(elem.meta.get(k))] for k in MARK_KEYS if k in elem.meta}

    def test_a_footnote_marker_keeps_the_text_and_records_its_place(self, tmp_path: Path) -> None:
        (p,) = _extract(tmp_path, "<p>The bids were satisfactory<sup>2</sup> overall.</p>")
        assert p.text == "The bids were satisfactory2 overall."
        assert p.meta == {"superscript": "26-27"}

    def test_ranges_follow_the_whitespace_collapse(self, tmp_path: Path) -> None:
        body = "<p>\n   Area   of 40 m<sup> 2 </sup>\n\n and CO<sub>2</sub> output.<sup>[3]</sup></p>"
        (p,) = _extract(tmp_path, body)
        assert p.text == "Area of 40 m 2 and CO2 output.[3]"
        assert self._marked(p) == {"superscript": ["2", "[3]"], "subscript": ["2"]}

    def test_text_without_marks_has_no_mark_meta(self, tmp_path: Path) -> None:
        for e in _extract(tmp_path, PAGE):
            assert "superscript" not in e.meta and "subscript" not in e.meta

    def test_marks_in_headings_and_preformatted_text(self, tmp_path: Path) -> None:
        body = "<h2>Results<sup>a</sup></h2><pre>  x<sup>2</sup>\n  y</pre>"
        heading, pre = _extract(tmp_path, body)
        assert self._marked(heading) == {"superscript": ["a"]}
        assert pre.text == "x2\n  y" and self._marked(pre) == {"superscript": ["2"]}

    def test_an_unclosed_sup_ends_with_its_block(self, tmp_path: Path) -> None:
        first, second = _extract(tmp_path, "<p>One<sup>1</p><p>Two plain.</p>")
        assert self._marked(first) == {"superscript": ["1"]}
        assert second.meta == {}

    def test_an_image_inside_a_sup_splits_the_mark_with_the_block(self, tmp_path: Path) -> None:
        a, cap, b = _extract(tmp_path, '<p>Note<sup>4 <img src="i.png" alt="dagger"> 5</sup> end.</p>')
        assert (self._marked(a), cap.text, self._marked(b)) == ({"superscript": ["4"]}, "dagger", {"superscript": ["5"]})

    def test_a_mark_in_a_table_cell_keeps_the_cell_text(self, tmp_path: Path) -> None:
        (table,) = _extract(tmp_path, "<table><tr><td>Total<sup>1</sup></td></tr></table><p>After.</p>")[:1]
        assert [c.value for c in table.cells] == ["Total1"]
