"""Tests for the dictionary-gated OCR character-confusion repair op.

Unit tests for the pure :func:`womblex.process.spellfix.repair_text` corrector,
a per-stage test that builds a minimal elements shard and asserts the element-
grain ``*.spellfix_text.parquet`` overlay + ``*.spellfix_corrections.parquet``
audit, and a composition test proving the overlay flows into both reassembly
sites (chunk + enrich) through ``process.text_overlay``. Runs offline against the
bundled en_AU Hunspell dictionary (needs ``spylls``).
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("spylls")

from womblex.config import SpellfixConfig
from womblex.ingest.elements import Element
from womblex.process.chunker import reassemble_narrative
from womblex.process.spellfix import repair_text
from womblex.process.spellfix_stage import spellfix_shards
from womblex.process.text_overlay import apply_overlay, load_overlay
from womblex.store.normalise_output import write_normalised_text
from womblex.store.output import ELEMENT_SCHEMA, MANIFEST_SCHEMA, TABLE_CELLS_SCHEMA
from womblex.store.spellfix_output import (
    read_spellfix_corrections,
    read_spellfix_text,
    spellfix_text_path_for,
)

DOC = "doc1"


# ---------------------------------------------------------------------------
# Corrector (Tier A homoglyph, default)
# ---------------------------------------------------------------------------


def test_homoglyph_fixes_digit_for_letter():
    fixed, corr = repair_text("The chi1d went home.")
    assert fixed == "The child went home."
    assert len(corr) == 1
    assert (corr[0].original, corr[0].corrected, corr[0].method) == ("chi1d", "child", "homoglyph")


def test_homoglyph_is_length_preserving():
    text = "A good p1an indeed."
    fixed, _ = repair_text(text)
    assert fixed == "A good plan indeed."
    assert len(fixed) == len(text)


def test_ligature_placeholder_is_repaired_to_the_one_dictionary_word():
    # A PDF font with no Unicode mapping for its ligature glyphs: every extractor returns U+FFFD.
    fixed, corr = repair_text("The implementa\ufffdon of the policy se\ufffdngs.", ligatures=True)
    assert fixed == "The implementation of the policy settings."
    assert [(c.original, c.corrected, c.method) for c in corr] == [
        ("implementa\ufffdon", "implementation", "ligature"), ("se\ufffdngs", "settings", "ligature")]


def test_ligature_placeholders_repair_several_in_one_word_and_keep_case():
    fixed, _ = repair_text("Compe\ufffd\ufffdon between en\ufffd\ufffdes. RECOMMENDA\ufffdON", ligatures=True)
    assert fixed == "Competition between entities. RECOMMENDATION"


def test_ligature_placeholder_with_no_dictionary_reading_is_left_verbatim():
    text = "A zq\ufffdxv token."
    fixed, corr = repair_text(text, ligatures=True)
    assert fixed == text and corr == []


def test_ligature_repair_is_off_unless_asked():
    # Outside a PDF text layer U+FFFD is usually an encoding error: here naïve with its ï lost. Read as a
    # ligature it becomes a real but wrong word ("native"), so the default leaves it alone.
    text = "A na\ufffdve reading and the implementa\ufffdon."
    fixed, corr = repair_text(text)
    assert fixed == text and corr == []


def test_text_without_placeholders_is_tokenised_as_before():
    # U+FFFD joining the word pattern must not change anything for ordinary text.
    for ligatures in (False, True):
        fixed, corr = repair_text("The chi1d and the colour.", ligatures=ligatures)
        assert fixed == "The child and the colour."
        assert [c.method for c in corr] == ["homoglyph"]


def test_valid_word_is_never_touched():
    fixed, corr = repair_text("The colour of our neighbourhood.")
    assert fixed == "The colour of our neighbourhood."
    assert corr == []


def test_codes_and_ids_left_alone():
    for text in ("Section3 of the Act.", "FY2024 budget B2B."):
        fixed, corr = repair_text(text)
        assert fixed == text
        assert corr == []


def test_all_caps_acronym_skipped():
    fixed, corr = repair_text("The CH1LD record.")
    assert fixed == "The CH1LD record."
    assert corr == []


def test_no_digit_no_homoglyph_change():
    fixed, corr = repair_text("teh cat sat.")
    assert fixed == "teh cat sat."
    assert corr == []


def test_ambiguous_token_left_verbatim_even_in_tier_b():
    fixed, corr = repair_text("teh cat sat.", general_edits=True)
    assert fixed == "teh cat sat."
    assert corr == []


def test_in_dictionary_proper_noun_untouched_under_tier_b():
    fixed, _ = repair_text("Standish attended.", general_edits=True)
    assert fixed == "Standish attended."


# ---------------------------------------------------------------------------
# Per-stage driver (element grain)
# ---------------------------------------------------------------------------


def _elem_row(order: int, text: str, kind: str = "paragraph", extractor: str = "native") -> dict:
    row = {f.name: None for f in ELEMENT_SCHEMA}
    row.update({
        "source_hash": DOC, "elem_order": order, "kind": kind,
        "extractor": extractor, "confidence": 1.0, "page": 1, "text": text,
    })
    return row


def _build_elements_shard(d: Path, element_rows: list[dict]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    base = d / "batch-0001.parquet"
    man = {f.name: None for f in MANIFEST_SCHEMA}
    man.update({"source_hash": DOC, "doc_id": DOC, "filename": "doc1.pdf", "status": "ok"})
    pq.write_table(pa.Table.from_pylist([man], schema=MANIFEST_SCHEMA),
                   str(d / "batch-0001._manifest.parquet"))
    pq.write_table(pa.Table.from_pylist(element_rows, schema=ELEMENT_SCHEMA),
                   str(d / "batch-0001.elements.parquet"))
    pq.write_table(
        pa.table({f.name: pa.array([], type=f.type) for f in TABLE_CELLS_SCHEMA},
                 schema=TABLE_CELLS_SCHEMA),
        str(d / "batch-0001.table_cells.parquet"),
    )
    return base


def test_spellfix_shards_writes_overlay_and_audit(tmp_path: Path):
    base = _build_elements_shard(tmp_path, [
        _elem_row(0, "The chi1d is fine."),
        _elem_row(1, "All good here."),
    ])
    result = spellfix_shards(tmp_path, SpellfixConfig(enabled=True))

    assert result.batches_written == 1
    assert result.elements_repaired == 1          # only the first element changed
    assert result.corrections_applied == 1

    overlay = read_spellfix_text(spellfix_text_path_for(base))
    by_order = dict(zip(overlay.column("elem_order").to_pylist(),
                        overlay.column("text").to_pylist()))
    assert by_order[0] == "The child is fine."
    assert by_order[1] == "All good here."          # passthrough element retained

    audit = read_spellfix_corrections(spellfix_text_path_for(base).parent)
    assert audit.column("original").to_pylist() == ["chi1d"]
    assert audit.column("corrected").to_pylist() == ["child"]


def test_spellfix_shards_leaves_raw_elements_untouched(tmp_path: Path):
    _build_elements_shard(tmp_path, [_elem_row(0, "The chi1d is fine.")])
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))

    raw = pq.read_table(str(tmp_path / "batch-0001.elements.parquet"))
    assert raw.column("text").to_pylist() == ["The chi1d is fine."]


def test_spellfix_shards_repair_ligatures_only_in_pdf_text_layer(tmp_path: Path):
    base = _build_elements_shard(tmp_path, [
        _elem_row(0, "The implementa\ufffdon of a na\ufffdve plan.", extractor="native_text"),
        _elem_row(1, "The implementa\ufffdon of a na\ufffdve plan.", extractor="html"),
        _elem_row(2, "The implementa\ufffdon of a na\ufffdve plan.", extractor="ocr_paddle"),
    ])
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))

    overlay = read_spellfix_text(spellfix_text_path_for(base))
    by_order = dict(zip(overlay.column("elem_order").to_pylist(), overlay.column("text").to_pylist()))
    # In a PDF text layer the placeholder is a ligature; "na\ufffdve" -> "native" is the accepted cost there.
    assert by_order[0] == "The implementation of a native plan."
    assert by_order[1] == "The implementa\ufffdon of a na\ufffdve plan."
    assert by_order[2] == "The implementa\ufffdon of a na\ufffdve plan."


def test_spellfix_chains_off_normalised_layer(tmp_path: Path):
    # Element has both a normalise-target (double space) and an OCR error.
    base = _build_elements_shard(tmp_path, [_elem_row(0, "The  chi1d is fine.")])
    # Pre-write a normalise overlay that collapsed the double space.
    write_normalised_text(
        [{"source_hash": DOC, "elem_order": 0, "kind": "paragraph",
          "page": 1, "text": "The chi1d is fine.", "n_changes": 1}],
        base,
    )
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))

    overlay = read_spellfix_text(spellfix_text_path_for(base))
    # spellfix_text is the terminal layer: carries normalisation AND repair.
    assert overlay.column("text").to_pylist() == ["The child is fine."]


# ---------------------------------------------------------------------------
# Composition: the overlay flows into reassembly (chunk + enrich share it)
# ---------------------------------------------------------------------------


def test_overlay_flows_into_reassembled_narrative(tmp_path: Path):
    base = _build_elements_shard(tmp_path, [
        _elem_row(0, "The chi1d is fine."),
        _elem_row(1, "Second p1an line."),
    ])
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))

    elements = [Element(order=0, kind="paragraph", extractor="native", text="The chi1d is fine."),
                Element(order=1, kind="paragraph", extractor="native", text="Second p1an line.")]
    overrides = load_overlay(base, "spellfix")
    apply_overlay(DOC, elements, overrides)
    narrative, _ = reassemble_narrative(elements)

    # This is the exact text both the chunker and the enricher would consume.
    assert narrative == "The child is fine.\n\nSecond plan line."


# ---------------------------------------------------------------------------
# Table cells: tables are read from their cells, which the text overlay cannot reach
# ---------------------------------------------------------------------------


def _with_table(d: Path, extractor: str, cells: list[tuple[int, int, str]]) -> Path:
    base = _build_elements_shard(d, [_elem_row(0, "Intro.", extractor=extractor),
                                     _elem_row(1, None, kind="table", extractor=extractor)])
    rows = []
    for r, c, v in cells:
        row = {f.name: None for f in TABLE_CELLS_SCHEMA}
        row.update({"source_hash": DOC, "parent_elem_order": 1, "row": r, "col": c, "value": v,
                    "rowspan": 1, "colspan": 1, "value_type": "text"})
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLE_CELLS_SCHEMA), str(d / "batch-0001.table_cells.parquet"))
    return base


def test_table_cells_from_a_pdf_text_layer_are_repaired_into_the_cell_overlay(tmp_path: Path):
    from womblex.store.spellfix_output import read_spellfix_cells, spellfix_cells_path_for
    base = _with_table(tmp_path, "native_text", [(0, 0, "Recommenda�on"), (0, 1, "Status"),
                                                 (1, 0, "Implementa�on plan"), (1, 1, "Agreed")])
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))
    cells = read_spellfix_cells(spellfix_cells_path_for(base)).to_pylist()
    assert [(c["row"], c["col"], c["value"], c["original"]) for c in cells] == [
        (0, 0, "Recommendation", "Recommenda�on"), (1, 0, "Implementation plan", "Implementa�on plan")]
    raw = pq.read_table(str(tmp_path / "batch-0001.table_cells.parquet")).column("value").to_pylist()
    assert raw[0] == "Recommenda�on"  # the extracted cells are never modified


def test_table_cells_outside_a_pdf_text_layer_keep_their_placeholders(tmp_path: Path):
    from womblex.store.spellfix_output import read_spellfix_cells, spellfix_cells_path_for
    base = _with_table(tmp_path, "html", [(0, 0, "Recommenda�on")])
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))
    assert read_spellfix_cells(spellfix_cells_path_for(base)).num_rows == 0


def test_enrichment_and_chunk_inputs_read_the_repaired_cells_only_under_spellfix(tmp_path: Path):
    from womblex.analyse.enrich_stage import _load_tables
    from womblex.process.chunk_stage import _build_inputs_for_batch
    base = _with_table(tmp_path, "native_text", [(0, 0, "Recommenda�on"), (1, 0, "Agreed")])
    spellfix_shards(tmp_path, SpellfixConfig(enabled=True))
    assert "Recommendation" in _load_tables(base, "spellfix")[DOC][0].markdown
    assert "Recommenda�on" in _load_tables(base, "elements")[DOC][0].markdown
    inputs, _ = _build_inputs_for_batch(base, True, "spellfix")
    assert any("Recommendation" in str(t) for t in inputs[0].tables)
    inputs, _ = _build_inputs_for_batch(base, True, "elements")
    assert not any("Recommendation" in str(t) for t in inputs[0].tables)


def test_words_a_run_declares_let_a_placeholder_resolve_and_without_them_it_stays():
    word = "recalibra\ufffdon"
    fixed, _ = repair_text(word, ligatures=True)
    assert fixed == word  # en_AU lacks "recalibration": no reading, left verbatim
    fixed, corrections = repair_text(word, ligatures=True, dict_options={"words": ["recalibration"]})
    assert fixed == "recalibration" and corrections[0].method == "ligature"
