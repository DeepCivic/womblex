"""Footnote markers dropped from the normalised layer, read off the superscript ranges."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_normalise import _build_shard, _element_row
from womblex.config import NormaliseConfig
from womblex.process.normalise import NormaliseTransforms, drop_footnote_markers, normalise_text
from womblex.process.normalise_stage import normalise_shards
from womblex.store.normalise_output import read_normalised_text


def _drop(text: str, *marks: str) -> str:
    """*text* with each mark (written ``^x^``) a superscript range, after the drop."""
    plain, ranges, rest = "", [], text
    while "^" in rest:
        before, mark, rest = rest.split("^", 2)
        plain += before
        ranges.append((len(plain), len(plain) + len(mark)))
        plain += mark
    plain += rest
    return drop_footnote_markers(plain, ranges)[0]


@pytest.mark.parametrize(("marked", "want"), [
    ("The bids were satisfactory^2^ overall.", "The bids were satisfactory overall."),
    ("the scope of our inquiry.^1^ Our terms", "the scope of our inquiry. Our terms"),
    ("‘appreciative’,^2^ and", "‘appreciative’, and"),
    ("Supplier Code of Conduct^13^ into", "Supplier Code of Conduct into"),
    ("published in March 2020^3^ by", "published in March 2020 by"),
    ("$597.0 million^(b)^ comprising", "$597.0 million comprising"),
    ("2023–24^(a)^ continued", "2023–24 continued"),
    ("payment within 14^*^ days", "payment within 14 days"),
    ("Results^a^ by region", "Results by region"),
    ("as found^[4]^.", "as found."),
    ("the agency)^1^is the", "the agency) is the"),
    ("into existing ones…^153^", "into existing ones…"),
    ("Katharine Haynes^1,2^, Carrie Wilkinson^1–3^ and", "Katharine Haynes, Carrie Wilkinson and"),
    ("the variance of the 22^144^ projects", "the variance of the 22 projects"),
])
def test_a_footnote_marker_is_dropped(marked: str, want: str) -> None:
    assert _drop(marked) == want


@pytest.mark.parametrize("marked", [
    "Residence: 115.64m^2^ Garage",      # a unit's square
    "developments <10kW/m^2^ at",        # a unit after a slash
    "a lot over 10,000 km^2^ in area",
    "rose by 10^6^ tonnes",              # a power over a short base
    "2^10^ combinations",
    "the 3^rd^ conference",              # an ordinal
    "Clause 4^a^ applies",               # a part after a digit
    "^13^Our method was",                # a footnote's own label opens its block
    "a probability ^3^, such",           # after a space: no word to mark
])
def test_what_is_not_a_footnote_marker_stays(marked: str) -> None:
    assert _drop(marked) == marked.replace("^", "")


def test_ranges_past_the_text_or_overlapping_are_ignored() -> None:
    assert drop_footnote_markers("Word2", [(4, 5), (4, 5), (9, 12)]) == ("Word", 1)


def test_normalise_text_reads_the_ranges_before_other_transforms_move_them() -> None:
    transforms = NormaliseTransforms(footnote_markers=True)
    text = "Bids were  satisfactory2 overall."
    out, n = normalise_text(text, "paragraph", transforms, [(23, 24)])
    assert out == "Bids were satisfactory overall." and n >= 2


def test_off_by_default_and_without_ranges_nothing_is_dropped() -> None:
    assert normalise_text("satisfactory2", "paragraph", NormaliseTransforms(), [(12, 13)]) == ("satisfactory2", 0)
    assert normalise_text("satisfactory2", "paragraph", NormaliseTransforms(footnote_markers=True)) == (
        "satisfactory2", 0,
    )


_ON = NormaliseTransforms(footnote_markers=True)


@pytest.mark.parametrize(("text", "want"), [
    # As PP-OCRv5 read raised markers on a scan-like page.
    ("The outcome was satisfactory² and noted.", "The outcome was satisfactory and noted."),
    ("Revenue rose in March 20208⁸ overall.", "Revenue rose in March 20208 overall."),  # half-read: stays wrong
    ("as the Code requires¹²³ of", "as the Code requires of"),
    ("Clause 4.2¹⁴ applies", "Clause 4.2 applies"),
    ("the Act²,³ requires", "the Act requires"),  # a list, as a recorded `2,3` is
    # What is not a marker stays.
    ("An area of 40 m² was cleared.", "An area of 40 m² was cleared."),
    ("fire exceeds 29kW/m². There", "fire exceeds 29kW/m². There"),
    ("rose by 10⁶ tonnes", "rose by 10⁶ tonnes"),
    ("¹ Letter from the respondent", "¹ Letter from the respondent"),
    ("Emissions of CO₂ fell.", "Emissions of CO₂ fell."),
    ("a 180⁰ degree turn", "a 180⁰ degree turn"),            # a zero is a degree sign
    ("the sub-Antarctic (54⁰ South", "the sub-Antarctic (54⁰ South"),
    ("a permeability of 10ˉ⁹ to 10⁻⁷m/s", "a permeability of 10ˉ⁹ to 10⁻⁷m/s"),  # signed powers
    ("$158,550 pa net (150.M² pa net)", "$158,550 pa net (150.M² pa net)"),        # a unit in capitals
])
def test_superscript_digits_written_as_characters_are_read_as_raised(text: str, want: str) -> None:
    assert normalise_text(text, "paragraph", _ON)[0] == want


def test_a_recorded_range_over_a_superscript_character_is_dropped_once() -> None:
    assert normalise_text("satisfactory² overall", "paragraph", _ON, [(12, 13)]) == ("satisfactory overall", 1)


def test_superscript_characters_are_left_alone_when_off() -> None:
    assert normalise_text("satisfactory²", "paragraph", NormaliseTransforms()) == ("satisfactory²", 0)


def test_the_stage_reads_superscript_meta(tmp_path: Path) -> None:
    marked = _element_row(0, "paragraph", "The bids were satisfactory2 overall.")
    marked["meta"] = [("superscript", "26-27")]
    base = _build_shard(tmp_path, [marked, _element_row(1, "paragraph", "Version 2 of the plan.")])
    normalise_shards(tmp_path, NormaliseConfig(footnote_markers=True))
    rows = {r["elem_order"]: r for r in read_normalised_text(base).to_pylist()}
    assert rows[0]["text"] == "The bids were satisfactory overall." and rows[0]["n_changes"] == 1
    assert rows[1]["text"] == "Version 2 of the plan." and rows[1]["n_changes"] == 0
