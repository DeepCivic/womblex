"""Tests for superscript / subscript ranges in element meta."""

from womblex.ingest.inline_marks import (
    SUPERSCRIPT,
    collapse_with_ranges,
    decode_ranges,
    encode_ranges,
    marks_meta,
    tidy_ranges,
)


def test_ranges_round_trip_and_bad_values_hold_nothing() -> None:
    assert decode_ranges(encode_ranges([(3, 4), (10, 12)])) == [(3, 4), (10, 12)]
    assert decode_ranges(None) == [] and decode_ranges("") == []
    assert decode_ranges("5-5,x-2,9-3,7-8") == [(7, 8)]


def test_tidy_trims_whitespace_clips_and_merges() -> None:
    text = "ab  cd ef"
    assert tidy_ranges(text, [(1, 4), (3, 6), (7, 99), (2, 4), (4, 5)]) == [(1, 2), (4, 6), (7, 9)]


def test_marks_meta_leaves_out_empty_keys() -> None:
    assert marks_meta("x2", {SUPERSCRIPT: [(1, 2)], "subscript": [(0, 0)]}) == {SUPERSCRIPT: "1-2"}


def test_collapse_matches_the_plain_collapse_and_moves_ranges() -> None:
    raw = "  one\n\n two\tthree  "
    text, marks = collapse_with_ranges(raw, {SUPERSCRIPT: [(8, 12), (0, 2)]})
    assert text == "one two three"
    assert [text[s:e] for s, e in marks[SUPERSCRIPT]] == ["two"]


def test_collapse_off_only_strips() -> None:
    raw = "\n  a  b\n"
    text, marks = collapse_with_ranges(raw, {SUPERSCRIPT: [(6, 7)]}, collapse=False)
    assert text == "a  b" and [text[s:e] for s, e in marks[SUPERSCRIPT]] == ["b"]
