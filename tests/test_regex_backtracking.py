"""Regexes over document text stay linear on their worst-case inputs.

Each input below took seconds (the name gap: minutes) before its pattern was
rewritten with possessive runs; each now takes well under a millisecond.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from womblex.ingest.extract import _FOOTER_PAGE_RE
from womblex.ingest.forms import _FORM_PAIR_GAP_RE
from womblex.link.text_candidates import _NAME_GAP_RE
from womblex.process.money_columns import _PAREN_CODE_RE

_SPACES = " " * 64_000

_CASES: dict[str, Callable[[], object]] = {
    # Two punctuation marks after a long space run fail the gap: was cubic.
    "name_gap": lambda: _NAME_GAP_RE.fullmatch(" " * 4_000 + ".."),
    "footer": lambda: _FOOTER_PAGE_RE.match("1" + _SPACES + "x"),
    "form_pair": lambda: _FORM_PAIR_GAP_RE.match("A  b" + _SPACES + "c"),
    "paren_code": lambda: _PAREN_CODE_RE.findall("(" + _SPACES + "x"),
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_worst_case_is_fast(name: str) -> None:
    start = time.perf_counter()
    _CASES[name]()
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ""),
        (" ", " "),
        (". ", ". "),
        (" -\n (", " -\n ("),
        ("\t&\t", "\t&\t"),
        ("..", None),
        ("\n\n", None),
    ],
)
def test_name_gap_matches_as_before(text: str, expected: str | None) -> None:
    m = _NAME_GAP_RE.fullmatch(text)
    assert (m.group(0) if m else None) == expected


@pytest.mark.parametrize(
    ("line", "groups"),
    [
        ("Name  Jane Citizen", ("Name", "Jane Citizen")),
        ("Date of birth:   01/02/1990", ("Date of birth:", "01/02/1990")),
        ("A  b c", ("A", "b c")),
        ("Ab  cd", ("Ab", "cd")),
        ("single line of prose", None),
    ],
)
def test_form_pair_captures_as_before(line: str, groups: tuple[str, str] | None) -> None:
    m = _FORM_PAIR_GAP_RE.match(line)
    assert (m.groups() if m else None) == groups


def test_footer_and_paren_code_match_as_before() -> None:
    assert _FOOTER_PAGE_RE.match("3 | Page")
    assert _FOOTER_PAGE_RE.match("12P a g e")
    assert not _FOOTER_PAGE_RE.match("Page 3")
    assert _PAREN_CODE_RE.findall("Amount ( $ AUD ) and (USD)") == ["AUD", "USD"]
