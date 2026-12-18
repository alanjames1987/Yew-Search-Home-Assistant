"""Tests for the Yew Search client helpers."""

import pytest

from custom_components.yew_search.api import CitationStripper, _parse_event


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["Paris is the capital [1]."], "Paris is the capital."),
        (["Paris [1, 3] and Rome [2]."], "Paris and Rome."),
        (["Paris is the capital [", "1", "]."], "Paris is the capital."),
        (["Paris [1", "2] is big"], "Paris is big"),
        (["Use [brackets] freely"], "Use [brackets] freely"),
        (["Ends with [", "x]"], "Ends with [x]"),
        (["Unfinished ["], "Unfinished ["),
    ],
)
def test_citation_stripper(chunks: list[str], expected: str) -> None:
    """Citation markers are removed even when split across chunks."""
    stripper = CitationStripper()
    text = "".join(stripper.feed(chunk) for chunk in chunks) + stripper.flush()
    assert text == expected


def test_parse_event() -> None:
    """SSE data lines are parsed as JSON; other lines are skipped."""
    assert _parse_event('data: {"type": "chunk", "text": "hi"}') == {
        "type": "chunk",
        "text": "hi",
    }
    assert _parse_event(": keep-alive") is None
    assert _parse_event("data: not json") is None
    assert _parse_event("") is None
