"""Helpers are copied into each action that needs them: the copies must stay the same."""
import pathlib

PACKAGES = pathlib.Path(__file__).parents[1] / "packages"


def test_session_copies_are_identical():
    copies = sorted(PACKAGES.glob("*/*/session.py"))
    assert len(copies) >= 2
    first = copies[0].read_text()
    assert [c for c in copies if c.read_text() != first] == []
