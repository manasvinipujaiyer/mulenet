"""Smoke test, so CI has a test to run before any loader exists."""

import mulenet


def test_package_imports():
    assert mulenet.__doc__
