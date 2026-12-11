"""Runs the registered checks in core_checks.py (a plain-script suite) under pytest, one test each."""
import pytest

import core_checks

@pytest.mark.parametrize("fn", core_checks.TESTS, ids=[f.__name__ for f in core_checks.TESTS])
def test_core_check(fn):
    fn()
