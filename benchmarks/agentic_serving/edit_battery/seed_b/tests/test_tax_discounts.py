# mypy: ignore-errors
from __future__ import annotations

from decimal import Decimal

import pytest
from billing.discounts import discount_amount, is_valid_code, lookup
from billing.money import round_cents
from billing.tax import line_tax, rate_for


def test_rate_for_known_and_unknown_regions() -> None:
    assert rate_for("ca") == Decimal("0.0725")
    assert rate_for("OR") == Decimal("0")
    assert rate_for("nowhere") == Decimal("0.0825")


def test_line_tax_rounds_to_whole_cents() -> None:
    assert line_tax(1100, Decimal("0.0825")) == 91
    assert line_tax(1999, Decimal("0.0725")) == 145
    assert line_tax(1000, Decimal("0")) == 0


def test_percent_discount() -> None:
    assert discount_amount("WELCOME10", 2000) == 200
    assert discount_amount("loyal15", 2000) == 300


def test_fixed_discount_never_exceeds_the_subtotal() -> None:
    assert discount_amount("FLAT25", 10000) == 2500
    assert discount_amount("FLAT25", 1200) == 1200


def test_no_code_no_discount() -> None:
    assert discount_amount(None, 5000) == 0


def test_unknown_code() -> None:
    assert not is_valid_code("NOPE")
    with pytest.raises(ValueError, match="unknown discount code"):
        lookup("NOPE")


def test_round_cents_default_is_half_even() -> None:
    assert round_cents(Decimal("2.5")) == 2
    assert round_cents(Decimal("3.5")) == 4
