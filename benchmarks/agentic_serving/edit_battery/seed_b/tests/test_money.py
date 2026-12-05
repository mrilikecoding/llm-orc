# mypy: ignore-errors
from __future__ import annotations

import pytest
from billing.money import (
    format_money,
    parse_money,
    plain_amount,
    to_cents,
)


def test_to_cents_converts_dollars() -> None:
    assert to_cents("12.34") == 1234
    assert to_cents(5) == 500
    assert to_cents(0.1) == 10


def test_to_cents_rounds_half_to_even() -> None:
    assert to_cents("0.125") == 12
    assert to_cents("0.135") == 14


def test_parse_money_accepts_symbols_and_commas() -> None:
    assert parse_money("$1,200.50") == 120050
    assert parse_money(" -3 ") == -300


def test_parse_money_rejects_text() -> None:
    with pytest.raises(ValueError, match="not an amount"):
        parse_money("twelve")


def test_format_money() -> None:
    assert format_money(123456) == "$1,234.56"
    assert format_money(5) == "$0.05"
    assert format_money(-250) == "-$2.50"


def test_plain_amount() -> None:
    assert plain_amount(123456) == "1234.56"
    assert plain_amount(-5) == "-0.05"
