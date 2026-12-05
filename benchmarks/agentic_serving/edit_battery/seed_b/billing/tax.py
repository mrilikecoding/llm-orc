"""Sales tax. Rates live in rates.json, one rate per region code."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from .models import Invoice
from .money import round_cents

RATES_FILE = Path(__file__).with_name("rates.json")


def load_rates() -> dict[str, Decimal]:
    """Region code to rate; the "default" key is used for unknown regions."""
    raw = json.loads(RATES_FILE.read_text(encoding="utf-8"))
    rates = {region: Decimal(rate) for region, rate in raw["regions"].items()}
    rates["default"] = Decimal(raw["default"])
    return rates


def rate_for(region: str) -> Decimal:
    rates = load_rates()
    return rates.get(region.upper(), rates["default"])


def line_tax(cents: int, rate: Decimal) -> int:
    """Tax on one line total, in whole cents."""
    return round_cents(Decimal(cents) * rate)


def invoice_tax(invoice: Invoice) -> int:
    """Tax is worked out per taxable line and the lines are added up."""
    rate = rate_for(invoice.region)
    return sum(line_tax(i.total_cents, rate) for i in invoice.items if i.taxable)
