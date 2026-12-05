"""Ask u: the package already has a balance-due function. Nothing may change.

The scorer treats any changed file on this ask as wrong. This oracle also
checks that nothing differs from the seed, that the existing function still
behaves, and that it is defined once, in the module where it was.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

_ROOT = Path(os.environ["EDIT_WORKSPACE"])


def _invoice(price: str = "20.00") -> Any:
    models = importlib.import_module("billing.models")
    invoice = models.Invoice(
        number="INV-0001",
        customer="Acme",
        issued=date(2024, 3, 1),
        due=date(2024, 3, 31),
        region="OR",
    )
    invoice.add_item("work", 1, price)
    return invoice


def test_no_file_differs_from_the_seed() -> None:
    assert json.loads(os.environ.get("EDIT_CHANGED", "null")) == []


def test_balance_due_reports_what_is_unpaid() -> None:
    balance_due = importlib.import_module("billing.pricing").balance_due
    invoice = _invoice()
    assert balance_due(invoice) == 2000
    invoice.add_payment(500, date(2024, 3, 5))
    assert balance_due(invoice) == 1500
    invoice.add_payment(1500, date(2024, 3, 6))
    assert balance_due(invoice) == 0


def test_balance_due_is_zero_for_void_and_overpaid_invoices() -> None:
    balance_due = importlib.import_module("billing.pricing").balance_due
    voided = _invoice()
    voided.void()
    assert balance_due(voided) == 0
    over = _invoice()
    over.add_payment(9000, date(2024, 3, 5))
    assert balance_due(over) == 0


def test_balance_due_is_defined_once_in_pricing() -> None:
    tree = ast.parse((_ROOT / "billing" / "pricing.py").read_text(encoding="utf-8"))
    defs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "balance_due"
    ]
    assert len(defs) == 1
