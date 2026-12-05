"""Invoice data model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .money import to_cents


@dataclass
class LineItem:
    description: str
    quantity: int
    unit_cents: int
    taxable: bool = True

    @property
    def total_cents(self) -> int:
        return self.quantity * self.unit_cents


@dataclass
class Payment:
    amount_cents: int
    paid_on: date
    method: str = "bank"


@dataclass
class Invoice:
    number: str
    customer: str
    issued: date
    due: date
    items: list[LineItem] = field(default_factory=list)
    payments: list[Payment] = field(default_factory=list)
    region: str = "default"
    discount_code: str | None = None
    status: str = "open"

    @property
    def is_void(self) -> bool:
        return self.status == "void"

    def add_item(
        self,
        description: str,
        quantity: int,
        unit_price: str | int | float,
        taxable: bool = True,
    ) -> LineItem:
        """Add a line; unit_price is in dollars."""
        item = LineItem(description, quantity, to_cents(unit_price), taxable)
        self.items.append(item)
        return item

    def add_payment(
        self, amount_cents: int, paid_on: date, method: str = "bank"
    ) -> Payment:
        payment = Payment(amount_cents, paid_on, method)
        self.payments.append(payment)
        return payment

    def void(self) -> None:
        self.status = "void"
