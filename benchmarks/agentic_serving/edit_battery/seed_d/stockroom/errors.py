"""Errors the stockroom code raises on purpose."""

from __future__ import annotations


class StockError(Exception):
    """Base class for every error the package raises on purpose."""


class NotFoundError(StockError):
    """An item, bin or movement that does not exist."""


class InsufficientStockError(StockError):
    """A shipment or adjustment asks for more units than the bin holds."""


class CapacityExceededError(StockError):
    """A lot does not fit in the space the bin has left."""


class AlreadyPostedError(StockError):
    """The movement has been posted already."""


class InvalidRecordError(StockError):
    """An item, bin or quantity that fails validation."""
