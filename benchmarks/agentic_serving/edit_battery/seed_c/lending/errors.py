"""Errors the lending code raises on purpose."""

from __future__ import annotations


class LendingError(Exception):
    """Base class for every error the package raises on purpose."""


class NotFoundError(LendingError):
    """A book, member or loan that does not exist."""


class LimitReachedError(LendingError):
    """The member already has as many books out as the policy allows."""


class AlreadyOnLoanError(LendingError):
    """The book is out on loan and cannot be borrowed."""


class NotOnLoanError(LendingError):
    """The book has no open loan, so there is nothing to return or renew."""


class RenewalLimitError(LendingError):
    """The loan has been renewed as often as the policy allows."""


class InvalidRecordError(LendingError):
    """A book, member or amount that fails validation."""
