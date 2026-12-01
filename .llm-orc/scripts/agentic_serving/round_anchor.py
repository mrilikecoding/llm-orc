#!/usr/bin/env python3
"""A build round's anchor: a node that always succeeds.

A node is skipped when none of its dependencies succeeded, and a node that
runs under ``on_dependency_failure: run`` does not count as succeeded for the
nodes after it. A round whose model seat fails would therefore skip every
node after it, gather included, and end without an envelope. ``gather``
depends on this node as well as on the seats, so it runs on whatever exists.
It reads nothing and prints an empty line; nothing reads that.
"""

from __future__ import annotations


def main() -> None:
    print("")


if __name__ == "__main__":
    main()
