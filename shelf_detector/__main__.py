"""Allow ``python -m shelf_detector`` to behave like the ``shelf-detector`` CLI."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
