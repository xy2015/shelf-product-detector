"""Web backend for shelf-product-detector (FastAPI + SQLAlchemy).

The detector itself lives in the top-level ``shelf_detector`` package; this
package only adds persistence, HTTP endpoints and the training glue, following
the same layout as the ``shelf-goods-vi`` project (``config.py``, ``database/``,
``models/``, ``routers/``, ``training/``).
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BACKEND_DIR.parent

# The backend uses flat imports (``import config``, ``from database import ...``)
# like the reference project, and imports the detector package straight from the
# checkout when it is not installed yet.
for _entry in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

__all__ = ["__version__"]

__version__ = "0.3.4"
