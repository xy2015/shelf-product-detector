"""Create tables and seed the demo SKU library on startup."""

from __future__ import annotations

import config

from .database import SessionLocal, engine
from .models import Base


def init_db() -> None:
    Base.metadata.create_all(bind=engine)

    if not config.SEED_DEMO_ON_STARTUP:
        return

    from .seed import ensure_demo_library

    db = SessionLocal()
    try:
        ensure_demo_library(db)
    finally:
        db.close()
