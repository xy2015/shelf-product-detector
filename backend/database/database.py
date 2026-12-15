"""Engine / session helpers for the SQLite store."""

from __future__ import annotations

from collections.abc import Iterator

import config
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

_connect_args = {"check_same_thread": False} if config.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(config.DATABASE_URL, connect_args=_connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def session_scope() -> Session:
    """Session for background workers that cannot use FastAPI dependencies."""

    return SessionLocal()
