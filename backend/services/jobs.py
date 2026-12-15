"""Background jobs (dataset preparation, ONNX export, YOLO training).

Every job is a subprocess writing a log file; the row in ``training_jobs`` is
updated when it exits. The reference project only printed CLI instructions to
the browser, which is why its Training page could not do anything.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import config
from database import crud, session_scope

LOG_DIR = config.RUNS_DIR / "logs"


def python_executable() -> str:
    return sys.executable


def _job_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    root = str(config.REPO_ROOT)
    env["PYTHONPATH"] = root if not existing else root + os.pathsep + existing
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def start_job(
    db: Any,
    kind: str,
    params: dict[str, Any],
    argv: list[str],
    message: str | None = None,
) -> Any:
    """Register a job row and launch ``argv`` in a daemon thread."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{kind}-{int(time.time())}-{os.getpid()}.log"
    job = crud.create_job(
        db,
        kind=kind,
        params=params,
        command=" ".join(argv),
        log_path=str(log_path),
        status="running",
    )
    thread = threading.Thread(
        target=_execute,
        args=(job.id, argv, log_path),
        daemon=True,
        name=f"job-{job.id}",
    )
    thread.start()
    if message:
        crud.update_job(db, job, message=message)
    return job


def _execute(job_id: int, argv: list[str], log_path: Path) -> None:
    db = session_scope()
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            log.write("$ " + " ".join(argv) + "\n\n")
            log.flush()
            completed = subprocess.run(
                argv,
                cwd=str(config.REPO_ROOT),
                env=_job_env(),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        job = crud.get_job(db, job_id)
        if job is not None:
            crud.update_job(
                db,
                job,
                status="succeeded" if completed.returncode == 0 else "failed",
                returncode=completed.returncode,
            )
    except Exception as exc:  # noqa: BLE001 - the message is shown in the UI
        job = crud.get_job(db, job_id)
        if job is not None:
            crud.update_job(db, job, status="failed", message=f"{type(exc).__name__}: {exc}")
    finally:
        db.close()


def read_log(log_path: str | None, tail: int = 400) -> str:
    if not log_path:
        return ""
    path = Path(log_path)
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail:])
