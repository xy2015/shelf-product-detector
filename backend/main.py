"""FastAPI application entry point.

Run from the ``backend`` directory::

    uvicorn main:app --reload --port 8000

or ``python -m backend.main`` from the repository root.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent
for _entry in (str(_BACKEND_DIR.parent), str(_BACKEND_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import config  # noqa: E402
from database import crud, get_db, init_db  # noqa: E402
from fastapi import Depends, FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from routers import annotate, detection, report, skus, training, upload  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from shelf_detector import __version__ as detector_version  # noqa: E402
from shelf_detector import available_backends  # noqa: E402

SERVICE_VERSION = "0.3.6"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Shelf Product Detector",
    description=(
        "货架商品识别与陈列分析：模板匹配 / ONNX 双后端，"
        "SKU 库、检测记录、标注与训练闭环。"
    ),
    version=SERVICE_VERSION,
    lifespan=lifespan,
)

@app.middleware("http")
async def security_headers(request, call_next):
    # 上传图/导出文件与控制台同源提供：禁止 MIME 嗅探、禁止被第三方
    # 页面 iframe 嵌套（点击劫持），外链不带来源 URL。
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault(
        "Referrer-Policy", "strict-origin-when-cross-origin"
    )
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/uploads", StaticFiles(directory=str(config.UPLOAD_DIR)), name="uploads"
)

app.include_router(upload.router)
app.include_router(detection.router)
app.include_router(skus.router)
app.include_router(report.router)
app.include_router(annotate.router)
app.include_router(training.router)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": config.SERVICE_NAME,
        "version": SERVICE_VERSION,
    }


@app.get("/api/meta")
def meta(db: Session = Depends(get_db)) -> dict[str, object]:
    return {
        "service": config.SERVICE_NAME,
        "version": SERVICE_VERSION,
        "detector_version": detector_version,
        "backends": available_backends(),
        "default_backend": config.DETECTOR_BACKEND,
        "analysis_enabled": config.ANALYSIS_ENABLED,
        "sku_count": crud.count_skus(db),
        "onnx_model": config.ONNX_MODEL_PATH or None,
        "frontend": config.FRONTEND_DIST.is_dir(),
    }


if config.FRONTEND_DIST.is_dir():
    # A built console can be served by the same process, no extra web server.
    # ``index.html`` is returned for client-side routes (/detection, /library…)
    # while /api and /uploads keep their normal 404s.
    app.mount(
        "/assets",
        StaticFiles(directory=str(config.FRONTEND_DIST / "assets")),
        name="assets",
    )

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_console(full_path: str):
        if full_path.startswith(("api/", "uploads/", "assets/")):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = (config.FRONTEND_DIST / full_path).resolve()
        if (
            full_path
            and candidate.is_file()
            and config.FRONTEND_DIST.resolve() in candidate.parents
        ):
            return FileResponse(candidate)
        return FileResponse(config.FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=True)
