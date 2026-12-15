"""Pydantic request models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DetectRequest(BaseModel):
    image_path: str = Field(..., description="Absolute path of an uploaded image")
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    backend: str | None = Field(default=None, description="template | onnx")
    save_result: bool = True
    with_analysis: bool = True


class SkuCreate(BaseModel):
    sku_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    category: str = ""
    brand: str = ""
    threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    reference_image: str | None = None
    retail_price: float = Field(default=0.0, ge=0.0)
    width_cm: float = Field(default=0.0, ge=0.0)
    height_cm: float = Field(default=0.0, ge=0.0)


class SkuUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    category: str | None = None
    brand: str | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    retail_price: float | None = Field(default=None, ge=0.0)
    width_cm: float | None = Field(default=None, ge=0.0)
    height_cm: float | None = Field(default=None, ge=0.0)


class LabelBox(BaseModel):
    """One YOLO box: class index plus normalised centre/width/height."""

    cls: int = Field(..., ge=0)
    cx: float = Field(..., ge=0.0, le=1.0)
    cy: float = Field(..., ge=0.0, le=1.0)
    w: float = Field(..., gt=0.0, le=1.0)
    h: float = Field(..., gt=0.0, le=1.0)


class LabelsPayload(BaseModel):
    boxes: list[LabelBox] = Field(default_factory=list)


class PrepareRequest(BaseModel):
    val_ratio: float = Field(default=0.2, ge=0.05, le=0.5)


class TrainRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=1000)
    imgsz: int = Field(default=640, ge=160, le=2048)
    batch: int = Field(default=16, ge=1, le=256)
    device: str = "cpu"
    model: str = "yolov8n.pt"
    data: str | None = None


class ExportRequest(BaseModel):
    weights: str | None = None
    imgsz: int = Field(default=640, ge=160, le=2048)
    opset: int = Field(default=12, ge=9, le=20)
