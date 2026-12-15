"""Backend registry and factory."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from ..config import OnnxConfig, TemplateConfig
from .base import DetectionBackend
from .onnx_yolo import OnnxYoloBackend
from .template import TemplateBackend

__all__ = [
    "DetectionBackend",
    "TemplateBackend",
    "OnnxYoloBackend",
    "build_backend",
    "available_backends",
    "register_backend",
]

_REGISTRY: dict[str, Callable[..., DetectionBackend]] = {
    "template": TemplateBackend,
    "onnx": OnnxYoloBackend,
}


def register_backend(name: str, factory: Callable[..., DetectionBackend]) -> None:
    """Register a custom backend so the CLI can select it by name."""

    if not name:
        raise ValueError("backend name must not be empty")
    _REGISTRY[name] = factory


def available_backends() -> list[str]:
    return sorted(_REGISTRY)


def build_backend(
    name: str,
    *,
    model_path: str | None = None,
    names: list[str] | None = None,
    confidence: float = 0.35,
    iou_threshold: float | None = None,
    input_size: int = 0,
    template_config: TemplateConfig | None = None,
    onnx_config: OnnxConfig | None = None,
    **kwargs: Any,
) -> DetectionBackend:
    """Create a detection backend by name.

    ``template`` is the default offline OpenCV backend; ``onnx`` requires a model
    path. Custom backends can be added with :func:`register_backend`.
    """

    if name not in _REGISTRY:
        raise ValueError(
            f"unknown backend: {name!r}; available: {', '.join(available_backends())}"
        )

    if name == "template":
        if template_config is None:
            template_config = TemplateConfig()
        if iou_threshold is not None:
            template_config = dataclasses.replace(
                template_config, iou_threshold=iou_threshold
            )
        return TemplateBackend(config=template_config, **kwargs)

    if not model_path:
        raise ValueError("the onnx backend requires a model path (--model)")
    if onnx_config is None:
        overrides: dict[str, Any] = {"confidence": confidence, "input_size": input_size}
        if iou_threshold is not None:
            overrides["iou_threshold"] = iou_threshold
        onnx_config = OnnxConfig(**overrides)
    return OnnxYoloBackend(
        model_path=model_path, names=names, config=onnx_config, **kwargs
    )
