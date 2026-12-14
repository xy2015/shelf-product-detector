"""Data models shared by detection, annotation and report modules."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Any


@dataclass
class Sku:
    """A reference product in the SKU library."""

    sku_id: str
    name: str
    reference: str
    threshold: float = 0.72


@dataclass
class Detection:
    """One detected product bounding box."""

    sku_id: str
    sku_name: str
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def bbox(self) -> List[int]:
        return [self.x, self.y, self.w, self.h]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["bbox"] = self.bbox
        return data


@dataclass
class Report:
    """Detection result for one shelf image."""

    image: str
    width: int
    height: int
    detections: List[Detection]

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image": self.image,
            "width": self.width,
            "height": self.height,
            "detection_count": self.detection_count,
            "detections": [detection.to_dict() for detection in self.detections],
        }
