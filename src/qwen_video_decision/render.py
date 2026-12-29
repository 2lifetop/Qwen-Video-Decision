"""Frame drawing primitives and video writer for synthetic decision videos."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

COLOR_BGR = {
    "red": (0, 0, 235),
    "green": (0, 190, 0),
    "blue": (235, 0, 0),
    "yellow": (0, 215, 255),
}

POSITION_X = {"left": 0.16, "center": 0.50, "right": 0.84}
SHAPE_LIST = ("circle", "square", "triangle", "star")


def canvas(width: int, height: int, color=(245, 245, 245)) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = color
    return img


def draw_shape(img, shape: str, color: str, cx: float, cy: float, size: int) -> None:
    bgr = COLOR_BGR[color]
    cx, cy, size = int(cx), int(cy), int(size)
    if shape == "circle":
        cv2.circle(img, (cx, cy), size, bgr, -1, cv2.LINE_AA)
    elif shape == "square":
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), bgr, -1)
    elif shape == "triangle":
        pts = np.array(
            [[cx, cy - size], [cx - size, cy + size], [cx + size, cy + size]], dtype=np.int32
        )
        cv2.fillPoly(img, [pts], bgr, cv2.LINE_AA)
    elif shape == "star":
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            r = size * 1.15 if i % 2 == 0 else size * 0.5
            pts.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
        cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], bgr, cv2.LINE_AA)
    else:
        raise ValueError(f"unknown shape: {shape}")


def draw_text(img, text: str, org: tuple[int, int], scale: float = 0.9, color=(30, 30, 30), thickness: int = 2, center: bool = False) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    if center:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        org = (int(org[0] - tw / 2), int(org[1] + th / 2))
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


def write_video(frames: Iterable[np.ndarray], path: Path, fps: int) -> int:
    """Write frames to an mp4 file and return the frame count."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer for {path}")
    try:
        for frame in frames:
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
    finally:
        writer.release()
    return len(frames)
