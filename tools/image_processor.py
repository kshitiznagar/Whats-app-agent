"""Image processing tool (Phase 5 — Multimodal intelligence)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image

from models.vision_model import VisionModel


def describe_image(
    image_path: str,
    prompt: str = "",
    vision_model: Optional[VisionModel] = None,
) -> str:
    """Analyze an image file and return a human-readable description."""
    model = vision_model or VisionModel()
    return model.analyze_image(image_path, prompt=prompt)


def create_thumbnail(
    image_path: str | Path,
    output_path: Optional[str | Path] = None,
    max_size: tuple[int, int] = (512, 512),
) -> Path:
    """Generate a resized thumbnail copy of an image."""
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"Image not found: {src}")
    dest = Path(output_path) if output_path else src.with_name(f"{src.stem}_thumb{src.suffix}")
    with Image.open(src) as img:
        copy = img.copy()
        copy.thumbnail(max_size)
        copy.save(dest)
    return dest
