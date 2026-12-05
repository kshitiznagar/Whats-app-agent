"""Vision model wrapper for image understanding (Phase 5 — Multimodal intelligence)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageStat


class VisionModel:
    """Inspects images via Pillow and optionally runs a HF image-to-text model."""

    def __init__(self, model_name: str = "") -> None:
        self.model_name = model_name
        self._pipeline = None

    def _load_pipeline(self) -> None:
        if not self.model_name or self._pipeline is not None:
            return
        from transformers import pipeline

        self._pipeline = pipeline("image-to-text", model=self.model_name)

    def inspect_metadata(self, image_path: str | Path) -> dict:
        """Extract dimensions, format, color statistics, and basic EXIF info."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        with Image.open(path) as img:
            width, height = img.size
            fmt = img.format or path.suffix.lstrip(".").upper()
            mode = img.mode
            rgb = img.convert("RGB")
            stat = ImageStat.Stat(rgb)
            mean_rgb = [round(v, 1) for v in stat.mean]
            brightness = round(sum(mean_rgb) / 3.0, 1)
            orientation = (
                "landscape"
                if width > height
                else ("portrait" if height > width else "square")
            )
        return {
            "filename": path.name,
            "format": fmt,
            "mode": mode,
            "width": width,
            "height": height,
            "orientation": orientation,
            "mean_rgb": mean_rgb,
            "brightness": brightness,
        }

    def analyze_image(self, image_path: str, prompt: str = "") -> str:
        """Return a visual caption (if VLM configured) and structured image metadata."""
        meta = self.inspect_metadata(image_path)
        summary = (
            f"Image '{meta['filename']}' ({meta['format']}, {meta['width']}x{meta['height']}, "
            f"{meta['orientation']}, avg brightness {meta['brightness']}/255)."
        )

        if self.model_name:
            try:
                self._load_pipeline()
                with Image.open(image_path) as img:
                    outputs = self._pipeline(img)
                if outputs and isinstance(outputs, list):
                    caption = outputs[0].get("generated_text", "").strip()
                    if caption:
                        summary = f"Caption: {caption}. {summary}"
            except Exception as exc:  # pragma: no cover - depends on external VLM weights
                summary = f"{summary} (VLM caption unavailable: {exc})"

        if prompt:
            return f"{summary} Prompt context: {prompt}"
        return summary
