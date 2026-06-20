"""Image loading, resizing, and encoding utilities."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from config import DATASET_DIR, IMAGE_JPEG_QUALITY, IMAGE_MAX_EDGE, REPO_ROOT


@dataclass
class EncodedImage:
    image_id: str
    path: str
    base64_data: str
    media_type: str = "image/jpeg"
    missing: bool = False


def resolve_image_path(image_path: str) -> Path:
    """Resolve a CSV image path to an absolute filesystem path."""
    path = Path(image_path)
    if path.is_absolute() and path.exists():
        return path

    candidates = [
        REPO_ROOT / image_path,
        DATASET_DIR / image_path,
        REPO_ROOT / "dataset" / image_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return REPO_ROOT / image_path


def extract_image_id(image_path: str) -> str:
    """Return filename stem, e.g. images/test/case_001/img_1.jpg -> img_1."""
    return Path(image_path).stem


def parse_image_paths(image_paths: str) -> list[str]:
    """Split semicolon-separated image paths."""
    return [p.strip() for p in image_paths.split(";") if p.strip()]


def load_and_encode_image(image_path: str) -> EncodedImage:
    """Load image, resize if needed, return base64 JPEG."""
    image_id = extract_image_id(image_path)
    resolved = resolve_image_path(image_path)

    if not resolved.exists():
        return EncodedImage(
            image_id=image_id,
            path=image_path,
            base64_data="",
            missing=True,
        )

    with Image.open(resolved) as img:
        img = img.convert("RGB")
        width, height = img.size
        long_edge = max(width, height)
        if long_edge > IMAGE_MAX_EDGE:
            scale = IMAGE_MAX_EDGE / long_edge
            new_size = (int(width * scale), int(height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=IMAGE_JPEG_QUALITY, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return EncodedImage(
        image_id=image_id,
        path=image_path,
        base64_data=encoded,
    )


def load_images(image_paths: str) -> list[EncodedImage]:
    """Load and encode all images for a claim."""
    return [load_and_encode_image(p) for p in parse_image_paths(image_paths)]
