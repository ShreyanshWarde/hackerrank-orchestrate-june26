"""Checkpoint save/load for resumable claim processing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import CHECKPOINT_DIR


def checkpoint_path(index: int) -> Path:
    return CHECKPOINT_DIR / f"claim_{index:04d}.json"


def save_checkpoint(index: int, data: dict[str, Any]) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(index)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_checkpoint(index: int) -> dict[str, Any] | None:
    path = checkpoint_path(index)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def has_checkpoint(index: int) -> bool:
    return checkpoint_path(index).exists()


def clear_checkpoints() -> None:
    if not CHECKPOINT_DIR.exists():
        return
    for path in CHECKPOINT_DIR.glob("claim_*.json"):
        path.unlink()
