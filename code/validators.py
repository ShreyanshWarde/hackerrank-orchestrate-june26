"""Validate and normalize VLM predictions."""

from __future__ import annotations

import difflib
from typing import Any

from config import (
    CLAIM_STATUS,
    ISSUE_TYPES,
    OBJECT_PARTS_BY_CLAIM_OBJECT,
    RISK_FLAGS,
    SEVERITY,
)
from image_utils import extract_image_id, parse_image_paths


def _closest(value: str, allowed: list[str], default: str) -> str:
    cleaned = (value or "").strip().lower().replace(" ", "_")
    if cleaned in allowed:
        return cleaned
    match = difflib.get_close_matches(cleaned, allowed, n=1, cutoff=0.6)
    return match[0] if match else default


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _normalize_risk_flags(flags: Any) -> list[str]:
    if flags is None:
        return []
    if isinstance(flags, str):
        if flags.strip().lower() == "none" or not flags.strip():
            return []
        parts = [p.strip() for p in flags.replace(",", ";").split(";") if p.strip()]
    elif isinstance(flags, list):
        parts = [str(p).strip() for p in flags if str(p).strip()]
    else:
        return []

    normalized = []
    for part in parts:
        clamped = _closest(part, RISK_FLAGS, "")
        if clamped and clamped != "none" and clamped not in normalized:
            normalized.append(clamped)
    return normalized


def _merge_history_flags(risk_flags: list[str], history_flags: str) -> list[str]:
    if not history_flags or history_flags.strip().lower() == "none":
        return risk_flags

    history_parts = [
        p.strip()
        for p in history_flags.replace(",", ";").split(";")
        if p.strip() and p.strip().lower() != "none"
    ]
    for flag in history_parts:
        clamped = _closest(flag, RISK_FLAGS, "")
        if clamped and clamped != "none" and clamped not in risk_flags:
            risk_flags.append(clamped)
    return risk_flags


def _format_risk_flags(flags: list[str]) -> str:
    if not flags:
        return "none"
    return ";".join(sorted(set(flags)))


def _normalize_supporting_ids(
    ids: Any, image_paths: str
) -> str:
    valid_ids = {extract_image_id(p) for p in parse_image_paths(image_paths)}
    if ids is None:
        return "none"

    if isinstance(ids, str):
        if ids.strip().lower() == "none" or not ids.strip():
            return "none"
        parts = [p.strip() for p in ids.replace(",", ";").split(";") if p.strip()]
    elif isinstance(ids, list):
        parts = [str(p).strip() for p in ids if str(p).strip()]
    else:
        return "none"

    filtered = [p for p in parts if p in valid_ids]
    return ";".join(filtered) if filtered else "none"


def validate_prediction(
    prediction: dict[str, Any],
    claim_object: str,
    image_paths: str,
    history_flags: str = "none",
) -> dict[str, Any]:
    """Clamp enums, merge history flags, and normalize output fields."""
    claim_object = (claim_object or "").strip().lower()
    allowed_parts = OBJECT_PARTS_BY_CLAIM_OBJECT.get(claim_object, ["unknown"])

    risk_flags = _normalize_risk_flags(prediction.get("risk_flags"))
    risk_flags = _merge_history_flags(risk_flags, history_flags)

    result = {
        "evidence_standard_met": _normalize_bool(prediction.get("evidence_standard_met")),
        "evidence_standard_met_reason": str(
            prediction.get("evidence_standard_met_reason", "")
        ).strip()
        or "No reason provided.",
        "risk_flags": _format_risk_flags(risk_flags),
        "issue_type": _closest(
            str(prediction.get("issue_type", "")),
            ISSUE_TYPES,
            "unknown",
        ),
        "object_part": _closest(
            str(prediction.get("object_part", "")),
            allowed_parts,
            "unknown",
        ),
        "claim_status": _closest(
            str(prediction.get("claim_status", "")),
            CLAIM_STATUS,
            "not_enough_information",
        ),
        "claim_status_justification": str(
            prediction.get("claim_status_justification", "")
        ).strip()
        or "No justification provided.",
        "supporting_image_ids": _normalize_supporting_ids(
            prediction.get("supporting_image_ids"), image_paths
        ),
        "valid_image": _normalize_bool(prediction.get("valid_image")),
        "severity": _closest(
            str(prediction.get("severity", "")),
            SEVERITY,
            "unknown",
        ),
    }

    if not result["evidence_standard_met_reason"]:
        result["evidence_standard_met_reason"] = "Evidence sufficiency could not be determined."

    return result
