"""Assemble output rows and write CSV files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from config import OUTPUT_COLUMNS, OUTPUT_CSV_DATASET, OUTPUT_CSV_ROOT


def build_output_row(input_row: dict[str, str], prediction: dict[str, Any]) -> dict[str, str]:
    """Combine input fields with validated prediction."""
    row = {
        "user_id": input_row["user_id"],
        "image_paths": input_row["image_paths"],
        "user_claim": input_row["user_claim"],
        "claim_object": input_row["claim_object"],
        "evidence_standard_met": str(prediction["evidence_standard_met"]).lower(),
        "evidence_standard_met_reason": prediction["evidence_standard_met_reason"],
        "risk_flags": prediction["risk_flags"],
        "issue_type": prediction["issue_type"],
        "object_part": prediction["object_part"],
        "claim_status": prediction["claim_status"],
        "claim_status_justification": prediction["claim_status_justification"],
        "supporting_image_ids": prediction["supporting_image_ids"],
        "valid_image": str(prediction["valid_image"]).lower(),
        "severity": prediction["severity"],
    }
    return row


def write_output_csv(rows: list[dict[str, str]], paths: list[Path] | None = None) -> None:
    """Write output CSV to one or more paths."""
    if paths is None:
        paths = [OUTPUT_CSV_ROOT, OUTPUT_CSV_DATASET]

    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=OUTPUT_COLUMNS,
                quoting=csv.QUOTE_ALL,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
