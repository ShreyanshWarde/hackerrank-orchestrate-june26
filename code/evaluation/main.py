"""Evaluation metrics and output validation."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# Allow running from repo root or code/
CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import (  # noqa: E402
    CLAIM_STATUS,
    CLAIMS_CSV,
    ISSUE_TYPES,
    OUTPUT_COLUMNS,
    OUTPUT_CSV_ROOT,
    RISK_FLAGS,
    SAMPLE_CLAIMS_CSV,
    SEVERITY,
)


PREDICTION_FIELDS = [
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("")


def field_accuracy(expected: pd.DataFrame, predicted: pd.DataFrame, field: str) -> float:
    exp = expected[field].astype(str).str.strip().str.lower()
    pred = predicted[field].astype(str).str.strip().str.lower()
    return (exp == pred).mean()


def risk_flags_f1(expected: str, predicted: str) -> tuple[float, float, float]:
    def parse_flags(s: str) -> set[str]:
        if not s or s.strip().lower() == "none":
            return set()
        return set(p.strip() for p in s.split(";") if p.strip())

    exp_set = parse_flags(expected)
    pred_set = parse_flags(predicted)
    if not exp_set and not pred_set:
        return 1.0, 1.0, 1.0
    tp = len(exp_set & pred_set)
    fp = len(pred_set - exp_set)
    fn = len(exp_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def confusion_matrix(expected: pd.Series, predicted: pd.Series) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {s: {t: 0 for t in CLAIM_STATUS} for s in CLAIM_STATUS}
    for exp, pred in zip(expected, predicted):
        exp = exp.strip().lower()
        pred = pred.strip().lower()
        if exp in matrix and pred in matrix[exp]:
            matrix[exp][pred] += 1
    return matrix


def print_mismatches(expected: pd.DataFrame, predicted: pd.DataFrame) -> None:
    print("\n=== claim_status MISMATCHES ===")
    for idx in range(len(expected)):
        exp_status = expected.iloc[idx]["claim_status"].strip().lower()
        pred_status = predicted.iloc[idx]["claim_status"].strip().lower()
        if exp_status != pred_status:
            user_id = expected.iloc[idx]["user_id"]
            image_paths = expected.iloc[idx]["image_paths"]
            case = image_paths.split("/")[-2] if "/" in image_paths else image_paths
            print(f"  [{idx}] {case} user={user_id}: expected={exp_status}, got={pred_status}")


def evaluate(predictions_path: Path) -> dict:
    expected = load_predictions(SAMPLE_CLAIMS_CSV)
    predicted = load_predictions(predictions_path)

    if len(predicted) != len(expected):
        print(f"WARNING: row count mismatch expected={len(expected)} predicted={len(predicted)}")

    n = min(len(expected), len(predicted))
    expected = expected.iloc[:n].reset_index(drop=True)
    predicted = predicted.iloc[:n].reset_index(drop=True)

    results = {"n": n, "fields": {}, "claim_status_accuracy": 0.0, "confusion": {}}

    for field in PREDICTION_FIELDS:
        acc = field_accuracy(expected, predicted, field)
        results["fields"][field] = acc
        print(f"  {field}: {acc:.1%}")

    claim_acc = field_accuracy(expected, predicted, "claim_status")
    results["claim_status_accuracy"] = claim_acc
    print(f"\nclaim_status accuracy: {claim_acc:.1%} ({int(claim_acc * n)}/{n})")

    exp_status = expected["claim_status"].str.strip().str.lower()
    pred_status = predicted["claim_status"].str.strip().str.lower()
    results["confusion"] = confusion_matrix(exp_status, pred_status)

    print("\n=== claim_status CONFUSION MATRIX ===")
    print(f"{'':>25} " + " ".join(f"{s:>22}" for s in CLAIM_STATUS))
    for exp_label in CLAIM_STATUS:
        row = results["confusion"][exp_label]
        print(f"{exp_label:>25} " + " ".join(f"{row[t]:>22}" for t in CLAIM_STATUS))

    print_mismatches(expected, predicted)
    return results


def validate_output(output_path: Path, claims_path: Path) -> bool:
    """Validate production output against schema and claims.csv."""
    print(f"\n=== OUTPUT VALIDATION: {output_path} ===")
    ok = True

    if not output_path.exists():
        print("FAIL: output file does not exist")
        return False

    df = load_predictions(output_path)
    claims = load_predictions(claims_path)

    if list(df.columns) != OUTPUT_COLUMNS:
        print(f"FAIL: column order mismatch")
        print(f"  expected: {OUTPUT_COLUMNS}")
        print(f"  got:      {list(df.columns)}")
        ok = False

    if len(df) != len(claims):
        print(f"FAIL: row count {len(df)} != {len(claims)}")
        ok = False
    else:
        print(f"Row count OK: {len(df)}")

    for col in ["user_id", "image_paths", "user_claim", "claim_object"]:
        if len(df) == len(claims):
            mismatches = (df[col].astype(str) != claims[col].astype(str)).sum()
            if mismatches:
                print(f"FAIL: {mismatches} input field mismatches in {col}")
                ok = False

    for field in PREDICTION_FIELDS:
        empty = df[field].astype(str).str.strip().eq("").sum()
        if empty:
            print(f"FAIL: {empty} empty values in {field}")
            ok = False

    for i, row in df.iterrows():
        status = row["claim_status"].strip().lower()
        if status not in CLAIM_STATUS:
            print(f"FAIL: row {i} invalid claim_status={status}")
            ok = False
        issue = row["issue_type"].strip().lower()
        if issue not in ISSUE_TYPES:
            print(f"FAIL: row {i} invalid issue_type={issue}")
            ok = False
        sev = row["severity"].strip().lower()
        if sev not in SEVERITY:
            print(f"FAIL: row {i} invalid severity={sev}")
            ok = False
        flags = row["risk_flags"].strip().lower()
        if flags != "none":
            for f in flags.split(";"):
                if f.strip() not in RISK_FLAGS:
                    print(f"FAIL: row {i} invalid risk_flag={f}")
                    ok = False

    if ok:
        print("PASS: output validation successful")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate evidence review predictions")
    parser.add_argument(
        "--predictions",
        type=str,
        default=str(OUTPUT_CSV_ROOT),
        help="Path to predictions CSV",
    )
    parser.add_argument(
        "--validate-output",
        action="store_true",
        help="Validate production output against claims.csv",
    )
    args = parser.parse_args()

    predictions_path = Path(args.predictions)

    if args.validate_output:
        ok = validate_output(predictions_path, Path(CLAIMS_CSV))
        sys.exit(0 if ok else 1)

    print(f"=== EVALUATION: {predictions_path} vs {SAMPLE_CLAIMS_CSV} ===\n")
    results = evaluate(predictions_path)
    sys.exit(0 if results["claim_status_accuracy"] >= 0.8 else 1)


if __name__ == "__main__":
    main()
