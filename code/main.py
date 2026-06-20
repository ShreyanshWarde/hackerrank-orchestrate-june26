"""Entry point for the evidence review pipeline."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai

from checkpoint import clear_checkpoints, has_checkpoint, load_checkpoint, save_checkpoint
from claim_processor import process_claim
from config import (
    REPO_ROOT,
    CLAIMS_CSV,
    EVIDENCE_REQUIREMENTS_CSV,
    MODEL,
    OUTPUT_CSV_DATASET,
    OUTPUT_CSV_ROOT,
    RATE_LIMIT_DELAY,
    SAMPLE_CLAIMS_CSV,
    USER_HISTORY_CSV,
)
from image_utils import resolve_image_path
from output_builder import build_output_row, write_output_csv


def load_reference_data() -> tuple[dict[str, dict], list[dict[str, str]]]:
    history_df = pd.read_csv(USER_HISTORY_CSV, dtype=str).fillna("")
    history = {row["user_id"]: row.to_dict() for _, row in history_df.iterrows()}

    evidence_df = pd.read_csv(EVIDENCE_REQUIREMENTS_CSV, dtype=str).fillna("")
    evidence = evidence_df.to_dict(orient="records")
    return history, evidence


def load_claims(sample: bool) -> pd.DataFrame:
    path = SAMPLE_CLAIMS_CSV if sample else CLAIMS_CSV
    df = pd.read_csv(path, dtype=str).fillna("")
    if sample:
        input_cols = ["user_id", "image_paths", "user_claim", "claim_object"]
        return df[input_cols]
    return df


def validate_images(df: pd.DataFrame) -> list[str]:
    errors = []
    for idx, row in df.iterrows():
        for path in row["image_paths"].split(";"):
            path = path.strip()
            if not path:
                continue
            resolved = resolve_image_path(path)
            if not resolved.exists():
                errors.append(f"Row {idx}: missing image {path}")
    return errors


def dry_run(client: genai.Client, sample: bool = True) -> None:
    """Validate paths, images, and API connectivity."""
    print("=== DRY RUN ===")
    df = load_claims(sample=sample)
    print(f"Claims file: {SAMPLE_CLAIMS_CSV if sample else CLAIMS_CSV}")
    print(f"Rows: {len(df)}")

    img_errors = validate_images(df)
    if img_errors:
        print(f"WARNING: {len(img_errors)} missing images (first 5):")
        for err in img_errors[:5]:
            print(f"  {err}")
    else:
        print("All image paths resolve OK.")

    history, evidence = load_reference_data()
    print(f"User history rows: {len(history)}")
    print(f"Evidence requirements: {len(evidence)}")

    # Quick API connectivity check
    print("API smoke test...")
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents="Reply with OK",
        )
        print(f"  API connectivity OK: {response.text.strip()}")
    except Exception as e:
        print(f"FATAL: API connectivity failed: {e}")
        sys.exit(1)

    # Full claim smoke test
    row = df.iloc[0].to_dict()
    user_history = history.get(row["user_id"])
    print(f"Full smoke test on first claim (user_id={row['user_id']})...")
    prediction = process_claim(
        client,
        row,
        evidence,
        user_history,
        index=0,
    )
    if prediction.get("claim_status_justification", "").startswith("Claim could not be evaluated"):
        print(f"WARNING: Smoke test returned fallback prediction (API may have failed)")
        print(f"  claim_status={prediction['claim_status']}")
        print("=== DRY RUN FAILED ===")
        sys.exit(1)
    print(f"Smoke test OK. claim_status={prediction['claim_status']}")
    print("=== DRY RUN PASSED ===")


def run_pipeline(
    client: genai.Client,
    sample: bool = False,
    resume: bool = False,
    output_paths: list[Path] | None = None,
    *,
    model: str | None = None,
    compact_prompt: bool = False,
    clear_existing: bool = False,
) -> list[dict[str, str]]:
    """Process all claims and write output CSV."""
    model = model or MODEL

    if clear_existing and not resume:
        clear_checkpoints()

    df = load_claims(sample=sample)
    history, evidence = load_reference_data()
    output_rows: list[dict[str, str]] = []

    total = len(df)
    print(f"Processing {total} claims (sample={sample}, resume={resume}, model={model})")

    for idx, row in df.iterrows():
        claim_row = row.to_dict()
        if resume and has_checkpoint(idx):
            cached = load_checkpoint(idx)
            if cached and "prediction" in cached:
                print(f"[{idx + 1}/{total}] Skipping (checkpoint)")
                output_rows.append(cached["output_row"])
                continue

        user_history = history.get(claim_row["user_id"])
        print(f"[{idx + 1}/{total}] Processing user_id={claim_row['user_id']}...", end=" ", flush=True)

        prediction = process_claim(
            client,
            claim_row,
            evidence,
            user_history,
            index=idx,
            model=model,
            compact_prompt=compact_prompt,
        )
        output_row = build_output_row(claim_row, prediction)
        output_rows.append(output_row)

        save_checkpoint(
            idx,
            {
                "input": claim_row,
                "prediction": prediction,
                "output_row": output_row,
            },
        )
        print(f"claim_status={prediction['claim_status']}")

        if idx < total - 1:
            time.sleep(RATE_LIMIT_DELAY)

    if output_paths is None:
        output_paths = [OUTPUT_CSV_ROOT, OUTPUT_CSV_DATASET]

    write_output_csv(output_rows, output_paths)
    print(f"\nWrote {len(output_rows)} rows to:")
    for p in output_paths:
        print(f"  {p}")

    return output_rows


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(Path(__file__).parent / ".env")

    parser = argparse.ArgumentParser(description="Multi-Modal Evidence Review System")
    parser.add_argument("--sample", action="store_true", help="Process sample_claims.csv")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Validate setup and run smoke test")
    parser.add_argument("--clear-checkpoints", action="store_true", help="Clear checkpoints before run")
    parser.add_argument("--output", type=str, default=None, help="Single output CSV path")
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set. Add it to .env or environment.")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    if args.dry_run:
        dry_run(client, sample=True)
        return

    output_paths = None
    if args.output:
        output_paths = [Path(args.output)]

    run_pipeline(
        client,
        sample=args.sample,
        resume=args.resume,
        output_paths=output_paths,
        clear_existing=args.clear_checkpoints or not args.resume,
    )


if __name__ == "__main__":
    main()
