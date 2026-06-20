"""Compare Strategy A (full prompt + gemini-2.5-flash) vs Strategy B (compact + gemini-2.0-flash)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import (  # noqa: E402
    MODEL,
    MODEL_BASELINE,
    RATE_LIMIT_DELAY,
    REPO_ROOT,
    SAMPLE_CLAIMS_CSV,
)
from claim_processor import process_claim  # noqa: E402
from main import load_reference_data  # noqa: E402


EVAL_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EVAL_DIR / "strategy_comparison.json"


def run_strategy(
    client: genai.Client,
    name: str,
    *,
    model: str,
    compact_prompt: bool,
) -> dict:
    df = pd.read_csv(SAMPLE_CLAIMS_CSV, dtype=str).fillna("")
    input_cols = ["user_id", "image_paths", "user_claim", "claim_object"]
    df = df[input_cols]

    history, evidence = load_reference_data()
    predictions = []
    correct = 0
    total = len(df)

    expected_df = pd.read_csv(SAMPLE_CLAIMS_CSV, dtype=str).fillna("")

    print(f"\n=== Strategy {name}: model={model}, compact={compact_prompt} ===")

    for idx, row in df.iterrows():
        claim_row = row.to_dict()
        user_history = history.get(claim_row["user_id"])
        print(f"  [{idx + 1}/{total}] {claim_row['user_id']}...", end=" ", flush=True)

        prediction = process_claim(
            client,
            claim_row,
            evidence,
            user_history,
            index=idx,
            model=model,
            compact_prompt=compact_prompt,
        )
        predictions.append(prediction)

        exp_status = expected_df.iloc[idx]["claim_status"].strip().lower()
        pred_status = prediction["claim_status"].strip().lower()
        match = exp_status == pred_status
        if match:
            correct += 1
        print(f"{'OK' if match else 'MISS'} (exp={exp_status}, got={pred_status})")

        if idx < total - 1:
            time.sleep(RATE_LIMIT_DELAY)

    accuracy = correct / total if total else 0.0
    print(f"\nStrategy {name} claim_status accuracy: {accuracy:.1%} ({correct}/{total})")

    return {
        "name": name,
        "model": model,
        "compact_prompt": compact_prompt,
        "claim_status_accuracy": accuracy,
        "correct": correct,
        "total": total,
        "predictions": predictions,
    }


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(CODE_DIR / ".env")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    strategy_a = run_strategy(
        client,
        "A",
        model=MODEL,
        compact_prompt=False,
    )

    strategy_b = run_strategy(
        client,
        "B",
        model=MODEL_BASELINE,
        compact_prompt=True,
    )

    winner = "A" if strategy_a["claim_status_accuracy"] >= strategy_b["claim_status_accuracy"] else "B"
    results = {
        "strategy_a": {k: v for k, v in strategy_a.items() if k != "predictions"},
        "strategy_b": {k: v for k, v in strategy_b.items() if k != "predictions"},
        "winner": winner,
    }

    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== COMPARISON COMPLETE ===")
    print(f"Strategy A: {strategy_a['claim_status_accuracy']:.1%}")
    print(f"Strategy B: {strategy_b['claim_status_accuracy']:.1%}")
    print(f"Winner: Strategy {winner}")
    print(f"Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
