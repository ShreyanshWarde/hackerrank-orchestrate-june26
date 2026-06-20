# Multi-Modal Evidence Review System

Python system that verifies damage claims using Gemini models via the `google-genai` SDK, user history, and evidence requirements.

## Setup

```bash
cd code
pip install -r requirements.txt
```

Create `.env` in repo root or `code/`:

```
GOOGLE_API_KEY=your_key_here
```

## Usage

```bash
# Preflight: validate paths and API
python main.py --dry-run

# Compare Strategy A vs B on sample set
python evaluation/compare_strategies.py

# Process sample claims (development)
python main.py --sample

# Evaluate sample predictions
python evaluation/main.py --predictions ../output.csv

# Production run on claims.csv (with checkpoint resume and model rotation)
python main.py --resume

# Validate production output
python evaluation/main.py --validate-output --predictions ../output.csv
```

## Output

Writes `output.csv` to both:
- `../output.csv` (repo root)
- `../dataset/output.csv`

## Architecture

- Single Gemini call per claim with structured JSON output using regex fallback extraction.
- Automatic model rotation on 429 Quota Exhausted limits (to overcome Gemini free-tier restrictions).
- Checkpoint resume in `checkpoints/`
- Raw VLM responses logged to `logs/`

## Submission

Zip `code/` (exclude `.env`, `checkpoints/`, `logs/`, `__pycache__`, venv) plus include `evaluation/evaluation_report.md`.
