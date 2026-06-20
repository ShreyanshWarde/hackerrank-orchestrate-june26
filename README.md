# ClaimGuard: Multi-Modal Evidence Review

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![AI Provider](https://img.shields.io/badge/AI_Provider-Google_Gemini-orange?logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## Executive Summary

ClaimGuard is an asynchronous, multi-modal verification engine built to autonomously process damage reports. The system ingests raw conversational transcripts, historical user risk profiles, and photographic evidence, feeding them into a heavily constrained Google Gemini pipeline. Through a robust model-rotation and exponential backoff strategy, the system bypasses free-tier API limitations to consistently extract guaranteed schema-compliant JSON decisions.

In the real world, manual claims verification is a massive operational bottleneck costing insurers and enterprise platforms millions in adjuster hours and fraudulent payouts. ClaimGuard instantly triages incoming reports—catching contradictory visual evidence, stock photography, and mismatched claims at the exact moment of ingestion. This dramatically reduces manual review overhead and accelerates legitimate claim settlements.

## System Architecture

The pipeline processes each piece of data through the following autonomous sequence:
1. **Data Ingestion**: The system reads the primary input (`claims.csv`) and cross-references external contexts like user history and structural evidence requirements.
2. **Prompt Compilation**: A dedicated builder merges the chat transcript, historical risk, and guidelines into a single, compact system instruction set designed to enforce structured reasoning.
3. **Multi-Modal Execution**: The photographic evidence and system prompt are dispatched to the Gemini Vision API.
4. **Resiliency Layer**: If a `429 Quota Exhausted` limit is hit, the processor seamlessly rotates execution to the next available Gemini model tier in its fallback array without dropping the claim.
5. **Validation & Extraction**: The raw LLM response passes through a regex extraction layer to strip markdown block tags, guaranteeing the final output is 100% valid JSON ready for `output.csv`.

```mermaid
graph TD
    subgraph Data Ingestion
        A1[(claims.csv)] --> B(PromptBuilder)
        A2[(user_history.csv)] --> B
        A3[(evidence_requirements.csv)] --> B
    end

    subgraph User Input
        Img[Photographic Evidence] --> C(ClaimProcessor)
    end

    B -- "Compiled System Prompt" --> C

    subgraph Multi-Modal Execution & Resiliency
        C --> D{Google Gemini API}
        D -- "429 Quota Exhausted" --> E[Model Rotation Strategy]
        E -. "Retry with next tier model" .-> D
    end

    subgraph Validation & Extraction
        D -- "Raw LLM Output" --> F[Regex/Markdown Stripper]
        F --> G{JSON Schema Validation}
        G -- "Valid JSON" --> H[(output.csv)]
    end
```

## Empirical Performance Metrics

Based on the latest production and evaluation runs against the final dataset:

| Metric | Result |
|--------|--------|
| **JSON Schema Compliance Rate** | 100% (44/44 rows successfully parsed) |
| **Contradiction / Fraud Catch Rate** | 90.0% accuracy (18/20 sample set) |
| **Pipeline Throughput / API Success Rate** | 100% completion via Model Rotation |

## Tech Stack

The architecture relies on the following core dependencies:
* **Core Language:** Python 3.10+
* **Asynchronous Orchestration:** `asyncio`
* **AI Provider SDK:** `google-genai>=1.0`
* **Data Processing:** `pandas>=2.0`
* **Image Processing:** `Pillow>=10.0`
* **Environment Management:** `python-dotenv>=1.0`

## Getting Started

Follow these steps to deploy the system locally.

### Prerequisites & Installation
Ensure you have Python 3.10+ installed. Clone the repository and install the required dependencies:
```bash
pip install -r code/requirements.txt
```

### Environment Variables

Create a `.env` file in the root directory and populate it with the following required configuration:

| Variable | Description | Required |
|----------|-------------|----------|
| `GOOGLE_API_KEY` | Your Google Gemini API Key used to authenticate with the LLM. | **Yes** |

## System in Action (Proof of Concept)

Below is a real input-output pair proving the system's ability to detect mismatched and contradictory visual evidence.

### Input Evidence
**User Claim Context:** "Customer: Hi, I am not sure which photo is clearest, but my side mirror is the issue. | Support: What happened to it? | Customer: It seems missing or broken after the car was parked outside."

**Input Image (`dataset/images/test/case_005/img_1.jpg`):**  
<img src="dataset/images/test/case_005/img_1.jpg" width="400" alt="Intact side mirror">

### Generated Output
```json
{
  "claim_status": "contradicted",
  "issue_type": "none",
  "object_part": "side_mirror",
  "risk_flags": "claim_mismatch;damage_not_visible",
  "claim_status_justification": "The side mirror is clearly visible in img_1 and shows no signs of being missing or broken. The photographic evidence directly contradicts the user's claim.",
  "valid_image": true
}
```

## Usage

Navigate to the `code/` directory to trigger the pipeline scripts.

### 1. Execute Main Batch Pipeline
Run the asynchronous processor against the full dataset to generate `output.csv`.
```bash
cd code
python main.py
```

### 2. Validate Final Output Schema
Verify that the generated output strictly complies with all enum definitions and schema requirements.
```bash
cd code
python evaluation/main.py --validate-output --predictions ../output.csv
```

### 3. Run Evaluation Suite
Execute the strategy comparison engine against the sample dataset ground truth to calculate system accuracy.
```bash
cd code
python evaluation/compare_strategies.py
```
