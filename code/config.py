"""Configuration constants for the evidence review system."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CODE_DIR = REPO_ROOT / "code"
CHECKPOINT_DIR = CODE_DIR / "checkpoints"
LOG_DIR = CODE_DIR / "logs"

CLAIMS_CSV = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS_CSV = DATASET_DIR / "evidence_requirements.csv"
OUTPUT_CSV_ROOT = REPO_ROOT / "output.csv"
OUTPUT_CSV_DATASET = DATASET_DIR / "output.csv"

# --- Gemini model config ---
MODEL = "gemini-2.0-flash-lite"
MODEL_BASELINE = "gemini-flash-lite-latest"
TEMPERATURE = 0
MAX_TOKENS = 4096
IMAGE_MAX_EDGE = 1536
IMAGE_JPEG_QUALITY = 85

MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0
RATE_LIMIT_DELAY = 1.0

CLAIM_STATUS = ["supported", "contradicted", "not_enough_information"]

ISSUE_TYPES = [
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
]

CAR_OBJECT_PARTS = [
    "front_bumper",
    "rear_bumper",
    "door",
    "hood",
    "windshield",
    "side_mirror",
    "headlight",
    "taillight",
    "fender",
    "quarter_panel",
    "body",
    "unknown",
]

LAPTOP_OBJECT_PARTS = [
    "screen",
    "keyboard",
    "trackpad",
    "hinge",
    "lid",
    "corner",
    "port",
    "base",
    "body",
    "unknown",
]

PACKAGE_OBJECT_PARTS = [
    "box",
    "package_corner",
    "package_side",
    "seal",
    "label",
    "contents",
    "item",
    "unknown",
]

OBJECT_PARTS_BY_CLAIM_OBJECT = {
    "car": CAR_OBJECT_PARTS,
    "laptop": LAPTOP_OBJECT_PARTS,
    "package": PACKAGE_OBJECT_PARTS,
}

RISK_FLAGS = [
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
]

SEVERITY = ["none", "low", "medium", "high", "unknown"]

OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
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

FALLBACK_PREDICTION = {
    "evidence_standard_met": False,
    "evidence_standard_met_reason": "Unable to process claim due to API failure.",
    "risk_flags": ["manual_review_required"],
    "issue_type": "unknown",
    "object_part": "unknown",
    "claim_status": "not_enough_information",
    "claim_status_justification": "Claim could not be evaluated automatically and requires manual review.",
    "supporting_image_ids": [],
    "valid_image": False,
    "severity": "unknown",
}
