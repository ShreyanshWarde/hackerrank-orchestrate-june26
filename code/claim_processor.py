"""Process individual claims via Google Gemini VLM."""

from __future__ import annotations

import json
import time
from typing import Any

from google import genai

from config import (
    FALLBACK_PREDICTION,
    LOG_DIR,
    MAX_RETRIES,
    MAX_TOKENS,
    MODEL,
    RETRY_BASE_DELAY,
    TEMPERATURE,
)
from image_utils import EncodedImage, load_images
from prompt_builder import build_system_prompt, build_user_prompt_text
from validators import validate_prediction


def _log_raw_response(index: int, payload: dict[str, Any]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"{index:04d}_raw.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _missing_image_fallback(image_paths: str) -> dict[str, Any]:
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "One or more submitted image files could not be loaded.",
        "risk_flags": ["damage_not_visible"],
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Required images are missing and the claim cannot be verified.",
        "supporting_image_ids": [],
        "valid_image": False,
        "severity": "unknown",
    }


def _build_gemini_contents(
    claim_row: dict[str, str],
    images: list[EncodedImage],
    evidence_requirements: list[dict[str, str]],
    user_history: dict[str, str] | None,
) -> list:
    """Build Gemini content parts with text + inline images."""
    from google.genai import types

    prompt_text = build_user_prompt_text(
        claim_row, images, evidence_requirements, user_history
    )
    parts = [types.Part.from_text(text=prompt_text)]

    for img in images:
        if img.missing:
            continue
        # Add image label
        parts.append(types.Part.from_text(text=f"Image ID: {img.image_id}"))
        # Add inline image data
        import base64
        image_bytes = base64.b64decode(img.base64_data)
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=img.media_type))

    return [types.Content(role="user", parts=parts)]


def call_vlm(
    client: genai.Client,
    claim_row: dict[str, str],
    images: list[EncodedImage],
    evidence_requirements: list[dict[str, str]],
    user_history: dict[str, str] | None,
    *,
    model: str = MODEL,
    compact_prompt: bool = False,
) -> dict[str, Any]:
    """Call Gemini with JSON output."""
    from google.genai import types

    system_prompt = build_system_prompt(compact=compact_prompt)
    contents = _build_gemini_contents(
        claim_row, images, evidence_requirements, user_history
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
            response_mime_type="application/json",
        ),
    )

    text = response.text or ""
    return _extract_json(text)


def _extract_json(text: str) -> dict[str, Any]:
    """Robustly extract JSON from model response."""
    import re
    
    # Try direct parse first
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last ``` lines
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    # Find JSON object in text
    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError(f"Could not extract JSON from response (length={len(text)}): {text[:200]}", text, 0)


# List of models to rotate through when quota is hit (20 req/day per model)
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-2.5-pro",
    "gemini-flash-lite-latest",
    "gemini-pro-latest",
    "gemini-3-pro-preview",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
]
_current_model_index = 0

def process_claim(
    client: genai.Client,
    claim_row: dict[str, str],
    evidence_requirements: list[dict[str, str]],
    user_history: dict[str, str] | None,
    index: int = 0,
    *,
    model: str = MODEL,
    compact_prompt: bool = False,
) -> dict[str, Any]:
    """Process a single claim with retries, validation, and model rotation."""
    global _current_model_index
    
    images = load_images(claim_row["image_paths"])
    history_flags = (user_history or {}).get("history_flags", "none")

    if any(img.missing for img in images) and all(img.missing for img in images):
        prediction = _missing_image_fallback(claim_row["image_paths"])
        validated = validate_prediction(
            prediction,
            claim_row["claim_object"],
            claim_row["image_paths"],
            history_flags,
        )
        _log_raw_response(index, {"fallback": "all_images_missing", "prediction": validated})
        return validated

    last_error: Exception | None = None
    
    # Try with up to MAX_RETRIES per model, rotating if we hit 429
    for attempt in range(MAX_RETRIES * 3):
        current_model = FALLBACK_MODELS[_current_model_index % len(FALLBACK_MODELS)]
        try:
            raw = call_vlm(
                client,
                claim_row,
                images,
                evidence_requirements,
                user_history,
                model=current_model,
                compact_prompt=compact_prompt,
            )
            validated = validate_prediction(
                raw,
                claim_row["claim_object"],
                claim_row["image_paths"],
                history_flags,
            )
            _log_raw_response(
                index,
                {
                    "attempt": attempt + 1,
                    "model": current_model,
                    "raw": raw,
                    "validated": validated,
                },
            )
            return validated
        except Exception as exc:
            last_error = exc
            err_str = str(exc)
            
            # Rotate model if quota exceeded
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota exceeded" in err_str:
                print(f"    Quota hit for {current_model}. Switching model...")
                _current_model_index += 1
                # Small delay before trying next model
                time.sleep(1.0)
                continue
            
            # For other errors, standard backoff
            delay = RETRY_BASE_DELAY * (2**(attempt % MAX_RETRIES))
            print(f"    Retry {attempt + 1}: {exc}")
            time.sleep(delay)

    fallback = dict(FALLBACK_PREDICTION)
    validated = validate_prediction(
        fallback,
        claim_row["claim_object"],
        claim_row["image_paths"],
        history_flags,
    )
    _log_raw_response(
        index,
        {
            "fallback": "api_failure",
            "error": str(last_error),
            "prediction": validated,
        },
    )
    return validated
