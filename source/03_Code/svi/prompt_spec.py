"""Walking-context prompts built from the baseline multimodal template.

The frozen experiment inserts a purpose sentence at the start of paragraph two.
General walking leaves purpose unspecified. Wording, placement and generation
settings are included in the prompt fingerprint. The baseline templates and frozen prompt configuration define the experimental wording.
"""

from __future__ import annotations

import hashlib

from compute_utilities.templates import (
    multimodal_intro_default,
    multimodal_label_a_default,
    multimodal_label_b_default,
    multimodal_outro_default,
    multimodal_outro_reasoning_default,
)

# ---------------------------------------------------------------------------
# Record walking context and reasoning mode separately; legacy T labels have inconsistent meanings.


# ---------------------------------------------------------------------------
WALKING_CONTEXTS = ("general", "utilitarian", "leisure")
REASONING_MODES = ("choice_only", "reason_then_answer")

# Legacy condition aliases are accepted only when reading older configurations.
LEGACY_CONDITION_TO_REASONING_MODE = {"t1": "choice_only", "t2": "reason_then_answer"}

# Purpose sentences used in the frozen experiment.
PURPOSE_SENTENCES = {
    "general": None,  # General walking leaves purpose unspecified.
    "utilitarian": (
        "Imagine you are walking to a specific destination, such as "
        "commuting to work or running an errand."
    ),
    "leisure": (
        "Imagine you are walking for leisure, with no particular destination "
        "in mind."
    ),
}

# Split the baseline introduction at its existing paragraph boundary.


_OPENING_SENTENCE = "The following two images show urban street environments."
_BODY_PARAGRAPH = (
    "Assume that both options are equally convenient in terms of walking "
    "distance and travel time. Based only on what is visibly shown in the "
    "images, which street environment would you prefer to walk through as "
    "a pedestrian?"
)

# Check that recombining the split introduction preserves the baseline text.

# prompt。
_REASSEMBLED = f"{_OPENING_SENTENCE}\n\n{_BODY_PARAGRAPH}"
if _REASSEMBLED != multimodal_intro_default:
    raise ImportError(
        "The general introduction in svi/prompt_spec.py and "
        "multimodal_intro_default in compute_utilities/templates.py no longer match.\n"
        f"  Reassembled text: {_REASSEMBLED!r}\n"
        f"  Baseline text: {multimodal_intro_default!r}\n"
        "Check the baseline wording and synchronize the prompt before collecting data."
    )

# The frozen profile inserts the purpose sentence at the start of paragraph two; placement enters the prompt fingerprint.









PURPOSE_SENTENCE_POSITION_DEFAULT = "second_paragraph_start"
_VALID_POSITIONS = ("second_paragraph_start", "first_paragraph_end")

# Increment the prompt version for intentional wording changes; also verify its hash.
PROMPT_VERSION = "walking-context"


def build_intro(
    walking_context: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> str:
    """Build the introduction for a walking context; general walking uses the baseline text."""
    if walking_context not in WALKING_CONTEXTS:
        raise ValueError(
            f"Unknown walking_context {walking_context!r}, available: {', '.join(WALKING_CONTEXTS)}"
        )
    if purpose_sentence_position not in _VALID_POSITIONS:
        raise ValueError(
            f"Unknown purpose_sentence_position {purpose_sentence_position!r}, "
            f"available: {', '.join(_VALID_POSITIONS)}"
        )

    purpose = PURPOSE_SENTENCES[walking_context]
    if purpose is None:
        return multimodal_intro_default
    if purpose_sentence_position == "second_paragraph_start":
        return f"{_OPENING_SENTENCE}\n\n{purpose} {_BODY_PARAGRAPH}"
    return f"{_OPENING_SENTENCE} {purpose}\n\n{_BODY_PARAGRAPH}"


def build_outro(reasoning_mode: str) -> str:
    """Return the baseline closing instruction for the selected reasoning mode."""
    if reasoning_mode not in REASONING_MODES:
        raise ValueError(
            f"Unknown reasoning_mode {reasoning_mode!r}, available: {', '.join(REASONING_MODES)}"
        )
    if reasoning_mode == "choice_only":
        return multimodal_outro_default
    return multimodal_outro_reasoning_default


def build_prompt_texts(
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> dict:
    """Return the four text components of the comparison prompt."""
    return {
        "intro": build_intro(walking_context, purpose_sentence_position),
        "label_a": multimodal_label_a_default,
        "label_b": multimodal_label_b_default,
        "outro": build_outro(reasoning_mode),
    }


def render_full_user_text(
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> str:
    """Render prompt text with image placeholders for fingerprinting; actual inference uses multimodal content."""
    t = build_prompt_texts(walking_context, reasoning_mode, purpose_sentence_position)
    return (
        f"{t['intro']}\n\n"
        f"{t['label_a']} [Image A]\n"
        f"{t['label_b']} [Image B]\n\n"
        f"{t['outro']}"
    )


def prompt_fingerprint(
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
) -> dict:
    """Hash prompt wording, context, reasoning mode and purpose-sentence position."""
    texts = build_prompt_texts(walking_context, reasoning_mode, purpose_sentence_position)
    payload = "\n---\n".join(
        [
            f"prompt_version={PROMPT_VERSION}",
            f"walking_context={walking_context}",
            f"reasoning_mode={reasoning_mode}",
            f"purpose_sentence_position={purpose_sentence_position}",
            texts["intro"],
            texts["label_a"],
            texts["label_b"],
            texts["outro"],
        ]
    )
    return {
        "prompt_version": PROMPT_VERSION,
        "walking_context": walking_context,
        "reasoning_mode": reasoning_mode,
        "purpose_sentence_position": purpose_sentence_position,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "intro_sha256": hashlib.sha256(texts["intro"].encode("utf-8")).hexdigest(),
        "fingerprint_payload": payload,
        "full_user_text_preview": render_full_user_text(
            walking_context, reasoning_mode, purpose_sentence_position
        ),
    }


# ---------------------------------------------------------------------------
# Assemble multimodal message content.
# ---------------------------------------------------------------------------

def _image_block(path: str) -> dict:
    """Encode an image as an OpenAI-compatible base64 data URI using Pillow for format detection."""
    from base64 import b64encode

    try:
        from PIL import Image as _PILImage

        with _PILImage.open(path) as img:
            fmt = img.format
        image_type = fmt.lower() if fmt else "jpeg"
    except Exception:
        image_type = "jpeg"
    with open(path, "rb") as f:
        data = b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/{image_type};base64,{data}"}}


def build_user_content(
    image_path_a: str,
    image_path_b: str,
    walking_context: str,
    reasoning_mode: str,
    purpose_sentence_position: str = PURPOSE_SENTENCE_POSITION_DEFAULT,
    inline_images: bool = True,
) -> list:
    """Assemble introduction, option labels, inline images and closing instruction in comparison order."""
    t = build_prompt_texts(walking_context, reasoning_mode, purpose_sentence_position)
    if inline_images:
        block_a = _image_block(image_path_a)
        block_b = _image_block(image_path_b)
    else:
        block_a = {"type": "image_ref", "path": str(image_path_a)}
        block_b = {"type": "image_ref", "path": str(image_path_b)}
    return [
        {"type": "text", "text": t["intro"]},
        {"type": "text", "text": t["label_a"]},
        block_a,
        {"type": "text", "text": t["label_b"]},
        block_b,
        {"type": "text", "text": t["outro"]},
    ]
