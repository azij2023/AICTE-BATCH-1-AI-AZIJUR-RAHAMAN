"""Prompt engineering helpers for the text-to-image stage."""

STYLE_SUFFIX = (
    "studio photo, plain white background, full garment visible, "
    "fashion catalog style, high detail, soft lighting"
)

NEGATIVE_PROMPT = (
    "blurry, deformed, extra limbs, distorted, low quality, "
    "watermark, text, logo, cropped, ugly, bad anatomy"
)


def build_prompt(user_prompt: str):
    """Return (full_prompt, negative_prompt) for the diffusion model."""
    user_prompt = (user_prompt or "").strip()
    full = f"{user_prompt}, {STYLE_SUFFIX}" if user_prompt else STYLE_SUFFIX
    return full, NEGATIVE_PROMPT
