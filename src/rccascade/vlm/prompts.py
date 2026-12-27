"""Prompt construction. Three views are compared in the RQ3 ablation:

    crop             close-up only, class question
    crop_scene       close-up + full frame with the box outlined
    crop_scene_def   as crop_scene, plus a one-line class definition (default)
"""
from __future__ import annotations

VIEWS = ("crop", "crop_scene", "crop_scene_def")


def uses_scene(view: str) -> bool:
    return view in ("crop_scene", "crop_scene_def")


def build_text(view: str, class_prompt: dict, camera: str) -> str:
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view}; choose from {VIEWS}")
    lines = [f"You are checking an automatic alert from a {camera} camera.",
             "Image 1 is a close-up of the flagged region."]
    if uses_scene(view):
        lines.append("Image 2 is the full camera frame; the flagged region is outlined in red.")
    if view == "crop_scene_def":
        lines.append(f"Definition: {class_prompt['definition']}")
    lines.append(f"Question: {class_prompt['question']}")
    lines.append("Answer with Yes or No only.")
    return "\n".join(lines)


def build_messages(text: str, image_urls: list[str]) -> list[dict]:
    """OpenAI-style chat messages accepted by vLLM's LLM.chat."""
    content = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls]
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]
