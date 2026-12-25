"""GUI-Owl 1.5 ScreenSpot-v2 messages. See configs/gui_owl_grounding.LICENSE."""

from pathlib import Path

from src.models.processor import image_size_limits

SYSTEM_PROMPT = (Path(__file__).resolve().parents[2] / "configs/gui_owl_grounding.txt").read_text()


def grounding_messages(instruction: str) -> list[dict]:
    """Pass the original screenshot separately to the processor."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": instruction},
        ]},
    ]


def grounding_inputs(processor, image, instruction: str, max_visual_tokens: int):
    """Prepare a batch of one from the original image, without access to annotations."""
    prompt = processor.apply_chat_template(
        grounding_messages(instruction), tokenize=False, add_generation_prompt=True
    )
    limits = image_size_limits(processor.image_processor, max_visual_tokens)
    return processor(
        text=[prompt], images=[image.convert("RGB")], images_kwargs={"size": limits},
        return_tensors="pt",
    )
