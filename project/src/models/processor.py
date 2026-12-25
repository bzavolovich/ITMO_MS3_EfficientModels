"""Image area limits for the pinned GUI-Owl processor."""


def image_size_limits(image_processor, max_visual_tokens: int) -> dict[str, int]:
    # Qwen2VLImageProcessorFast uses the two size fields as pixel areas.
    # Passing max_pixels alone leaves the checkpoint's default size in effect.
    pixels_per_token = (image_processor.patch_size * image_processor.merge_size) ** 2
    max_pixels = max_visual_tokens * pixels_per_token
    min_pixels = image_processor.size["shortest_edge"]
    if max_pixels < min_pixels:
        raise ValueError(f"Token budget below the processor minimum of {min_pixels} pixels")
    return {"shortest_edge": min_pixels, "longest_edge": max_pixels}
