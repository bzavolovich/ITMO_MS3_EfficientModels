"""Stage 0. Run with `python -m scripts.check_env --target mac|cuda`."""

import argparse
import os
import platform
import subprocess
import tomllib
from pathlib import Path

import torch

from src.models.processor import image_size_limits
from src.profiling.run import Run

ROOT = Path(__file__).resolve().parents[1]


def check_gpu(metrics):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check nvidia-smi and the PyTorch build.")
    # Record board memory separately from what CUDA exposes to this process.
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version,memory.total,memory.free",
         "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).splitlines()
    metrics["driver"] = rows[0].split(",")[0].strip()
    if len(rows) == 1:
        _, board_total, board_free = rows[0].split(",")
        metrics.update(nvidia_smi_total_mib=int(board_total), nvidia_smi_free_mib=int(board_free))
    free, total = torch.cuda.mem_get_info()
    metrics.update(
        gpu=torch.cuda.get_device_name(),
        compute_capability=list(torch.cuda.get_device_capability()),
        free_bytes=free,
        total_bytes=total,
        native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
    )
    if not metrics["native_bf16"]:
        raise RuntimeError("Native CUDA BF16 required for the baseline")
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("Disable TRITON_INTERPRET for the hardware check")
    print(f"{metrics['gpu']}, {free / 2**30:.2f}/{total / 2**30:.2f} GiB free, "
          f"driver {metrics['driver']}, PyTorch CUDA {torch.version.cuda}")


def check_processor(config, offline):
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    model = config["model"]
    options = dict(revision=model["revision"], local_files_only=offline, token=False)
    cfg = AutoConfig.from_pretrained(model["id"], **options)
    if (model["architecture"] not in cfg.architectures
            or Qwen3VLForConditionalGeneration.__name__ != model["architecture"]):
        raise ValueError(f"Unexpected architecture: {cfg.architectures}")
    vision = cfg.vision_config
    processor = AutoProcessor.from_pretrained(model["id"], use_fast=True, **options)
    actual = (type(processor).__name__, type(processor.image_processor).__name__)
    if actual != (model["processor"], model["image_processor"]):
        raise ValueError(f"Unexpected processors: {actual}")

    # Full HD exceeds the initial 1024-token budget before resizing.
    image = Image.new("RGB", (1920, 1080), color="white")
    budget = config["inference"]["max_visual_tokens"]
    limits = image_size_limits(processor.image_processor, budget)
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "Find the button."},
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(
        text=[prompt], images=[image], images_kwargs={"size": limits}, return_tensors="pt"
    )
    visual_tokens = int((inputs.input_ids == cfg.image_token_id).sum())
    expected = int(inputs.image_grid_thw.prod()) // vision.spatial_merge_size**2
    if not 0 < visual_tokens == expected <= budget:
        raise ValueError(f"Unexpected visual token count: {visual_tokens}, grid: {expected}")
    _, height, width = inputs.image_grid_thw[0].tolist()
    return {
        "processor": actual[0],
        "image_processor": actual[1],
        "input_wh": list(image.size),
        "resized_wh": [width * vision.patch_size, height * vision.patch_size],
        "visual_tokens": visual_tokens,
        "text_layers": cfg.text_config.num_hidden_layers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=["mac", "cuda"])
    parser.add_argument("--offline", action="store_true", help="Only use cached HF files")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/raw/environment")
    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    with (ROOT / "configs/gui_owl_2b.toml").open("rb") as file:
        config = tomllib.load(file)
    config.update(target=args.target, offline=args.offline)
    run = Run(args.output_dir, config)
    print("Report:", run.path, flush=True)
    if args.target == "cuda":
        with run.phase("device") as metrics:
            check_gpu(metrics)
        with run.phase("bf16_matmul", cuda=True) as metrics:
            ones = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
            torch.testing.assert_close(ones @ ones, ones * 64, atol=0, rtol=0)
            metrics["size"] = 64
        with run.phase("triton_add", cuda=True) as metrics:
            from scripts.triton_smoke import check

            metrics.update(check())
    else:
        with run.phase("device") as metrics:
            if platform.system() != "Darwin":
                raise RuntimeError("Use --target cuda on the Linux GPU host")
            metrics.update(mps_available=torch.backends.mps.is_available(), cuda_checked=False)
    with run.phase("processor") as metrics:
        metrics.update(check_processor(config, args.offline))
    run.data["status"] = "ok"
    run.save()
    print(f"OK ({args.target}): {metrics['processor']}, {metrics['visual_tokens']} visual tokens")


if __name__ == "__main__":
    main()
