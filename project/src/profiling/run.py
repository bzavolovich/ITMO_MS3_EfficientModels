"""A JSON record for one process, with independent peak counters per CUDA phase."""

import json
import platform
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import torch


def environment():
    packages = {}
    for name in (
        "torch", "torchvision", "triton", "nvidia-cuda-runtime-cu12",
        "transformers", "Pillow", "tokenizers",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": packages,
        "torch_cuda": torch.version.cuda,
    }


class Run:
    def __init__(self, directory: Path, config: dict):
        now = datetime.now(UTC)
        self.path = directory / f"{now:%Y%m%dT%H%M%S%fZ}.json"
        self.data = {
            "started_utc": now.isoformat(),
            "config": config,
            "environment": environment(),
            "phases": [],
            "status": "running",
        }

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.path)

    @contextmanager
    def phase(self, name: str, *, cuda=False):
        """Use for non-overlapping phases such as load, quantize and inference."""
        result = {"name": name, "metrics": {}}
        self.data["phases"].append(result)
        started = perf_counter()
        tracking = False
        try:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                result["initial_allocated_bytes"] = torch.cuda.memory_allocated()
                tracking = True
            started = perf_counter()
            yield result["metrics"]
            if cuda:
                torch.cuda.synchronize()
            result["status"] = "ok"
        except Exception as exc:
            status = "oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error"
            result.update(status=status, error=f"{type(exc).__name__}: {exc}")
            self.data.update(status=status, failed_phase=name)
            raise
        finally:
            result["elapsed_s"] = perf_counter() - started
            if tracking:
                result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            self.save()
