"""Offline search space and per-shape W4A16 decode settings."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class GemvConfig:
    BN: int = 1
    BK: int = 1024
    num_warps: int = 4
    num_stages: int = 2

    def __post_init__(self):
        if (any(type(v) is not int for v in vars(self).values())
                or self.BN not in (1, 2, 4, 8) or self.BK not in (128, 256, 512, 1024, 2048)
                or self.num_warps not in (1, 2, 4, 8) or self.num_stages not in (1, 2, 3, 4)
                or self.BN * self.BK > self.num_warps * 1024):
            raise ValueError("Invalid GEMV tile or launch parameters")


def candidates():
    # Keep 4–16 packed bytes per thread, with one or several warps per row.
    return [
        GemvConfig(bn, bk, warps, stages)
        for bn in (1, 2, 4, 8) for bk in (256, 512, 1024, 2048)
        for warps in (1, 2, 4, 8) if 256 * warps <= bn * bk <= 1024 * warps
        for stages in (1, 3)
    ]


def load_tiles(path: Path, group_size: int):
    """Never fill missing tuning results with the standalone kernel defaults."""
    table = json.loads(path.read_text()).get(str(group_size))
    keys = {f.name for f in fields(GemvConfig)}
    if not isinstance(table, dict) or not table or any(
        not isinstance(tile, dict) or tile.keys() != keys for tile in table.values()
    ):
        raise ValueError(f"Missing or incomplete GEMV settings for G={group_size}")
    return {shape: GemvConfig(**tile) for shape, tile in table.items()}
