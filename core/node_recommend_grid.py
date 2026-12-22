from __future__ import annotations

import logging
import math

LOGGER = logging.getLogger(__name__)


def _best_count(side: int, resolution: int, view_factor: float) -> int:
    """求正整数 n >= 1，使 (side / n) * view_factor 最接近 resolution。"""
    ideal = side * view_factor / resolution
    low = max(1, math.floor(ideal))
    high = max(1, math.ceil(ideal))
    if low == high:
        return low
    low_err = abs((side / low) * view_factor - resolution)
    high_err = abs((side / high) * view_factor - resolution)
    return low if low_err <= high_err else high


class CausalTileRecommendGrid:
    """按目标采样视野边长估算推荐的网格行列数（rows, columns）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "resolution": ("INT", {"default": 1024, "min": 1, "max": 16384, "step": 8}),
                "view_factor": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("rows", "columns")
    FUNCTION = "recommend"
    CATEGORY = "CausalTile"

    def recommend(self, image, resolution: int, view_factor: float):
        height, width = int(image.shape[1]), int(image.shape[2])
        res = max(1, int(resolution))
        vf = float(view_factor)

        rows = _best_count(height, res, vf)
        columns = _best_count(width, res, vf)

        est_h = (height / rows) * vf
        est_w = (width / columns) * vf
        LOGGER.info(
            "CausalTileRecommendGrid: %dx%d, resolution=%d, view_factor=%.2f -> %d 行 x %d 列 (估算 view=%.0fx%.0f)",
            width, height, res, vf, rows, columns, est_w, est_h,
        )
        return (rows, columns)
