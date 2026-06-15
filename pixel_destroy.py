from __future__ import annotations

import math

import numpy as np


def destroy_by_pixel_delta(image: np.ndarray, max_delta: int, seed: int | None, progress=None) -> np.ndarray:
    output = image.copy()
    channels = output.shape[2]
    target_channels = 1 if channels == 1 else min(3, channels)
    rng = np.random.default_rng(seed)
    max_delta = max(1, int(max_delta))
    height, width = output.shape[:2]
    if progress:
        progress(0, target_channels + 1, "生成像素扰动")
    channel_map = rng.integers(0, target_channels, size=(height, width))
    delta_map = rng.integers(1, max_delta + 1, size=(height, width), dtype=np.int16)
    sign_map = rng.choice(np.array([-1, 1], dtype=np.int16), size=(height, width))
    if progress:
        progress(1, target_channels + 1, "应用像素扰动")

    for channel_index in range(target_channels):
        mask = channel_map == channel_index
        channel = output[:, :, channel_index].astype(np.int16)
        delta = delta_map * sign_map
        delta = np.where(channel <= 0, np.abs(delta), delta)
        delta = np.where(channel >= 255, -np.abs(delta), delta)
        channel[mask] = np.clip(channel[mask] + delta[mask], 0, 255)
        output[:, :, channel_index] = channel.astype(np.uint8)
        if progress:
            progress(channel_index + 2, target_channels + 1, "应用像素扰动")

    return output


def percent_to_delta(percent: float) -> int:
    if percent <= 0:
        raise ValueError("扰动百分比必须大于 0")
    return min(255, max(1, math.ceil(255 * percent / 100)))
