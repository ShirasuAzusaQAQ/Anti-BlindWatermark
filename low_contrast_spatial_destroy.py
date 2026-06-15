from __future__ import annotations

import math

import numpy as np


def destroy_low_contrast_spatial_watermark(
    image: np.ndarray,
    percent: float,
    seed: int | None = None,
    progress=None,
) -> np.ndarray:
    if percent <= 0:
        raise ValueError("扰动百分比必须大于 0")
    if image.ndim != 3 or image.shape[2] not in {1, 3, 4}:
        raise ValueError("低对比度空间域水印模式需要灰度、RGB 或 RGBA 图片")

    cv2 = _load_cv2()
    ratio = min(percent, 100.0) / 100.0
    step = percent_to_quant_step(percent)
    output = image.copy()
    target_channels = 1 if image.shape[2] == 1 else 3
    target = output[:, :, :target_channels]

    if progress:
        progress(0, 3, "色阶归并")
    quantized = _quantize_channels(target, step, seed)
    if progress:
        progress(1, 3, "平坦区域检测")
    repaired = _repair_flat_regions(target, quantized, step, ratio, cv2)
    if progress:
        progress(2, 3, "写入处理结果")
    output[:, :, :target_channels] = repaired
    if progress:
        progress(3, 3, "低对比度空间域水印")
    return output


def percent_to_quant_step(percent: float) -> int:
    if percent <= 0:
        raise ValueError("扰动百分比必须大于 0")
    return max(2, min(32, math.ceil(2 + 30 * min(percent, 100.0) / 100.0)))


def _quantize_channels(image: np.ndarray, step: int, seed: int | None) -> np.ndarray:
    values = image.astype(np.int16)
    jitter = max(0, step // 4)
    if jitter:
        rng = np.random.default_rng(seed)
        values = values + rng.integers(-jitter, jitter + 1, size=values.shape, dtype=np.int16)
    values = np.clip(values, 0, 255)
    quantized = ((values + step // 2) // step) * step
    return np.clip(quantized, 0, 255).astype(np.uint8)


def _repair_flat_regions(
    original: np.ndarray,
    quantized: np.ndarray,
    step: int,
    ratio: float,
    cv2,
) -> np.ndarray:
    kernel_size = 3 if ratio < 0.75 else 5
    median = cv2.medianBlur(quantized, kernel_size)
    gray = _to_gray(original)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    local_max = cv2.dilate(gray, kernel)
    local_min = cv2.erode(gray, kernel)
    flat_mask = (local_max.astype(np.int16) - local_min.astype(np.int16)) <= max(4, step * 2)

    if quantized.shape[2] == 1:
        return np.where(flat_mask[:, :, None], median[:, :, None] if median.ndim == 2 else median, quantized)
    return np.where(flat_mask[:, :, None], median, quantized)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.shape[2] == 1:
        return image[:, :, 0]
    rgb = image[:, :, :3].astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def _load_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("低对比度空间域水印模式需要安装 opencv-python") from exc
    return cv2
