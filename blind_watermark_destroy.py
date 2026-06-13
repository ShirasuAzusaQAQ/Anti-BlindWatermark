from __future__ import annotations

import numpy as np


BLOCK_SHAPE = (4, 4)
D1 = 36.0
D2 = 20.0
_DCT4 = np.array(
    [
        [0.5, 0.5, 0.5, 0.5],
        [0.6532814824381883, 0.2705980500730985, -0.27059805007309845, -0.6532814824381883],
        [0.5, -0.5, -0.5, 0.5],
        [0.2705980500730985, -0.6532814824381883, 0.6532814824381882, -0.2705980500730984],
    ],
    dtype=np.float32,
)


def destroy_blind_watermark(
    image: np.ndarray,
    percent: float,
    seed: int | None = None,
    include_s1: bool = True,
) -> np.ndarray:
    if percent <= 0:
        raise ValueError("扰动百分比必须大于 0")

    ratio = min(percent, 100.0) / 100.0
    alpha = image[:, :, 3].copy() if image.shape[2] == 4 else None
    rgb = image[:, :, :3].astype(np.float32)
    bgr = rgb[:, :, ::-1]
    yuv = _bgr_to_yuv(bgr)

    if yuv.shape[0] % 2 or yuv.shape[1] % 2:
        padded = np.zeros((yuv.shape[0] + yuv.shape[0] % 2, yuv.shape[1] + yuv.shape[1] % 2, 3), dtype=np.float32)
        padded[: yuv.shape[0], : yuv.shape[1]] = yuv
        yuv = padded

    out_channels = []

    for channel_index in range(3):
        ca, details = _haar_dwt2(yuv[:, :, channel_index])
        ca_attacked = _attack_ca(ca, ratio, include_s1)
        out_channels.append(_haar_idwt2(ca_attacked, details))

    attacked_yuv = np.stack(out_channels, axis=2)[: image.shape[0], : image.shape[1]]
    attacked_bgr = _yuv_to_bgr(attacked_yuv)
    attacked_rgb = np.clip(np.rint(attacked_bgr[:, :, ::-1]), 0, 255).astype(np.uint8)

    if alpha is not None:
        return np.dstack([attacked_rgb, alpha])
    return attacked_rgb


def _attack_ca(
    ca: np.ndarray,
    ratio: float,
    include_s1: bool,
) -> np.ndarray:
    ca_out = ca.copy().astype(np.float32)
    block_rows = ca.shape[0] // BLOCK_SHAPE[0]
    block_cols = ca.shape[1] // BLOCK_SHAPE[1]
    block_num = block_rows * block_cols
    shufflers = _random_strategy1(1, block_num, BLOCK_SHAPE[0] * BLOCK_SHAPE[1])

    index = 0
    for row in range(block_rows):
        y = row * BLOCK_SHAPE[0]
        for col in range(block_cols):
            x = col * BLOCK_SHAPE[1]
            block = ca_out[y : y + BLOCK_SHAPE[0], x : x + BLOCK_SHAPE[1]]
            ca_out[y : y + BLOCK_SHAPE[0], x : x + BLOCK_SHAPE[1]] = _attack_block(
                block, shufflers[index], ratio, include_s1
            )
            index += 1

    return ca_out


def _attack_block(
    block: np.ndarray,
    shuffler: np.ndarray,
    ratio: float,
    include_s1: bool,
) -> np.ndarray:
    block_dct = _dct2(block)
    shuffled = block_dct.flatten()[shuffler].reshape(BLOCK_SHAPE)
    u, s, vh = np.linalg.svd(shuffled)

    s[0] = _move_to_opposite_quantile_center(s[0], D1, ratio)
    if include_s1 and s.size > 1:
        s[1] = _move_to_opposite_quantile_center(s[1], D2, ratio)

    rebuilt = (u @ np.diag(s) @ vh).flatten()
    unshuffled = np.empty_like(rebuilt)
    unshuffled[shuffler] = rebuilt
    return _idct2(unshuffled.reshape(BLOCK_SHAPE))


def _move_to_opposite_quantile_center(value: float, step: float, ratio: float) -> float:
    bit = int(value % step > step / 2)
    return _move_to_quantile_center(value, step, 1 - bit, ratio)


def _move_to_quantile_center(value: float, step: float, bit: int, ratio: float) -> float:
    base = np.floor(value / step) * step
    target = base + (0.25 + 0.5 * bit) * step
    return value * (1.0 - ratio) + target * ratio


def _random_strategy1(seed: int, size: int, block_shape: int) -> np.ndarray:
    return np.random.RandomState(seed).random(size=(size, block_shape)).argsort(axis=1)


def _dct2(block: np.ndarray) -> np.ndarray:
    return _DCT4 @ block @ _DCT4.T


def _idct2(block: np.ndarray) -> np.ndarray:
    return _DCT4.T @ block @ _DCT4


def _haar_dwt2(channel: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    even_rows = channel[0::2, :]
    odd_rows = channel[1::2, :]
    low_rows = (even_rows + odd_rows) / np.sqrt(2.0)
    high_rows = (even_rows - odd_rows) / np.sqrt(2.0)

    ca = (low_rows[:, 0::2] + low_rows[:, 1::2]) / np.sqrt(2.0)
    ch = (low_rows[:, 0::2] - low_rows[:, 1::2]) / np.sqrt(2.0)
    cv = (high_rows[:, 0::2] + high_rows[:, 1::2]) / np.sqrt(2.0)
    cd = (high_rows[:, 0::2] - high_rows[:, 1::2]) / np.sqrt(2.0)
    return ca, (ch, cv, cd)


def _haar_idwt2(ca: np.ndarray, details: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    ch, cv, cd = details
    low_even = (ca + ch) / np.sqrt(2.0)
    low_odd = (ca - ch) / np.sqrt(2.0)
    high_even = (cv + cd) / np.sqrt(2.0)
    high_odd = (cv - cd) / np.sqrt(2.0)

    rows = ca.shape[0] * 2
    cols = ca.shape[1] * 2
    channel = np.empty((rows, cols), dtype=np.float32)
    channel[0::2, 0::2] = (low_even + high_even) / np.sqrt(2.0)
    channel[0::2, 1::2] = (low_odd + high_odd) / np.sqrt(2.0)
    channel[1::2, 0::2] = (low_even - high_even) / np.sqrt(2.0)
    channel[1::2, 1::2] = (low_odd - high_odd) / np.sqrt(2.0)
    return channel


def _bgr_to_yuv(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]
    yuv = np.empty_like(bgr, dtype=np.float32)
    yuv[:, :, 0] = 0.114 * b + 0.587 * g + 0.299 * r
    yuv[:, :, 1] = 0.436 * b - 0.28886 * g - 0.14713 * r + 128.0
    yuv[:, :, 2] = -0.10001 * b - 0.51499 * g + 0.615 * r + 128.0
    return yuv


def _yuv_to_bgr(yuv: np.ndarray) -> np.ndarray:
    y = yuv[:, :, 0]
    u = yuv[:, :, 1] - 128.0
    v = yuv[:, :, 2] - 128.0
    bgr = np.empty_like(yuv, dtype=np.float32)
    bgr[:, :, 2] = y + 1.13983 * v
    bgr[:, :, 1] = y - 0.39465 * u - 0.58060 * v
    bgr[:, :, 0] = y + 2.03211 * u
    return bgr
