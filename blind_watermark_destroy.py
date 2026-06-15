from __future__ import annotations

import numpy as np


BLOCK_SHAPE = (4, 4)
D1 = 36.0
D2 = 20.0
DEFAULT_PASSWORD_IMG = 1


def destroy_blind_watermark(
    image: np.ndarray,
    percent: float,
    seed: int | None = None,
    include_s1: bool = True,
    progress=None,
) -> np.ndarray:
    if percent <= 0:
        raise ValueError("扰动百分比必须大于 0")
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("频域扰乱模式需要 RGB 或 RGBA 图片")

    cv2, pywt = _load_exact_dependencies()
    ratio = min(percent, 100.0) / 100.0
    alpha = image[:, :, 3].copy() if image.shape[2] == 4 else None

    bgr = image[:, :, :3].astype(np.float32)[:, :, ::-1]
    img_shape = bgr.shape[:2]
    yuv = cv2.copyMakeBorder(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV),
        0,
        bgr.shape[0] % 2,
        0,
        bgr.shape[1] % 2,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    password_candidates = _password_candidates(seed)
    out_channels = []
    ca_shape = [(i + 1) // 2 for i in img_shape]
    block_rows = ca_shape[0] // BLOCK_SHAPE[0]
    block_cols = ca_shape[1] // BLOCK_SHAPE[1]
    total_blocks = max(1, block_rows * block_cols * 3)
    processed_blocks = 0
    if progress:
        progress(0, total_blocks, "频域扰乱准备")

    for channel in range(3):
        ca, details = pywt.dwt2(yuv[:, :, channel], "haar")
        ca_attacked = _attack_ca(
            ca=ca,
            ratio=ratio,
            include_s1=include_s1,
            password_candidates=password_candidates,
            cv2=cv2,
            progress=progress,
            progress_offset=processed_blocks,
            progress_total=total_blocks,
            progress_label=f"频域扰乱 channel {channel + 1}/3",
        )
        processed_blocks += block_rows * block_cols
        out_channels.append(pywt.idwt2((ca_attacked, details), "haar"))

    attacked_yuv = np.stack(out_channels, axis=2)[: img_shape[0], : img_shape[1]]
    attacked_bgr = cv2.cvtColor(attacked_yuv, cv2.COLOR_YUV2BGR)
    attacked_rgb = np.clip(attacked_bgr[:, :, ::-1], 0, 255).astype(np.uint8)
    attacked_rgb = _break_block_alignment(attacked_rgb, ratio, cv2)

    if alpha is not None:
        alpha = _break_block_alignment(alpha[:, :, None], ratio, cv2)[:, :, 0]
        return np.dstack([attacked_rgb, alpha])
    return attacked_rgb


def _attack_ca(
    ca: np.ndarray,
    ratio: float,
    include_s1: bool,
    password_candidates: tuple[int, ...],
    cv2,
    progress=None,
    progress_offset: int = 0,
    progress_total: int = 1,
    progress_label: str | None = None,
) -> np.ndarray:
    ca_out = ca.copy().astype(np.float32)
    block_rows = ca.shape[0] // BLOCK_SHAPE[0]
    block_cols = ca.shape[1] // BLOCK_SHAPE[1]
    block_num = block_rows * block_cols
    shufflers_by_password = [
        _random_strategy1(password, block_num, BLOCK_SHAPE[0] * BLOCK_SHAPE[1])
        for password in password_candidates
    ]
    identity = np.arange(BLOCK_SHAPE[0] * BLOCK_SHAPE[1])

    index = 0
    for row in range(block_rows):
        y = row * BLOCK_SHAPE[0]
        for col in range(block_cols):
            x = col * BLOCK_SHAPE[1]
            block = ca_out[y : y + BLOCK_SHAPE[0], x : x + BLOCK_SHAPE[1]]
            attacked = block
            for shufflers in shufflers_by_password:
                attacked = _attack_block(attacked, shufflers[index], ratio, include_s1, cv2)
            attacked = _attack_block(attacked, identity, ratio * 0.5, False, cv2)
            ca_out[y : y + BLOCK_SHAPE[0], x : x + BLOCK_SHAPE[1]] = attacked
            index += 1
            if progress and (index % 256 == 0 or index == block_num):
                progress(progress_offset + index, progress_total, progress_label)

    return ca_out


def _attack_block(
    block: np.ndarray,
    shuffler: np.ndarray,
    ratio: float,
    include_s1: bool,
    cv2,
) -> np.ndarray:
    block_dct = cv2.dct(block.astype(np.float32))
    shuffled = block_dct.flatten()[shuffler].reshape(BLOCK_SHAPE)
    u, s, vh = np.linalg.svd(shuffled)

    s[0] = _move_to_opposite_quantile_center(s[0], D1, ratio)
    if include_s1 and s.size > 1:
        s[1] = _move_to_opposite_quantile_center(s[1], D2, ratio)

    rebuilt = (u @ np.diag(s) @ vh).flatten()
    unshuffled = np.empty_like(rebuilt)
    unshuffled[shuffler] = rebuilt
    return cv2.idct(unshuffled.reshape(BLOCK_SHAPE).astype(np.float32))


def _move_to_opposite_quantile_center(value: float, step: float, ratio: float) -> float:
    bit = int(value % step > step / 2)
    return _move_to_quantile_center(value, step, 1 - bit, ratio)


def _move_to_quantile_center(value: float, step: float, bit: int, ratio: float) -> float:
    base = np.floor(value / step) * step
    target = base + (0.25 + 0.5 * bit) * step
    return value * (1.0 - ratio) + target * ratio


def _password_candidates(seed: int | None) -> tuple[int, ...]:
    if seed is not None:
        return (int(seed),)
    return (DEFAULT_PASSWORD_IMG,)


def _random_strategy1(seed: int, size: int, block_shape: int) -> np.ndarray:
    return np.random.RandomState(seed).random(size=(size, block_shape)).argsort(axis=1)


def _load_exact_dependencies():
    try:
        import cv2
        import pywt
    except ImportError as exc:
        raise RuntimeError("频域扰乱需要安装 opencv-python 和 PyWavelets") from exc
    return cv2, pywt


def _break_block_alignment(image: np.ndarray, ratio: float, cv2) -> np.ndarray:
    shift = max(1, min(4, int(np.ceil(ratio * 3))))
    height, width = image.shape[:2]
    matrix = np.float32([[1, 0, shift], [0, 1, shift]])
    warped = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    if image.ndim == 3 and warped.ndim == 2:
        return warped[:, :, None]
    return warped
