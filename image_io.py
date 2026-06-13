from __future__ import annotations

from pathlib import Path

import numpy as np

from png_io import read_png, write_png


def read_image(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".png":
        image, _ = read_png(path)
        return image
    if suffix in {".jpg", ".jpeg"}:
        return _read_jpeg(path)
    raise ValueError("暂时仅支持 .png、.jpg、.jpeg 图片")


def write_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower()
    if suffix == ".png":
        write_png(path, image, _png_color_type(image))
        return
    if suffix in {".jpg", ".jpeg"}:
        _write_jpeg(path, image)
        return
    raise ValueError("输出路径暂时仅支持 .png、.jpg、.jpeg")


def is_color_image(image: np.ndarray) -> bool:
    return image.ndim == 3 and image.shape[2] >= 3


def _read_jpeg(path: Path) -> np.ndarray:
    cv2 = _cv2()
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    if image.ndim == 2:
        return image[:, :, None]
    if image.shape[2] == 3:
        return image[:, :, ::-1]
    if image.shape[2] == 4:
        return image[:, :, [2, 1, 0, 3]]
    raise ValueError("不支持的 JPEG 通道格式")


def _write_jpeg(path: Path, image: np.ndarray) -> None:
    cv2 = _cv2()
    if image.ndim != 3 or image.shape[2] not in {1, 3, 4}:
        raise ValueError("不支持的图片通道格式")
    if image.shape[2] == 1:
        output = image[:, :, 0]
    elif image.shape[2] == 3:
        output = image[:, :, ::-1]
    else:
        output = image[:, :, [2, 1, 0]]
    ok = cv2.imwrite(str(path), output, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f"无法写入图片：{path}")


def _png_color_type(image: np.ndarray) -> int:
    if image.ndim != 3:
        raise ValueError("不支持的图片通道格式")
    if image.shape[2] == 1:
        return 0
    if image.shape[2] == 3:
        return 2
    if image.shape[2] == 4:
        return 6
    raise ValueError("不支持的 PNG 通道格式")


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("读取或写入 JPEG 需要安装 opencv-python") from exc
    return cv2
