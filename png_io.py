from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
COLOR_CHANNELS = {
    0: 1,
    2: 3,
    6: 4,
}


def read_png(path: Path) -> tuple[np.ndarray, int]:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("输入文件不是 PNG 图片")

    offset = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = None
    compressed = bytearray()

    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        offset += 12 + length

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if bit_depth != 8:
                raise ValueError("暂时仅支持 8-bit PNG 图片")
            if color_type not in COLOR_CHANNELS:
                raise ValueError("暂时仅支持灰度、RGB、RGBA PNG 图片")
            if compression != 0 or filter_method != 0 or interlace != 0:
                raise ValueError("暂时不支持交错 PNG 图片")
        elif chunk_type == b"IDAT":
            compressed.extend(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width is None or height is None or bit_depth is None or color_type is None:
        raise ValueError("PNG 头信息不完整")

    channels = COLOR_CHANNELS[color_type]
    row_size = width * channels
    raw = zlib.decompress(bytes(compressed))
    expected = height * (row_size + 1)
    if len(raw) != expected:
        raise ValueError("PNG 数据大小与图片尺寸不匹配")

    rows = np.empty((height, row_size), dtype=np.uint8)
    pos = 0
    prev = np.zeros(row_size, dtype=np.uint8)

    for y in range(height):
        filter_type = raw[pos]
        pos += 1
        scanline = np.frombuffer(raw[pos : pos + row_size], dtype=np.uint8).astype(np.int32)
        pos += row_size
        recon = np.empty(row_size, dtype=np.uint8)

        if filter_type == 0:
            recon = scanline.astype(np.uint8)
        elif filter_type == 1:
            for i in range(row_size):
                left = int(recon[i - channels]) if i >= channels else 0
                recon[i] = (int(scanline[i]) + left) % 256
        elif filter_type == 2:
            recon = np.mod(scanline + prev.astype(np.int32), 256).astype(np.uint8)
        elif filter_type == 3:
            for i in range(row_size):
                left = int(recon[i - channels]) if i >= channels else 0
                up = int(prev[i])
                recon[i] = (int(scanline[i]) + ((left + up) // 2)) % 256
        elif filter_type == 4:
            for i in range(row_size):
                left = int(recon[i - channels]) if i >= channels else 0
                up = int(prev[i])
                up_left = int(prev[i - channels]) if i >= channels else 0
                recon[i] = (int(scanline[i]) + _paeth(left, up, up_left)) % 256
        else:
            raise ValueError(f"不支持的 PNG 滤波类型：{filter_type}")

        rows[y] = recon
        prev = rows[y]

    return rows.reshape((height, width, channels)), color_type


def write_png(path: Path, image: np.ndarray, color_type: int) -> None:
    height, width, channels = image.shape
    rows = bytearray()
    flat_rows = image.reshape(height, width * channels)

    for row in flat_rows:
        rows.append(0)
        rows.extend(row.tobytes())

    chunks = [
        _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)),
        _chunk(b"IDAT", zlib.compress(bytes(rows), level=9)),
        _chunk(b"IEND", b""),
    ]
    path.write_bytes(PNG_SIGNATURE + b"".join(chunks))


def _paeth(left: int, up: int, up_left: int) -> int:
    p = left + up - up_left
    pa = abs(p - left)
    pb = abs(p - up)
    pc = abs(p - up_left)
    if pa <= pb and pa <= pc:
        return left
    if pb <= pc:
        return up
    return up_left


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)
