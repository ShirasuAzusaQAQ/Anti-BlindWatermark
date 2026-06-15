from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from blind_watermark_destroy import destroy_blind_watermark
from image_io import is_color_image, read_image, write_image
from low_contrast_spatial_destroy import destroy_low_contrast_spatial_watermark, percent_to_quant_step
from pixel_destroy import destroy_by_pixel_delta, percent_to_delta
from progress import ProgressBar


def default_image_path() -> Path:
    candidate = Path("参考图.png")
    if candidate.exists():
        return candidate
    images = sorted([*Path(".").glob("*.png"), *Path(".").glob("*.jpg"), *Path(".").glob("*.jpeg")])
    if images:
        return images[0]
    return Path(input("请输入图片路径：").strip()).expanduser()


def ask_mode() -> str:
    print("请选择模式：")
    print("1. 像素扰动")
    print("2. 频域扰乱")
    print("3. 低对比度空间域水印")
    value = input("模式编号或名称 [2]：").strip()
    if value in {"1", "像素扰动", "破坏", "像素近似破坏", "pixel"}:
        return "pixel"
    if value in {"", "2", "频域扰乱", "blind_watermark", "专杀"}:
        return "frequency"
    if value in {"3", "低对比度空间域水印", "低对比度", "空间域水印", "low_contrast", "spatial"}:
        return "low_contrast"
    raise ValueError("暂时只支持模式一：像素扰动，模式二：频域扰乱，模式三：低对比度空间域水印")


def ask_path(prompt: str, default: Path) -> Path:
    value = input(f"{prompt} [{default}]：").strip()
    return Path(value).expanduser() if value else default


def ask_percent(default: float = 100.0) -> float:
    value = input(f"请输入扰动范围百分比，例如 60 或 100 [{default:g}]：").strip()
    if not value:
        return default
    if value.endswith("%"):
        value = value[:-1].strip()
    percent = float(value)
    if percent <= 0:
        raise ValueError("扰动百分比必须大于 0")
    return percent


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    value = input(f"{prompt} [{suffix}]：").strip().lower()
    if not value:
        return default
    return value in {"y", "yes", "1", "true", "是"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="盲水印破坏工具")
    parser.add_argument("-i", "--input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "-m",
        "--mode",
        choices=[
            "pixel",
            "像素扰动",
            "destroy",
            "破坏",
            "blind_watermark",
            "frequency",
            "频域扰乱",
            "targeted",
            "专杀",
            "low_contrast",
            "spatial",
            "低对比度",
            "空间域水印",
            "低对比度空间域水印",
        ],
    )
    parser.add_argument("-p", "--percent", type=float, help="扰动范围百分比，例如 60 表示 60%%")
    parser.add_argument("-s", "--strength", type=int, help="像素模式下的单通道最大色阶变化")
    parser.add_argument("--seed", type=int, default=None, help="随机种子；频域扰乱模式下作为 password_img 候选值")
    parser.add_argument("--no-s1", action="store_true", help="频域扰乱模式下不处理第二奇异值")
    return parser.parse_args()


def normalize_mode(mode: str) -> str:
    if mode in {"destroy", "破坏", "pixel", "像素扰动"}:
        return "pixel"
    if mode in {"blind_watermark", "targeted", "专杀", "frequency", "频域扰乱"}:
        return "frequency"
    if mode in {"low_contrast", "spatial", "低对比度", "空间域水印", "低对比度空间域水印"}:
        return "low_contrast"
    return mode


def main() -> None:
    args = parse_args()
    mode = normalize_mode(args.mode or ask_mode())

    input_path = args.input or ask_path("请输入图片路径", default_image_path())
    output_path = args.output or ask_path(
        "请输入输出路径",
        input_path.with_name(f"{input_path.stem}_destroyed.png"),
    )

    if not input_path.exists():
        raise FileNotFoundError(f"找不到图片：{input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("输出路径不能覆盖原图")

    image = read_image(input_path)
    progress_bar = ProgressBar(1, "准备处理")

    def update_progress(current: int, total: int, label: str | None = None) -> None:
        progress_bar.total = max(1, int(total))
        progress_bar.update(current, label)

    percent = args.percent
    if mode == "pixel":
        if percent is None and args.strength is None:
            percent = ask_percent(default=1.0)
        max_delta = args.strength if args.strength is not None else percent_to_delta(percent)
        result = destroy_by_pixel_delta(image, max_delta, args.seed, progress=update_progress)
        detail = f"最大单通道扰动：{max_delta}/255"
    elif mode == "frequency":
        if not is_color_image(image):
            raise ValueError("频域扰乱模式需要 RGB 或 RGBA 图片")
        if percent is None:
            percent = ask_percent(default=100.0)
        include_s1 = False if args.no_s1 else ask_yes_no("是否同时处理 s[1]", False)
        result = destroy_blind_watermark(
            image=image,
            percent=percent,
            seed=args.seed,
            include_s1=include_s1,
            progress=update_progress,
        )
        detail = f"频域扰乱：{percent:g}%，处理 s[1]={include_s1}，password_img候选={args.seed if args.seed is not None else 1}"
    elif mode == "low_contrast":
        if percent is None:
            percent = ask_percent(default=60.0)
        result = destroy_low_contrast_spatial_watermark(
            image=image,
            percent=percent,
            seed=args.seed,
            progress=update_progress,
        )
        detail = f"低对比度空间域水印：{percent:g}%，色阶归并步长：{percent_to_quant_step(percent)}/255"
    else:
        raise ValueError("未知模式")

    progress_bar.finish("处理完成")
    write_bar = ProgressBar(2, "写出图片")
    write_bar.update(1, "写出图片")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_image(output_path, result)
    write_bar.finish("写出完成")
    changed_pixels = int(np.count_nonzero(np.any(result != image, axis=2)))
    total_pixels = image.shape[0] * image.shape[1]

    print(f"处理完成：{output_path}")
    print(f"图片尺寸：{image.shape[1]}x{image.shape[0]}")
    print(detail)
    print(f"已改变像素：{changed_pixels}/{total_pixels}")


if __name__ == "__main__":
    main()
