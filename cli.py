# -*- coding: utf-8 -*-
"""命令行入口：生成沉金分层预览、丝印层和蒙版。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from PIL import Image

from core import process


OUTPUT_NAMES = ("composite.png", "lineart_binarized.png", "gold_mask.png")


def _path_key(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="沉金分层工具")
    parser.add_argument("--src", required=True, help="输入图片路径（支持中文）")
    parser.add_argument(
        "--mode",
        choices=("all", "bright"),
        default="all",
        help="沉金识别模式",
    )
    parser.add_argument("--no-aa", action="store_true", help="不吸纳抗锯齿边缘像素")
    parser.add_argument("--threshold", type=int, default=140, help="线稿二值化阈值（默认 140）")
    args = parser.parse_args(argv)

    src_path = Path(args.src).expanduser().resolve()
    output_paths = tuple(src_path.parent / name for name in OUTPUT_NAMES)
    if any(_path_key(src_path) == _path_key(path) for path in output_paths):
        parser.error("输入路径与输出文件重名，拒绝覆盖输入文件")

    composite, lineart_rgb, gold_mask, report = process(
        src_path,
        threshold=args.threshold,
        mode=args.mode,
        no_aa=args.no_aa,
    )
    print(report)

    for path, image in zip(output_paths, (composite, lineart_rgb, gold_mask)):
        Image.fromarray(image).save(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
