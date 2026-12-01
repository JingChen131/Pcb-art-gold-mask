# -*- coding: utf-8 -*-
"""沉金分层的图像处理核心。"""
from __future__ import annotations

import os
from os import PathLike

import cv2
import numpy as np
from PIL import Image


GOLD = (255, 215, 0)
THRESHOLD = 140


def components(
    mask: np.ndarray,
    rgb_img: np.ndarray,
    hsv_img: np.ndarray,
    min_area: int = 4,
):
    """返回 (面积, bbox, 中心, 均RGB, 均HSV) 列表，按面积降序。"""
    n, lab, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < min_area:
            continue
        m = lab == k
        out.append((
            int(area),
            (int(x), int(y), int(w), int(h)),
            (round(float(cents[k][0]), 1), round(float(cents[k][1]), 1)),
            tuple(np.round(rgb_img[m].mean(axis=0)).astype(int)),
            tuple(np.round(hsv_img[m].mean(axis=0)).astype(int)),
        ))
    out.sort(reverse=True)
    return out


def describe(
    image: np.ndarray,
    label: str,
    gold: np.ndarray,
    report_lines: list[str],
    filename: str,
    mode: str,
):
    """把内存中的输出图像统计信息追加到报告，并返回尺寸、黄色数和颜色集。"""
    if image.ndim == 2:
        a = np.repeat(image[:, :, None], 3, axis=2)
    else:
        a = image

    size = (int(a.shape[1]), int(a.shape[0]))
    yellow = int(((a[:, :, 0] == 255) & (a[:, :, 1] == 215) & (a[:, :, 2] == 0)).sum())
    white = int(((a[:, :, 0] == 255) & (a[:, :, 1] == 255) & (a[:, :, 2] == 255)).sum())
    region = a[gold]
    region_yellow = int(((region[:, 0] == 255) & (region[:, 1] == 215) & (region[:, 2] == 0)).sum())
    region_white = int(((region[:, 0] == 255) & (region[:, 1] == 255) & (region[:, 2] == 255)).sum())
    uniq = np.unique(a.reshape(-1, 3), axis=0)
    report_lines.append(f"  {label:<26} 文件={filename}  尺寸={size}  模式={mode}")
    report_lines.append(
        f"  {'':<26} 识别到的黄色像素数={int(gold.sum())}  "
        f"该区域在本图中: 纯黄={region_yellow} 纯白={region_white}"
    )
    report_lines.append(
        f"  {'':<26} 全图纯黄像素={yellow}  全图纯白像素={white}  唯一颜色数={len(uniq)}"
    )
    return size, yellow, uniq


def process(
    src: str | PathLike[str],
    threshold: int = 140,
    mode: str = "all",
    no_aa: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """处理输入图片并返回 (composite, lineart, gold_mask, report)。"""
    if mode not in ("all", "bright"):
        raise ValueError("mode 必须是 'all' 或 'bright'")

    src_path = os.path.abspath(os.fspath(src))
    with Image.open(src_path) as src_image:
        src_size = src_image.size
        src_mode = src_image.mode
        rgb_pil = src_image.convert("RGB")
        RGB_IMG = np.asarray(rgb_pil).copy()
        gray = np.asarray(rgb_pil.convert("L"))
    HSV_IMG = cv2.cvtColor(RGB_IMG, cv2.COLOR_RGB2HSV)

    R, G, B = [RGB_IMG[:, :, i].astype(np.int16) for i in range(3)]
    H, S, V = [HSV_IMG[:, :, i].astype(np.int16) for i in range(3)]

    mask_rgb = (R > 180) & (G > 140) & (B < 110)
    mask_hsv = (H >= 15) & (H <= 40) & (S > 120) & (V > 150)
    core = (mask_rgb | mask_hsv) if mode == "all" else mask_rgb

    report_lines: list[str] = []
    report_lines.append("=" * 78)
    report_lines.append(f"输入: {src_path}")
    report_lines.append(
        f"原图尺寸={src_size} 模式={src_mode}  "
        f"唯一颜色数={len(np.unique(RGB_IMG.reshape(-1, 3), axis=0))}"
    )
    report_lines.append(
        f"阈值判定: mode={mode}  RGB命中={int(mask_rgb.sum())}  "
        f"HSV命中={int(mask_hsv.sum())}  核心黄色像素={int(core.sum())}"
    )
    report_lines.append(
        f"线稿二值化(阈值{threshold}): 灰度<{threshold} 像素={int((gray < threshold).sum())}  "
        f"灰度>={threshold} 像素={int((gray >= threshold).sum())}"
    )
    report_lines.append("=" * 78)

    # ---- 疑似误选检测：偏暗/偏棕、不像明显黄色的命中区域 ----
    suspicious = core & ((V < 200) | (H < 22) | (G < 160))
    sus = components(suspicious, RGB_IMG, HSV_IMG, min_area=4)
    report_lines.append(
        f"\n[疑似非沉金区域] 颜色偏暗/偏橙棕、被阈值命中的连通块共 {len(sus)} 个："
    )
    if sus:
        report_lines.append("   序号  面积   bbox(x,y,w,h)          中心(x,y)       均RGB          均HSV(H,S,V)")
        for i, (area, bbox, cen, mrgb, mhsv) in enumerate(sus[:40], 1):
            report_lines.append(
                f"   {i:>3}  {area:>5}  {str(bbox):<22} {str(cen):<16} {str(mrgb):<15} {mhsv}"
            )
        if len(sus) > 40:
            report_lines.append(f"   ... 其余 {len(sus) - 40} 个小块略")
    else:
        report_lines.append("   无（无需确认阈值）")
    report_lines.append(f"   疑似像素合计={int(suspicious.sum())}")

    # ---- 黄色块边缘的浅黄抗锯齿像素：紧邻核心 1px 且明显偏暖、灰度 >= 140 ----
    if not no_aa:
        near = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8), 1).astype(bool) & ~core
        aa = near & (R > 200) & (G > 165) & (B < 190) & ((R - B) > 45) & (gray >= 140)
        report_lines.append(
            f"\n[抗锯齿边缘] 紧邻黄色核心的浅黄像素纳入 {int(aa.sum())} 个"
            "（不吞并灰度<140 的黑色线条）"
        )
        gold = core | aa
    else:
        gold = core

    report_lines.append(f"[最终沉金掩码] 黄色像素数 = {int(gold.sum())}")

    # ---- 逐像素生成三张图，三张图共用同一掩码 ----
    binary = np.where(gray < threshold, 0, 255).astype(np.uint8)

    composite = np.repeat(binary[:, :, None], 3, axis=2)
    composite[gold] = GOLD

    lineart = binary.copy()
    lineart[gold] = 255
    lineart_rgb = np.repeat(lineart[:, :, None], 3, axis=2)

    gold_mask = np.where(gold, 255, 0).astype(np.uint8)

    sizes = []
    report_lines.append("\n" + "=" * 78)
    report_lines.append("输出（尺寸均与输入一致，未缩放/裁剪/旋转，结果保存在内存中）：")
    sizes.append(describe(composite, "综合预览 composite", gold, report_lines, "composite.png", "RGB"))
    sizes.append(describe(lineart_rgb, "丝印层 lineart", gold, report_lines, "lineart_binarized.png", "RGB"))
    sizes.append(describe(gold_mask, "沉金蒙版 gold_mask", gold, report_lines, "gold_mask.png", "L"))
    report_lines.append("=" * 78)

    # ---- 一致性校验（五项）----
    if not all(size == src_size for size, _, _ in sizes):
        raise ValueError("输出尺寸与输入不一致")
    if set(map(tuple, sizes[0][2])) != {(0, 0, 0), (255, 255, 255), GOLD}:
        raise ValueError("综合预览出现非预期颜色")
    lineart_colors = set(map(tuple, sizes[1][2]))
    if lineart_colors != {(0, 0, 0), (255, 255, 255)} or not np.all(lineart[gold] == 255):
        raise ValueError("丝印层不是纯黑白或沉金位置未留白")
    if sizes[0][1] != int(gold.sum()):
        raise ValueError("综合预览的黄色数量与掩码不一致")
    if not np.array_equal(gold_mask == 255, gold):
        raise ValueError("蒙版白色区域与沉金掩码不一致")

    same_as_input = np.array_equal(composite, RGB_IMG)
    report_lines.append("校验通过：三张图尺寸一致；composite 仅含黑/白/纯黄；丝印层与蒙版为纯黑白；")
    report_lines.append("           沉金区域在丝印层为白、在蒙版为白，三图掩码完全一致。")
    report_lines.append(
        f"composite 与输入图逐像素一致: {same_as_input}（True 表示未改动任何线条/形状）"
    )
    report_lines.append(f"原图保持不变: {src_path}")

    return composite, lineart_rgb, gold_mask, "\n".join(report_lines)
