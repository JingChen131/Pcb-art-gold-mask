# -*- coding: utf-8 -*-
"""
线稿沉金分层：只做逐像素的颜色判定、颜色替换与二值化。
不使用任何图像生成模型，不重绘、不缩放、不裁剪、不旋转、不修改原图。

用法: python process_gold.py --src "输入图片路径" [--mode all|bright] [--no-aa]

输出（写入输入图片所在文件夹）:
    composite.png          白底 / 黑线 / 纯黄 (255,215,0)
    lineart_binarized.png  纯黑白丝印层，沉金位置留白
    gold_mask.png          黑底白形状，白色 = 沉金开窗
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from PIL import Image

DEFAULT_SRC = r"C:\Users\Lenovo\Desktop\新建文件夹\demoV2.png"
GOLD = (255, 215, 0)
THRESHOLD = 140


def components(mask: np.ndarray, min_area: int = 4):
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
            tuple(np.round(RGB_IMG[m].mean(axis=0)).astype(int)),
            tuple(np.round(HSV_IMG[m].mean(axis=0)).astype(int)),
        ))
    out.sort(reverse=True)
    return out


def describe(path: str, label: str, gold: np.ndarray):
    im = Image.open(path)
    a = np.asarray(im.convert("RGB"))
    yellow = int(((a[:, :, 0] == 255) & (a[:, :, 1] == 215) & (a[:, :, 2] == 0)).sum())
    white = int(((a[:, :, 0] == 255) & (a[:, :, 1] == 255) & (a[:, :, 2] == 255)).sum())
    region = a[gold]
    region_yellow = int(((region[:, 0] == 255) & (region[:, 1] == 215) & (region[:, 2] == 0)).sum())
    region_white = int(((region[:, 0] == 255) & (region[:, 1] == 255) & (region[:, 2] == 255)).sum())
    uniq = np.unique(a.reshape(-1, 3), axis=0)
    print(f"  {label:<26} 文件={os.path.basename(path)}  尺寸={im.size}  模式={im.mode}")
    print(f"  {'':<26} 识别到的黄色像素数={int(gold.sum())}  "
          f"该区域在本图中: 纯黄={region_yellow} 纯白={region_white}")
    print(f"  {'':<26} 全图纯黄像素={yellow}  全图纯白像素={white}  唯一颜色数={len(uniq)}")
    return im.size, yellow, uniq


def main() -> None:
    global RGB_IMG, HSV_IMG

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC, help="输入图片路径（支持中文）")
    ap.add_argument("--mode", choices=["all", "bright"], default="all",
                    help="all = RGB 条件 OR HSV 条件(含暗金棕装饰); bright = 仅 RGB 条件(明显亮黄)")
    ap.add_argument("--no-aa", action="store_true",
                    help="不吸纳黄色块边缘的浅黄抗锯齿像素")
    args = ap.parse_args()

    src_path = os.path.abspath(args.src)
    out_dir = os.path.dirname(src_path)
    src = Image.open(src_path)                  # Pillow 直接支持中文路径
    src_size = src.size
    rgb_img = src.convert("RGB")                # 原图 alpha 全为 255
    RGB_IMG = np.asarray(rgb_img).copy()
    gray = np.asarray(rgb_img.convert("L"))     # 灰度，供阈值 140 使用
    HSV_IMG = cv2.cvtColor(RGB_IMG, cv2.COLOR_RGB2HSV)

    R, G, B = [RGB_IMG[:, :, i].astype(np.int16) for i in range(3)]
    H, S, V = [HSV_IMG[:, :, i].astype(np.int16) for i in range(3)]

    mask_rgb = (R > 180) & (G > 140) & (B < 110)
    mask_hsv = (H >= 15) & (H <= 40) & (S > 120) & (V > 150)
    core = (mask_rgb | mask_hsv) if args.mode == "all" else mask_rgb

    print("=" * 78)
    print(f"输入: {src_path}")
    print(f"原图尺寸={src_size} 模式={src.mode}  唯一颜色数={len(np.unique(RGB_IMG.reshape(-1, 3), axis=0))}")
    print(f"阈值判定: mode={args.mode}  RGB命中={int(mask_rgb.sum())}  "
          f"HSV命中={int(mask_hsv.sum())}  核心黄色像素={int(core.sum())}")
    print(f"线稿二值化(阈值{THRESHOLD}): 灰度<140 像素={int((gray < THRESHOLD).sum())}  "
          f"灰度>=140 像素={int((gray >= THRESHOLD).sum())}")
    print("=" * 78)

    # ---- 疑似误选检测：偏暗/偏棕、不像明显黄色的命中区域 ----
    suspicious = core & ((V < 200) | (H < 22) | (G < 160))
    sus = components(suspicious, min_area=4)
    print(f"\n[疑似非沉金区域] 颜色偏暗/偏橙棕、被阈值命中的连通块共 {len(sus)} 个：")
    if sus:
        print("   序号  面积   bbox(x,y,w,h)          中心(x,y)       均RGB          均HSV(H,S,V)")
        for i, (area, bbox, cen, mrgb, mhsv) in enumerate(sus[:40], 1):
            print(f"   {i:>3}  {area:>5}  {str(bbox):<22} {str(cen):<16} {str(mrgb):<15} {mhsv}")
        if len(sus) > 40:
            print(f"   ... 其余 {len(sus) - 40} 个小块略")
    else:
        print("   无（无需确认阈值）")
    print(f"   疑似像素合计={int(suspicious.sum())}")

    # ---- 黄色块边缘的浅黄抗锯齿像素：紧邻核心 1px 且明显偏暖、灰度 >= 140 ----
    if not args.no_aa:
        near = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8), 1).astype(bool) & ~core
        aa = near & (R > 200) & (G > 165) & (B < 190) & ((R - B) > 45) & (gray >= THRESHOLD)
        print(f"\n[抗锯齿边缘] 紧邻黄色核心的浅黄像素纳入 {int(aa.sum())} 个（不吞并灰度<140 的黑色线条）")
        gold = core | aa
    else:
        gold = core

    print(f"[最终沉金掩码] 黄色像素数 = {int(gold.sum())}")

    # ---- 逐像素生成三张图，三张图共用同一掩码 ----
    binary = np.where(gray < THRESHOLD, 0, 255).astype(np.uint8)

    composite = np.repeat(binary[:, :, None], 3, axis=2)
    composite[gold] = GOLD

    lineart = binary.copy()
    lineart[gold] = 255                       # 沉金位置不放丝印
    lineart_rgb = np.repeat(lineart[:, :, None], 3, axis=2)

    gold_mask = np.where(gold, 255, 0).astype(np.uint8)

    out_composite = os.path.join(out_dir, "composite.png")
    out_lineart = os.path.join(out_dir, "lineart_binarized.png")
    out_mask = os.path.join(out_dir, "gold_mask.png")

    assert src_path not in [os.path.abspath(p) for p in (out_composite, out_lineart, out_mask)], \
        "输出路径与输入原图相同，拒绝覆盖原图"

    Image.fromarray(composite).save(out_composite)
    Image.fromarray(lineart_rgb).save(out_lineart)
    Image.fromarray(gold_mask).save(out_mask)

    print("\n" + "=" * 78)
    print("输出（尺寸均与输入一致，未缩放/裁剪/旋转，未覆盖原图）：")
    sizes = []
    for p, name in ((out_composite, "综合预览 composite"),
                    (out_lineart, "丝印层 lineart"),
                    (out_mask, "沉金蒙版 gold_mask")):
        sizes.append(describe(p, name, gold))
    print("=" * 78)

    # ---- 一致性校验 ----
    assert all(s == src_size for s, _, _ in sizes), "输出尺寸与输入不一致"
    assert set(map(tuple, sizes[0][2])) == {(0, 0, 0), (255, 255, 255), GOLD}, "composite 出现非预期颜色"
    assert set(map(tuple, sizes[1][2])) == {(0, 0, 0), (255, 255, 255)}, "丝印层不是纯黑白"
    assert sizes[0][1] == int(gold.sum()), "综合预览的黄色数量与掩码不一致"
    lm = np.asarray(Image.open(out_mask))
    assert np.array_equal(lm == 255, gold), "蒙版白色区域与沉金掩码不一致"
    assert np.array_equal(np.asarray(Image.open(out_lineart).convert("L"))[gold] == 255,
                          np.ones(int(gold.sum()), dtype=bool)), "丝印层沉金位置未留白"
    same_as_input = np.array_equal(np.asarray(Image.open(out_composite).convert("RGB")), RGB_IMG)
    print("校验通过：三张图尺寸一致；composite 仅含黑/白/纯黄；丝印层与蒙版为纯黑白；")
    print("           沉金区域在丝印层为白、在蒙版为白，三图掩码完全一致。")
    print(f"composite 与输入图逐像素一致: {same_as_input}（True 表示未改动任何线条/形状）")
    print(f"原图保持不变: {src_path}")


if __name__ == "__main__":
    main()
