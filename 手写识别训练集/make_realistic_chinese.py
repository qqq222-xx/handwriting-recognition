# -*- coding: utf-8 -*-
"""
make_realistic_chinese.py —— 用「真实推理管线」生成汉字训练集

为什么不再在 48×48 上加粗？
    之前两次微调都失败：内部指标（固定核宽加粗）显示提升，真实管线却下降。
    根因是两套变换不等价：
        训练侧：48×48 归一化图  →  放大到 192 → 加粗 → 降回 48
        推理侧：160px 画布书写   →  裁墨迹 → 等比缩到 40px → 贴到 48 中心
    第二步里有「重新裁剪 + 重新缩放」，笔画变粗的同时字身会缩小，
    而训练侧没有这一步。分布对不上，模型学到的鲁棒性是假的。

做法：
    直接把训练集的字图送进和推理完全相同的代码路径：
        PIL 图 → _realistic_tile（放大到 160px、按笔宽加粗）
                → common.prepare_image（裁空白、缩到 40px、居中贴 48）
    产出 npy，之后在它上面微调。train / test 分布这才真正一致。

用法：
    python make_realistic_chinese.py --per-class 12 --pen 0.02
    python make_realistic_chinese.py --out dataset/chinese_real
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "tools"))

from eval_line import _realistic_tile          # noqa: E402  复用同一套渲染
from common import prepare_image               # noqa: E402  复用推理预处理

DATA = ROOT / "dataset" / "chinese"


def _affine_rotate(img: Image.Image, deg: float, scale: float = 1.0,
                   shear: float = 0.0, expand: float = 1.35) -> Image.Image:
    """
    在**高分辨率**上做旋转/缩放/错切。

    为什么必须在高分辨率做？
        48×48 上图里字只占 40 像素，转 8° 会立刻在四角产生空洞、
        笔画边缘被锯齿撕裂；而在 160~216 像素上转同样的角度，
        是平滑的几何变换，降采样回 48 后才是真实书写那种"整体歪一点"。

    参数:
        img:   白底黑字的 PIL 图
        deg:   旋转角度（度）
        scale: 缩放系数
        shear: 错切系数（模拟写字时手往一边倒）
        expand: 输出画布相对原图的放大倍数，留出旋转后的空白
    """
    w, h = img.size
    cw, ch = int(w * expand), int(h * expand)
    canvas = Image.new("L", (cw, ch), 255)
    canvas.paste(img, ((cw - w) // 2, (ch - h) // 2))
    # PIL 的 rotate 只支持角度，缩放和错切用仿射变换 matrix 参数一起做
    c = math.cos(math.radians(deg)) * scale
    s = math.sin(math.radians(deg)) * scale
    # 2x2 矩阵 [[c, -s],[s, c]] 叠加上错切 [[1, shear],[0, 1]]
    a = c + s * shear
    b = -s
    d = s
    e = c
    canvas = canvas.transform((cw, ch), Image.AFFINE,
                              (a, b, (cw - w * a - h * b) / 2,
                               d, e, (ch - w * d - h * e) / 2),
                              resample=Image.BICUBIC, fillcolor=255)
    bbox = canvas.getbbox()
    return canvas.crop(bbox) if bbox else canvas


def _elastic(img: Image.Image, alpha: float = 0.06,
             seed: int | None = None) -> Image.Image:
    """
    弹性形变：给字形叠一层平滑的随机位移场，模拟笔画弯曲程度差异。

    在 48×48 上做弹性会把 1 像素的笔画震断；在 160px 上做再降采样，
    得到的是"手写不那么规整"的自然效果。
    """
    rng = np.random.default_rng(seed)
    w, h = img.size
    low = 5
    disp = rng.normal(size=(2, low, low))
    # 三线性插值放大到原尺寸，保证位移场是平滑的
    ys = np.linspace(0, low - 1, h)
    xs = np.linspace(0, low - 1, w)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    def up(a):
        y0 = np.clip(np.floor(yy).astype(int), 0, low - 2)
        x0 = np.clip(np.floor(xx).astype(int), 0, low - 2)
        fy = yy - y0
        fx = xx - x0
        return (a[y0, x0] * (1 - fy) * (1 - fx) + a[y0 + 1, x0] * fy * (1 - fx)
                + a[y0, x0 + 1] * (1 - fy) * fx + a[y0 + 1, x0 + 1] * fy * fx)

    dy = up(disp[0]) * alpha * h
    dx = up(disp[1]) * alpha * w
    gy, gx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    sy = np.clip(gy + dy, 0, h - 1).astype(np.float32)
    sx = np.clip(gx + dx, 0, w - 1).astype(np.float32)

    arr = np.asarray(img, dtype=np.float32)
    # 双线性采样
    y0 = np.floor(sy).astype(int); x0 = np.floor(sx).astype(int)
    y1 = np.clip(y0 + 1, 0, h - 1); x1 = np.clip(x0 + 1, 0, w - 1)
    fy = (sy - y0)
    fx = (sx - x0)
    out = (arr[y0, x0] * (1 - fy) * (1 - fx) + arr[y1, x0] * fy * (1 - fx)
           + arr[y0, x1] * (1 - fy) * fx + arr[y1, x1] * fy * fx)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="L")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=12,
                    help="每类取多少张（3755 类 × 12 ≈ 4.5 万张）")
    ap.add_argument("--pen", type=float, default=0.02,
                    help="笔画调整量，与 eval_line --pen 保持一致")
    ap.add_argument("--pen-h", type=int, default=160)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "chinese_real"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--aug", action="store_true",
                    help="高分辨率下加仿射(旋转/缩放/错切)+弹性形变，"
                         "覆盖倾斜、拉伸、笔画弯曲等书写差异")
    ap.add_argument("--rot", type=float, default=8.0, help="最大旋转角度")
    ap.add_argument("--shear", type=float, default=0.18, help="最大错切系数")
    ap.add_argument("--scale", type=float, default=0.10, help="缩放抖动幅度")
    ap.add_argument("--elastic", type=float, default=0.05, help="弹性形变强度")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    classes = json.loads((DATA / "classes.json").read_text(encoding="utf-8"))["classes"]
    labels = np.load(DATA / "train_labels.npy")
    images = np.load(DATA / "train_images.npy", mmap_mode="r")
    rng = np.random.default_rng(args.seed)

    by_label = {}
    for i, y in enumerate(np.asarray(labels)):
        by_label.setdefault(int(y), []).append(i)

    picked = []
    for c in range(len(classes)):
        idxs = by_label.get(c, [])
        if not idxs:
            continue
        take = min(args.per_class, len(idxs))
        picked.extend(rng.choice(idxs, take, replace=False).tolist())

    print(f"抽样 {len(picked)} 张（{len(classes)} 类，每类 ≤{args.per_class}）")
    print(f"渲染参数：pen={args.pen:+.2f}  pen_h={args.pen_h}"
          + (f"  高分辨率增强：旋转±{args.rot}° 错切±{args.shear} "
             f"缩放±{args.scale} 弹性{args.elastic}" if args.aug else "  （未开增强）"))

    t0 = time.time()
    buf = np.zeros((len(picked), 48, 48), dtype=np.uint8)
    lab = np.zeros(len(picked), dtype=np.int16)
    aug_rng = random.Random(args.seed)

    for n, i in enumerate(picked):
        # 数据集是白字黑底 → 转成白底黑字的 PIL，供渲染
        arr = np.asarray(images[i])
        img = Image.fromarray((255 - arr).astype(np.uint8), mode="L")
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        img = _realistic_tile(img, args.pen_h, args.pen)      # 放大 + 调笔宽
        if args.aug:
            # 顺序：先几何（旋转/缩放/错切），再弹性弯曲，最后归一化
            img = _affine_rotate(
                img,
                deg=aug_rng.uniform(-args.rot, args.rot),
                scale=1.0 + aug_rng.uniform(-args.scale, args.scale),
                shear=aug_rng.uniform(-args.shear, args.shear))
            img = _elastic(img, alpha=args.elastic, seed=aug_rng.randrange(1 << 30))
        t = prepare_image(img)                                # 裁空白 + 缩到 40px + 居中
        buf[n] = (t.squeeze().numpy() * 255).astype(np.uint8)
        lab[n] = int(labels[i])
        if (n + 1) % 5000 == 0:
            el = time.time() - t0
            print(f"  {n+1}/{len(picked)}  {el:.0f}s  预计还需 "
                  f"{el/(n+1)*(len(picked)-n-1):.0f}s", flush=True)

    np.save(out / "train_images.npy", buf)
    np.save(out / "train_labels.npy", lab)
    # test 沿用原测试集的真实渲染版由评测脚本现算，这里只拷贝类别表
    (out / "classes.json").write_text(
        (DATA / "classes.json").read_text(encoding="utf-8"), encoding="utf-8")

    ink = (buf > 127).mean()
    print(f"\n完成：{len(picked)} 张，墨迹占比 {ink*100:.2f}%"
          f"（原数据集约 6.3%）")
    print(f"输出：{out}")
    print(f"用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()