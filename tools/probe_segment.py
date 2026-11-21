# -*- coding: utf-8 -*-
"""
probe_segment.py —— 切分多档 gap_ratio 的实验探针

背景：
    实测纯汉字整行有 4.7% 被切错（「侣」切成「个吕」、「较」切成「车交」、
    「演」把 氵 切出去）。切错一次，后面识别再准也没用，所以这是整行识别
    当前最大的瓶颈。

这个脚本要回答三个问题：
    1. 换一个 gap_ratio，能不能把切错的那些行救回来？（覆盖率）
    2. 如果能，有没有一个不依赖答案的分数，能把「切对了的那一档」挑出来？
       候选分数：汉字模型 Top-1 置信度均值、最小置信度、块宽/字高一致性。
    3. 汉字行的字宽和字高是不是真的接近 1:1？（能不能当先验用）

用法：
    python tools/probe_segment.py --lines 40
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import Api, Model            # noqa: E402
from segment import ink_mask, segment_line   # noqa: E402
from eval_line import Split, make_line       # noqa: E402

RATIOS = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.28]


def block_geometry(img, crops):
    """返回每一块的 (宽, 高) 以及整行字高（墨迹高度）。"""
    mask = ink_mask(img)
    rows = np.flatnonzero(mask.any(axis=1))
    height = int(rows[-1] - rows[0] + 1) if rows.size else 0
    geo = []
    for crop in crops:
        m = ink_mask(crop)
        r = np.flatnonzero(m.any(axis=1))
        c = np.flatnonzero(m.any(axis=0))
        if r.size and c.size:
            geo.append((int(c[-1] - c[0] + 1), int(r[-1] - r[0] + 1)))
        else:
            geo.append((0, 0))
    return height, geo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    chinese = Split("chinese")
    rec = Api.__new__(Api)
    rec.chinese = Model("chinese")
    rec.latin = Model("latin")

    cases = []
    for _ in range(args.lines):
        n = rng.randint(3, 6)
        items = [(chinese, rng.choice(chinese.cjk_ids)) for _ in range(n)]
        line, truth = make_line(items, rng)
        if line is not None:
            cases.append((line, truth))

    print(f"汉字行 {len(cases)} 行，试 {len(RATIOS)} 档 gap_ratio\n")

    cover = 0
    picked_right_by_mean = 0
    picked_right_by_min = 0
    exact_hits = []
    width_ratio = []

    for line, truth in cases:
        want = len(truth)
        rows = []
        for ratio in RATIOS:
            crops = segment_line(line, gap_ratio=ratio)
            if not crops:
                rows.append((ratio, 0, 0.0, 0.0, 0.0))
                continue
            tops = rec.chinese.predict_many(crops, k=1, tta=False)
            confs = [t[0][1] if t else 0.0 for t in tops]
            height, geo = block_geometry(line, crops)
            # 宽度一致性：块宽的中位数 / 字高，理想接近 0.9~1.0
            widths = [g[0] for g in geo if g[0] > 0]
            med = float(np.median(widths)) / max(1, height) if widths else 0.0
            rows.append((ratio, len(crops), float(np.mean(confs)),
                         float(np.min(confs)), med))

        # 1. 覆盖率：有没有某一档切出正确块数
        ok = [r for r in rows if r[1] == want]
        if ok:
            cover += 1
            exact_hits.append((truth, want, rows))
            # 2. 用「置信度均值」在块数正确的档里挑最高（模拟真实选择）
            best_mean = max(rows, key=lambda r: (r[2], -abs(r[1] - want)))
            if best_mean[1] == want:
                picked_right_by_mean += 1
            best_min = max(rows, key=lambda r: (r[3], -abs(r[1] - want)))
            if best_min[1] == want:
                picked_right_by_min += 1
        # 3. 宽度/字高分布：只统计块数正确的那些档
        for r in ok:
            if r[4] > 0:
                width_ratio.append(r[4])

    print(f"有某一档能切对的行：{cover}/{len(cases)}  ({cover / len(cases) * 100:.1f}%)")
    if cover:
        print(f"  其中「置信度均值最高」能挑对：{picked_right_by_mean}/{cover}")
        print(f"  其中「最小置信度最高」能挑对：{picked_right_by_min}/{cover}")
    if width_ratio:
        print(f"\n块宽/字高（切对时）：中位 {np.median(width_ratio):.2f}  "
              f"四分位 {np.percentile(width_ratio, 25):.2f}~{np.percentile(width_ratio, 75):.2f}")

    print("\n逐行明细（块数 / 均值置信度）：")
    for truth, want, rows in exact_hits[:15]:
        cells = " ".join(f"{r[1]:>2}/{r[2]:.2f}" for r in rows)
        print(f"  真值 {truth} (应 {want} 块) | " + " ".join(
            f"{ratio:.2f}:{r[1]}/{r[2]:.2f}" for ratio, r in zip(RATIOS, rows)))


if __name__ == "__main__":
    main()