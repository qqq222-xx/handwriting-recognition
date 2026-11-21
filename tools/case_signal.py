# -*- coding: utf-8 -*-
"""
case_signal.py —— 大小写到底还能不能分开？用特征 AUC 直接量

对每一组同形类对，抽取几张便宜的特征，算「单独用这个特征区分大小写」的 AUC：
    0.5 = 完全分不开（噪声）   0.7~0.8 = 有弱信号   0.9+ = 强信号

特征：
    ink      墨量占比（笔画粗细的代理，缩放会把小字放大→笔画相对变粗）
    height   墨迹包围盒高度
    width    墨迹包围盒宽度
    aspect   宽高比
    cent_h   墨量在垂直方向的质心（小写常偏低，如 p/g/q）
    top_gap  上边缘到墨迹的距离
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
D = ROOT / "dataset" / "latin"
AMBIG = [("C", "c"), ("O", "o"), ("S", "s"), ("U", "u"), ("V", "v"),
         ("P", "p"), ("W", "w"), ("X", "x"), ("Z", "z"), ("K", "k")]


def feats(batch: np.ndarray) -> dict:
    """batch: (N,48,48) float32 in [0,1]"""
    ink = batch.mean(axis=(1, 2))
    mask = batch > 0.3
    h = mask.any(axis=2).mean(axis=1)          # 包围盒高 / 48
    w = mask.any(axis=1).mean(axis=1)          # 包围盒宽 / 48
    aspect = w / np.maximum(h, 1e-6)
    # 质心
    yy = np.arange(48)[None, :, None]
    mass = batch.sum(axis=(1, 2)) + 1e-6
    cent_h = (batch.sum(axis=2) * np.arange(48)[None, :]).sum(axis=1) / mass / 48
    # 上边距：从上往下第一行有墨的位置
    anyrow = mask.any(axis=2)
    top_gap = np.argmax(anyrow, axis=1) / 48.0
    return {"ink": ink, "height": h, "width": w, "aspect": aspect,
            "cent_h": cent_h, "top_gap": top_gap}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """用秩和公式算 AUC，不需要 sklearn。"""
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # 处理并列：同值给平均秩
    vals = allv[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> None:
    classes = json.loads((D / "classes.json").read_text(encoding="utf-8"))["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    labels = np.load(D / "train_labels.npy", mmap_mode="r")
    imgs = np.load(D / "train_images.npy", mmap_mode="r")

    print("特征层面的可分性（AUC，用训练集；0.5 分不开，0.8 以上有戏）\n")
    names = ["ink", "height", "width", "aspect", "cent_h", "top_gap"]
    head = f"{'类对':<8}" + "".join(f"{n:>9}" for n in names) + f"{'最好':>9}"
    print(head)
    print("-" * len(head))

    best_map = {}
    for a, b in AMBIG:
        if a not in idx or b not in idx:
            continue
        fa, fb = [], []
        for ch, bucket in ((a, fa), (b, fb)):
            sel = np.flatnonzero(np.asarray(labels) == idx[ch])[:1500]
            batch = np.asarray(imgs[sel], dtype=np.float32) / 255.0
            bucket.append(feats(batch))
        fa, fb = fa[0], fb[0]
        row = []
        for n in names:
            v = auc(fa[n], fb[n])
            # AUC 是对称的，取 >0.5 的方向
            row.append(max(v, 1 - v))
        best = max(row)
        best_map[f"{a}/{b}"] = round(best, 3)
        print(f"{a+'/'+b:<8}" + "".join(f"{x:>9.3f}" for x in row)
              + f"{best:>9.3f}")

    print("\n结论：")
    strong = [k for k, v in best_map.items() if v >= 0.80]
    weak = [k for k, v in best_map.items() if v < 0.65]
    print(f"  单特征就有强信号(≥0.80)的类对：{strong or '无'}")
    print(f"  单特征基本分不开(<0.65)的类对：{weak or '无'}")
    print("  注：这里是单个特征。CNN 能用特征组合，实际上限比这个高，")
    print("      但如果连最优单特征都只有 0.55，说明图像里几乎没留大小写线索。")


if __name__ == "__main__":
    main()