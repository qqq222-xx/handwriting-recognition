# -*- coding: utf-8 -*-
"""
analyze_ceiling.py —— 拉丁 62 类到底能不能到 95%

三个问题：
  Q1 测试集里有多少样本落在"大小写同形"的类对上？这是硬上限所在。
  Q2 给对了字母（忽略大小写），只看大小写的判别准确率是多少？
  Q3 图像里还剩多少可用于区分大小写的线索（笔画粗细 / 墨量 / 宽高比）？
"""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
D = ROOT / "dataset" / "latin"
MODELS = ROOT / "models"

# 归一化后字形几乎重合的类对（README 已列出的 10 组）
AMBIG = [("C", "c"), ("O", "o"), ("S", "s"), ("W", "w"), ("X", "x"),
         ("Z", "z"), ("U", "u"), ("V", "v"), ("K", "k"), ("P", "p")]


def main() -> None:
    classes = json.loads((D / "classes.json").read_text(encoding="utf-8"))["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    labels = np.load(D / "test_labels.npy")
    n = len(labels)
    print(f"测试集 {n} 张，{len(classes)} 类\n")

    # ---------- Q1 歧义类对占比 ----------
    amb_ids = set()
    for a, b in AMBIG:
        if a in idx and b in idx:
            amb_ids.add(idx[a])
            amb_ids.add(idx[b])
    mask_amb = np.isin(labels, list(amb_ids))
    n_amb = int(mask_amb.sum())
    print(f"Q1 歧义类对（10 组、{len(amb_ids)} 类）样本数：{n_amb}  "
          f"占测试集 {n_amb/n*100:.2f}%")

    # ---------- Q2 大小写判别能力（用现有评估记录的逐类准确率估算） ----------
    ev = json.loads((MODELS / "eval_thick_ens_tta.json").read_text(encoding="utf-8"))
    pc = ev["per_class"]
    print("\nQ2 每个歧义类对的两个类，各自准确率（= 猜对字母且猜对大小写）：")
    tot_pair_n = 0
    tot_pair_correct = 0
    for a, b in AMBIG:
        if a not in pc or b not in pc:
            continue
        na, ca = pc[a]["n"], pc[a]["acc"]
        nb, cb = pc[b]["n"], pc[b]["acc"]
        tot_pair_n += na + nb
        tot_pair_correct += na * ca + nb * cb
        print(f"   {a}/{b}:  {a} {ca*100:5.1f}% (n={na})   "
              f"{b} {cb*100:5.1f}% (n={nb})")
    acc_pair = tot_pair_correct / tot_pair_n
    print(f"   歧义类对整体 top1 = {acc_pair*100:.2f}%")

    # 大小写合并口径：把 (a,b) 视为同一类，只要猜中其中任一个就"字母对了"
    # 由 README：合并后 96.9%
    char_acc = 0.969
    print(f"\n   把大小写合并后，字母本身认对的比例 = {char_acc*100:.1f}%（README 实测）")
    print(f"   反推大小写判别准确率 ≈ {ev['top1']/char_acc*100:.1f}%")

    # ---------- Q3 目标反推 ----------
    print("\n" + "=" * 62)
    print("要到总体 95%，需要什么")
    print("=" * 62)
    groups = ev["groups"]
    digit_n, digit_a = groups["digit"]["n"], groups["digit"]["acc"]
    upper_n, upper_a = groups["upper"]["n"], groups["upper"]["acc"]
    lower_n, lower_a = groups["lower"]["n"], groups["lower"]["acc"]
    cur = (digit_n * digit_a + upper_n * upper_a + lower_n * lower_a) / n
    print(f"现状：digit {digit_a*100:.2f}%  upper {upper_a*100:.2f}%  "
          f"lower {lower_a*100:.2f}%  总体 {cur*100:.2f}%")

    for target in (0.92, 0.93, 0.94, 0.95):
        need = (target * n - digit_n * digit_a - upper_n * upper_a) / lower_n
        print(f"  总体 {target*100:.0f}% → 小写必须达到 {need*100:.2f}%"
              + ("   ← 超过大写，不可能" if need > upper_a else ""))

    print("\n如果字母合并口径(96.9%)不变、只靠大小写判别提升：")
    print(f"  大小写判别现在 ≈ {ev['top1']/char_acc*100:.1f}%")
    for case_acc in (0.95, 0.97, 0.98, 0.99):
        print(f"  大小写判别 {case_acc*100:.0f}% → 总体 {char_acc*case_acc*100:.2f}%")

    # ---------- Q4 图像里还剩什么线索 ----------
    print("\n" + "=" * 62)
    print("Q4 48x48 图像里还有多少能区分大小写的线索")
    print("=" * 62)
    imgs = np.load(D / "test_images.npy", mmap_mode="r")
    print(f"{'字符':<4}{'n':>7}{'墨量占比':>11}{'包围盒高':>10}{'包围盒宽':>10}{'宽高比':>9}")
    for a, b in AMBIG[:6]:
        for ch in (a, b):
            if ch not in idx:
                continue
            sel = np.flatnonzero(labels == idx[ch])[:600]
            batch = np.asarray(imgs[sel], dtype=np.float32) / 255.0
            ink = batch.mean()
            rows = (batch.max(axis=2) > 0.3)
            cols = (batch.max(axis=1) > 0.3)
            h = rows.mean()
            w = cols.mean()
            print(f"{ch:<4}{len(sel):>7}{ink*100:>10.2f}%{h*48:>10.1f}{w*48:>10.1f}{w/max(h,1e-6):>9.3f}")


if __name__ == "__main__":
    main()