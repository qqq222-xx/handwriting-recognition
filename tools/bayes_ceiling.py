# -*- coding: utf-8 -*-
"""
bayes_ceiling.py —— 62 类 top1 的硬上限到底是多少

思路：
  对同形类对（C/c、O/o、S/s…），大小写线索在预处理「缩放到统一字高」时被抹掉了
  （上文 case_signal.py 已用特征 AUC 证实：C/c 0.593、O/o 0.528、S/s 0.566）。
  在没有线索的情况下，把这两个类都判成样本更多的那个，才是准确率最优解。
  于是这些类对的理论上限 = max(n_大写, n_小写) / (n_大写 + n_小写)。

  其余类别（数字、以及只需认字形不必分大小写的）假设能达到 98%~99%。
  两者加权就是这张考卷的硬上限。
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
D = ROOT / "dataset" / "latin"

# 预处理后字形几乎重合、大小写无可靠线索的类对（AUC < 0.65 的那几组）
NO_SIGNAL = [("C", "c"), ("O", "o"), ("S", "s"), ("U", "u"), ("V", "v")]
# 有弱到中等线索的类对（AUC 0.65~0.78），按 75% 计入
WEAK = [("W", "w"), ("X", "x"), ("Z", "z"), ("K", "k"), ("P", "p"),
        ("I", "l")]


def main() -> None:
    classes = json.loads((D / "classes.json").read_text(encoding="utf-8"))["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    labels = np.load(D / "test_labels.npy")
    n = len(labels)
    counts = np.bincount(np.asarray(labels), minlength=len(classes))

    # ---- 无信号类对：上限 = 众数占比 ----
    no_sig_n = 0
    no_sig_ceil = 0.0
    print("无大小写线索的类对（理论上限 = 全猜样本多的那个）")
    for a, b in NO_SIGNAL:
        if a not in idx or b not in idx:
            continue
        na, nb = counts[idx[a]], counts[idx[b]]
        m = na + nb
        best = max(na, nb) / m
        no_sig_n += m
        no_sig_ceil += max(na, nb)
        print(f"   {a}/{b}: {na} vs {nb}  →  上限 {best*100:.1f}%  ({m} 张)")
    print(f"   合计 {no_sig_n} 张，即使完美也只能对 {no_sig_ceil:.0f} 张"
          f"（{no_sig_ceil/no_sig_n*100:.1f}%）")

    # ---- 弱信号类对：按 75% 计（AUC≈0.7 的经验换算）----
    weak_n = 0
    weak_ceil = 0.0
    print("\n弱-中线索的类对（按 75% 计）")
    for a, b in WEAK:
        if a not in idx or b not in idx:
            continue
        m = counts[idx[a]] + counts[idx[b]]
        weak_n += m
        weak_ceil += m * 0.75
        print(f"   {a}/{b}: {m} 张  →  按 75% 计 {m*0.75:.0f} 张")
    print(f"   合计 {weak_n} 张")

    # ---- 其余类别 ----
    rest_n = n - no_sig_n - weak_n
    print(f"\n其余类别（数字 + 无歧义字母）：{rest_n} 张")

    print("\n" + "=" * 60)
    print("62 类 top1 硬上限")
    print("=" * 60)
    for rest_acc in (0.95, 0.97, 0.98, 0.99, 1.00):
        total = no_sig_ceil + weak_ceil + rest_n * rest_acc
        print(f"   其余类别做到 {rest_acc*100:4.0f}% → 总体上限 {total/n*100:.2f}%")

    print("\n现实参考：")
    ev = json.loads((ROOT / "models" / "eval_thick_ens_tta.json").read_text(encoding="utf-8"))
    g = ev["groups"]
    print(f"   当前实测：总体 {ev['top1']*100:.2f}%"
          f"（digit {g['digit']['acc']*100:.2f}% / upper {g['upper']['acc']*100:.2f}%"
          f" / lower {g['lower']['acc']*100:.2f}%）")

    # 歧义类对当前是不是已经接近 Bayes 最优
    print("\n歧义类对当前是否已接近 Bayes 最优：")
    pc = ev["per_class"]
    for a, b in NO_SIGNAL:
        if a not in pc or b not in pc:
            continue
        na, nb = pc[a]["n"], pc[b]["n"]
        cur = na * pc[a]["acc"] + nb * pc[b]["acc"]
        best = max(na, nb)
        print(f"   {a}/{b}: 现在对 {cur:.0f}/{na+nb}  上限 {best}/{na+nb}"
              f"  （还可涨 {best-cur:.0f} 张 = {(best-cur)/n*100:.2f}pp）")


if __name__ == "__main__":
    main()