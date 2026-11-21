# -*- coding: utf-8 -*-
"""
case_probe.py —— 决定性实验：专门为「C 对 c」训一个二分类器，看它能不能做到 95%

逻辑：
    如果组长说「模型再强点就能到 95%」，那么把问题简化到极致：
    只分 C 和 c 两个类，数据、算力全部集中在这一件事上。
    一个专门的二分类器如果都做不到 95%，就说明图像里没有那么多信息，
    62 类整体更不可能凭空多出 5 个百分点。

对照组：
    「永远猜 C」的准确率 = C 的样本数 / (C + c)，这是无信息时的贝叶斯最优。
    二分类器如果显著高于这个数，说明还有信号可挖；如果贴着这个数，
    说明已经把图像里所有信息都用尽了。

用法：
    python tools/case_probe.py
    python tools/case_probe.py --pair O o
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
sys.path.insert(0, str(ROOT))

from common import CharCNN, pick_device, seed_everything  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, default=["C", "c"])
    ap.add_argument("--per-class", type=int, default=6000,
                    help="每个类最多用多少张训练图")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    a, b = args.pair
    d = ROOT / "dataset" / "latin"
    import json
    classes = json.loads((d / "classes.json").read_text(encoding="utf-8"))["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    ia, ib = idx[a], idx[b]

    def collect(split, cap=None):
        labels = np.load(d / f"{split}_labels.npy")
        imgs = np.load(d / f"{split}_images.npy", mmap_mode="r")
        xs, ys = [], []
        n_a = n_b = 0
        order = np.flatnonzero(np.isin(labels, [ia, ib]))
        rng = np.random.default_rng(0)
        rng.shuffle(order)
        for i in order:
            lab = int(labels[i])
            if lab == ia:
                if cap and n_a >= cap:
                    continue
                n_a += 1
                y = 0
            else:
                if cap and n_b >= cap:
                    continue
                n_b += 1
                y = 1
            xs.append(np.asarray(imgs[i], dtype=np.uint8))
            ys.append(y)
        return np.stack(xs), np.array(ys, dtype=np.int64), n_a, n_b

    xtr, ytr, na_tr, nb_tr = collect("train", args.per_class)
    xte, yte, na_te, nb_te = collect("test")
    print(f"类对 {a}/{b}")
    print(f"  训练集：{a} {na_tr} 张，{b} {nb_tr} 张（每类上限 {args.per_class}）")
    print(f"  测试集：{a} {na_te} 张，{b} {nb_te} 张")

    # 贝叶斯基线：永远猜样本多的那个
    major = 0 if na_te >= nb_te else 1
    bayes = max(na_te, nb_te) / (na_te + nb_te)
    print(f"\n  无信息基线（永远猜 {a if major==0 else b}）："
          f"{max(na_te, nb_te)}/{na_te+nb_te} = {bayes*100:.2f}%")

    device = pick_device()
    seed_everything(42)

    def loader(x, y, shuffle):
        t = TensorDataset(torch.from_numpy(x).float().unsqueeze(1) / 255.0,
                          torch.from_numpy(y))
        return DataLoader(t, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=True)

    tr = loader(xtr, ytr, True)
    te = loader(xte, yte, False)

    net = CharCNN(2, width=32).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = 0.0
    print()
    for ep in range(1, args.epochs + 1):
        net.train()
        for xb, yb in tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()

        net.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in te:
                xb, yb = xb.to(device), yb.to(device)
                correct += (net(xb).argmax(1) == yb).sum().item()
                total += len(yb)
        acc = correct / total
        best = max(best, acc)
        print(f"  第 {ep}/{args.epochs} 轮   测试准确率 {acc*100:.2f}%"
              f"   （基线 {bayes*100:.2f}%）")

    print("\n" + "=" * 58)
    print(f"专门为 {a} vs {b} 训的二分类器，最好成绩 {best*100:.2f}%")
    print(f"无信息基线（永远猜多数类）        {bayes*100:.2f}%")
    gain = (best - bayes) * 100
    print(f"比基线高出 {gain:+.2f} 个百分点")
    print("=" * 58)
    if gain < 2:
        print(f"结论：{a}/{b} 在 48×48 归一化图里几乎没有可学的大小写线索，")
        print("      二分类器贴着「全猜多数类」的贝叶斯上限，说明信息本身就没了。")
    else:
        print(f"结论：{a}/{b} 还有约 {gain:.1f} 个点可挖，值得做大小写专项。")


if __name__ == "__main__":
    main()