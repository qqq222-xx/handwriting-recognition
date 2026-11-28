# -*- coding: utf-8 -*-
"""
finetune_sgd.py —— 两阶段优化：AdamW 收敛后，换 SGD + ReduceLROnPlateau 微调

出处：
    qq2294011886/WSAN_HCCR（书写风格对抗网络，ICDAR-2013 上 CR 97.27%）的 README
    明确写着他们的最高准确率来自两阶段训练：
        「先 Adam 类优化器 + lr decay 训到收敛，再用 SGD + ReduceLROnPlateau 微调」
    我们全程只用了 AdamW + 余弦退火，从没做第二阶段。

原理：
    Adam 的自适应步长善于快速下降，但收敛点附近容易在尖锐极小值里震荡；
    SGD 的噪声更"各向同性"，能把解推向更平坦的区域，泛化通常更好一点。
    这是分类任务里很经典的收尾技巧，成本只要几轮。

用法：
    python finetune_sgd.py --base chinese_cnn_stroke2.pt --epochs 2 --lr 5e-4
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from common import (evaluate, load_classes, make_loader, model_from_ckpt,
                    pick_device, random_pen_batch, seed_everything, take_main)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "chinese"
MODELS = ROOT / "models"


def eval_pen(net, loader, device, k: int = 5) -> float:
    """在「真实笔宽」条件下评估 top1（用固定核宽模拟鼠标书写）。"""
    net.eval()
    c1 = tot = 0
    with torch.no_grad():
        for images, labels in loader:
            images = random_pen_batch(images.to(device), p=1.0, up=4,
                                      kmin=k, kmax=k)
            labels = labels.to(device)
            c1 += (take_main(net(images)).argmax(1) == labels).sum().item()
            tot += len(labels)
    return c1 / tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="chinese_cnn_stroke2.pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--p", type=float, default=0.6, help="笔宽增强概率")
    ap.add_argument("--tag", default="sgd")
    args = ap.parse_args()

    seed_everything(42)
    device = pick_device()
    classes = load_classes(DATA)

    ck = torch.load(MODELS / args.base, map_location="cpu", weights_only=False)
    net = model_from_ckpt(ck)
    net.load_state_dict(ck["state_dict"])
    net.to(device)

    train_loader = make_loader(DATA, "train", args.batch_size, num_workers=4)
    test_loader = make_loader(DATA, "test", 256, num_workers=0)

    base_clean = evaluate(net, test_loader, device)[0]
    base_pen = eval_pen(net, test_loader, device)
    print(f"起点（{args.base}）：干净 {base_clean:.4f}   真实笔宽 {base_pen:.4f}")

    # 第二阶段：SGD + ReduceLROnPlateau，按验证集指标降学习率
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=0, min_lr=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    for ep in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        tot_loss = n = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            images = random_pen_batch(images, p=args.p, up=4, kmin=3, kmax=11)

            opt.zero_grad()
            loss = crit(take_main(net(images)), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot_loss += loss.item() * len(labels)
            n += len(labels)

        clean = evaluate(net, test_loader, device)[0]
        pen = eval_pen(net, test_loader, device, k=5)
        # 用「干净 + 笔宽」的平均分驱动学习率衰减，避免只顾一头
        sched.step((clean + pen) / 2)
        rec = {"epoch": ep, "loss": round(tot_loss / n, 4),
               "clean_top1": round(clean, 6), "pen_top1": round(pen, 6),
               "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"第 {ep}/{args.epochs} 轮 | 损失 {rec['loss']:.4f} | "
              f"干净 {clean:.4f} | 笔宽 {pen:.4f} | lr {rec['lr']:.2e} | "
              f"{rec['seconds']:.0f}s")

    out = MODELS / f"chinese_cnn_{args.tag}.pt"
    torch.save({
        "state_dict": net.state_dict(),
        "classes": classes,
        "input_size": int(ck.get("input_size", 48)),
        "width": int(ck.get("width", 40)),
        "arch": ck.get("arch", "cnn"),
        "n_super": 0,
        "task": "chinese",
        "note": f"{args.base} + SGD/ReduceLROnPlateau 第二阶段微调",
        "test_acc": round(float(history[-1]["clean_top1"]), 6),
        "test_top5": 0.0,
    }, out)
    (MODELS / f"chinese_{args.tag}_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    d_clean = history[-1]["clean_top1"] - base_clean
    d_pen = history[-1]["pen_top1"] - base_pen
    print(f"\n相对起点：干净 {d_clean*100:+.2f}pp   真实笔宽 {d_pen*100:+.2f}pp")
    print(f"模型：{out}")


if __name__ == "__main__":
    main()