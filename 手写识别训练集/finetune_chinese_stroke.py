# -*- coding: utf-8 -*-
"""
finetune_chinese_stroke.py —— 给汉字模型补「笔画粗细鲁棒性」

为什么要做这件事？
    实测：把汉字测试图按真实画板笔宽变细（tools/eval_line.py --realistic），
    汉字模型 top1 从 98.4% 掉到 53%，204 个汉字里 85 个（41.7%）
    被认成 ASCII 字母数字——这就是用户在界面上写「赖骏壕」得到「赖 M 壕」的成因。
    原因：汉字模型的类别表有 3755 项，其中 171 个是 ASCII 类，
    笔画一变细，模型就退化到这些类上。
    而现有的 random_thickness_batch 只有 3×3 核（±1 像素），
    根本模拟不了这种笔宽差异。

做法：
    从 models/chinese_cnn.pt 出发，用 random_stroke_batch（3~7 可变核）
    做微调，让模型见过各种笔宽。微调后要同时满足两个条件：
        1. 干净测试集不能掉（≥ 原模型的 99.5%）；
        2. 细笔画测试集要明显上升。
    只写 models/chinese_cnn_stroke.pt，不动生产模型。

用法：
    python finetune_chinese_stroke.py --epochs 2
    python finetune_chinese_stroke.py --epochs 3 --lr 3e-4 --p 0.7
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (evaluate, load_classes, make_loader, model_from_ckpt,
                    pick_device, random_pen_batch, seed_everything, take_main)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "chinese"
MODELS = ROOT / "models"


def thin_tensor(images: torch.Tensor, k: int = 5) -> torch.Tensor:
    """保留旧名：把整批图按「真实画笔宽度」加粗，作为鲁棒性验证集。"""
    return random_pen_batch(images, p=1.0, up=4, kmin=k, kmax=k)


def eval_thin(net, loader, device, k: int = 5) -> tuple:
    """在「变细后」的数据上评估，返回 (top1, top5)。"""
    net.eval()
    c1 = c5 = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = thin_tensor(images.to(device), k)
            labels = labels.to(device)
            logits = take_main(net(images))
            c1 += (logits.argmax(1) == labels).sum().item()
            top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
            c5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
            total += len(labels)
    return c1 / total, c5 / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--p", type=float, default=0.7, help="笔画增强概率")
    ap.add_argument("--kmax", type=int, default=11, help="高分辨率下的最大核宽（11≈3像素笔宽）")
    ap.add_argument("--tag", default="stroke")
    args = ap.parse_args()

    seed_everything(42)
    device = pick_device()
    classes = load_classes(DATA)
    print(f"汉字 {len(classes)} 类    设备 {device}")

    ck_path = MODELS / "chinese_cnn.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    net = model_from_ckpt(ck)
    net.load_state_dict(ck["state_dict"])
    net.to(device)
    print(f"从 {ck_path.name} 出发微调（{sum(p.numel() for p in net.parameters())/1e6:.2f}M 参数）")

    train_loader = make_loader(DATA, "train", args.batch_size, num_workers=4)
    # 验证集用一小段，够判断趋势即可，别让微调太慢
    test_loader = make_loader(DATA, "test", 256, num_workers=0)

    base_clean = evaluate(net, test_loader, device)
    base_thin = eval_thin(net, test_loader, device, k=5)
    print(f"微调前：干净 top1 {base_clean[0]:.4f}   细笔画(k=5) top1 {base_thin[0]:.4f}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    for ep in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        tot_loss = n = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # 高分辨率模拟真实画笔宽度（48→192 加粗→降回 48）
            images = random_pen_batch(images, p=args.p, up=4,
                                      kmin=3, kmax=args.kmax)

            opt.zero_grad()
            out = net(images)
            loss = crit(take_main(out), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot_loss += loss.item() * len(labels)
            n += len(labels)
        sched.step()

        clean = evaluate(net, test_loader, device)
        thin = eval_thin(net, test_loader, device, k=5)
        rec = {"epoch": ep, "loss": round(tot_loss / n, 4),
               "clean_top1": round(clean[0], 6), "clean_top5": round(clean[1], 6),
               "thin_top1": round(thin[0], 6), "thin_top5": round(thin[1], 6),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"第 {ep}/{args.epochs} 轮 | 损失 {rec['loss']:.4f} | "
              f"干净 {clean[0]:.4f} | 细笔画 {thin[0]:.4f} | {rec['seconds']:.0f}s")

    out_path = MODELS / f"chinese_cnn_{args.tag}.pt"
    torch.save({
        "state_dict": net.state_dict(),
        "classes": classes,
        "input_size": int(ck.get("input_size", 48)),
        "width": int(ck.get("width", 40)),
        "arch": ck.get("arch", "cnn"),
        "n_super": 0,
        "task": "chinese",
        "note": "笔画粗细鲁棒性微调版（random_stroke_batch，核 3~7）",
        "test_acc": round(float(history[-1]["clean_top1"]), 6),
        "test_top5": round(float(history[-1]["clean_top5"]), 6),
    }, out_path)
    (MODELS / f"chinese_{args.tag}_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n微调后：干净 top1 {history[-1]['clean_top1']:.4f}"
          f"（原 {base_clean[0]:.4f}）  细笔画 {history[-1]['thin_top1']:.4f}"
          f"（原 {base_thin[0]:.4f}）")
    drop = base_clean[0] - history[-1]["clean_top1"]
    gain = history[-1]["thin_top1"] - base_thin[0]
    print(f"干净集变化 {drop*100:+.2f}pp   细笔画提升 {gain*100:+.2f}pp")
    if drop <= 0.0005 and gain > 0.01:
        print(f"→ 建议采用：{out_path.name}")
    else:
        print("→ 不建议直接替换，先看 history 再调参")
    print(f"模型：{out_path}")


if __name__ == "__main__":
    main()