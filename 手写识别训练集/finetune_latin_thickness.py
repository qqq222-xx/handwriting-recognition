# -*- coding: utf-8 -*-
"""
finetune_latin_thickness.py —— 用“笔画粗细增强”微调数字·字母模型

背景：
    EMNIST 的笔画在 48×48 下半宽中位数约 4 像素，而鼠标画板缩到 48×48 后
    常常只有 1~2 像素。细线数字会被模型看成同形字母（0→O、4→A、7→T、2→Z）。
    画板已经按字高自适应加粗，但写整行时字小、笔画还是偏细。

做法：
    在现有主模型上、用带随机加粗/变细增强的数据再训几轮（小学习率），
    让模型对笔宽不敏感。训练时不碰 dataset/ 和主模型，只写
    models/latin_cnn_thick.pt，方便对比后再决定是否替换主模型。

用法：
    python finetune_latin_thickness.py --epochs 3
    python finetune_latin_thickness.py --epochs 5 --lr 2e-4 --tag v2
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from common import (CharCNN, make_loader, pick_device, predict_probs_batch,
                    seed_everything, train_one_epoch)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
MODELS = ROOT / "models"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="用笔画粗细增强微调数字·字母模型")
    p.add_argument("--epochs", type=int, default=3, help="微调轮数")
    p.add_argument("--lr", type=float, default=2e-4, help="学习率（微调用小值）")
    p.add_argument("--batch-size", type=int, default=128, help="批大小")
    p.add_argument("--eval-n", type=int, default=4000, help="每轮验证抽多少张测试图")
    p.add_argument("--final-n", type=int, default=6000, help="最终对比抽多少张（开 TTA）")
    p.add_argument("--tag", default="thick", help="输出文件名后缀：latin_cnn_<tag>.pt")
    p.add_argument("--seed", type=int, default=11, help="随机种子")
    return p.parse_args()


def erode(arr: np.ndarray, times: int) -> np.ndarray:
    """把一张 48×48 灰度图的笔画腐蚀若干次，模拟鼠标细线。"""
    if times <= 0:
        return arr
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out = arr
    for _ in range(times):
        out = cv2.erode(out, kernel)
    return out


def make_subset(images, labels, idx, erode_n: int) -> tuple:
    """按固定下标取一批测试图，并可选地腐蚀成细笔画版本。"""
    xs = np.stack([erode(np.asarray(images[i], np.uint8), erode_n) for i in idx])
    ys = np.asarray(labels[idx], np.int64)
    return torch.from_numpy(xs.astype(np.float32) / 255.0).unsqueeze(1), torch.from_numpy(ys)


@torch.no_grad()
def evaluate_fast(net, x: torch.Tensor, y: torch.Tensor, device) -> tuple:
    """不开 TTA 的快速评估，返回 (top1, top5)。"""
    net.eval()
    correct1 = correct5 = 0
    for start in range(0, len(x), 256):
        xb = x[start:start + 256].to(device)
        logits = net(xb)
        correct1 += (logits.argmax(1) == y[start:start + 256].to(device)).sum().item()
        top5 = logits.topk(5, dim=1).indices
        correct5 += (top5 == y[start:start + 256].to(device).unsqueeze(1)).any(1).sum().item()
    return correct1 / len(x), correct5 / len(x)


@torch.no_grad()
def evaluate_tta(net, x: torch.Tensor, y: torch.Tensor, device) -> tuple:
    """开 TTA 的评估（和软件推理同一条路），返回 (top1, top5)。"""
    net.eval()
    correct1 = correct5 = 0
    for start in range(0, len(x), 64):
        xb = x[start:start + 64].to(device)
        prob = predict_probs_batch(net, xb, tta=True)
        ys = y[start:start + 64].to(device)
        correct1 += (prob.argmax(1) == ys).sum().item()
        top5 = prob.topk(5, dim=1).indices
        correct5 += (top5 == ys.unsqueeze(1)).any(1).sum().item()
    return correct1 / len(x), correct5 / len(x)


def load_net(path: Path, device):
    """加载模型，返回 (net, classes, ckpt)。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    net = model_from_ckpt(ckpt).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, classes, ckpt


def main() -> None:
    """微调主流程：加载 -> 逐轮训练/验证 -> 保存候选模型 -> 与主模型对比。"""
    args = parse_args()
    seed_everything(args.seed)
    device = pick_device()
    print(f"设备：{device}", flush=True)

    task_dir = DATASET / "latin"
    train_loader = make_loader(task_dir, "train", args.batch_size, pin_memory=False)
    print(f"训练样本：{len(train_loader.dataset)}", flush=True)

    base_path = MODELS / "latin_cnn.pt"
    base_net, classes, base_ckpt = load_net(base_path, device)
    size = int(base_ckpt.get("input_size", 48))
    width = int(base_ckpt.get("width", 32))

    test_imgs = np.load(task_dir / "test_images.npy", mmap_mode="r")
    test_labs = np.load(task_dir / "test_labels.npy", mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    val_idx = rng.choice(len(test_labs), min(args.eval_n, len(test_labs)), replace=False)
    val_orig = make_subset(test_imgs, test_labs, val_idx, 0)
    val_thin = make_subset(test_imgs, test_labs, val_idx, 2)
    print("验证集：原始半宽约 4 px，细线版约 2.2 px", flush=True)

    base_orig = evaluate_fast(base_net, *val_orig, device)
    base_thin = evaluate_fast(base_net, *val_thin, device)
    print(f"基线 原样 top1 {base_orig[0]*100:.2f}% | 细线 top1 {base_thin[0]*100:.2f}%",
          flush=True)

    model = CharCNN(len(classes), width=width).to(device)
    model.load_state_dict(base_ckpt["state_dict"])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion,
                                          device, augment=True, strength=1.0)
        scheduler.step()
        orig = evaluate_fast(model, *val_orig, device)
        thin = evaluate_fast(model, *val_thin, device)
        history.append({"epoch": epoch, "loss": loss, "train_acc": train_acc,
                        "orig_top1": orig[0], "thin_top1": thin[0]})
        print(f"第 {epoch}/{args.epochs} 轮 | 损失 {loss:.4f} | 训练 {train_acc:.4f} | "
              f"原样 {orig[0]*100:.2f}% | 细线 {thin[0]*100:.2f}% | "
              f"{time.time() - t0:.0f}s", flush=True)

        # 每轮都存一份，进程被系统回收也能接着看结果
        torch.save({
            "state_dict": model.state_dict(),
            "classes": classes,
            "input_size": size,
            "width": width,
            "task": "latin",
            "test_acc": max(orig[0], 0.0),
            "test_top5": max(orig[1], 0.0),
            "thin_acc": thin[0],
            "base_test_acc": float(base_ckpt.get("test_acc", 0.0)),
            "note": f"笔画粗细增强微调 {epoch}/{args.epochs} 轮",
        }, MODELS / f"latin_cnn_{args.tag}_last.pt")

    # 最终对比：在更大的子集上开 TTA（和软件实际推理一致）
    final_idx = rng.choice(len(test_labs), min(args.final_n, len(test_labs)), replace=False)
    fin_orig = make_subset(test_imgs, test_labs, final_idx, 0)
    fin_thin = make_subset(test_imgs, test_labs, final_idx, 2)

    print("\n最终对比（开 TTA）：", flush=True)
    base = (evaluate_tta(base_net, *fin_orig, device), evaluate_tta(base_net, *fin_thin, device))
    cand = (evaluate_tta(model, *fin_orig, device), evaluate_tta(model, *fin_thin, device))
    print(f"基线   原样 {base[0][0]*100:.2f}% / top5 {base[0][1]*100:.2f}% | "
          f"细线 {base[1][0]*100:.2f}%", flush=True)
    print(f"候选   原样 {cand[0][0]*100:.2f}% / top5 {cand[0][1]*100:.2f}% | "
          f"细线 {cand[1][0]*100:.2f}%", flush=True)

    out_path = MODELS / f"latin_cnn_{args.tag}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "input_size": size,
        "width": width,
        "task": "latin",
        "test_acc": cand[0][0],
        "test_top5": cand[0][1],
        "thin_acc": cand[1][0],
        "base_test_acc": float(base_ckpt.get("test_acc", 0.0)),
        "note": "笔画粗细增强微调",
    }, out_path)
    (MODELS / f"latin_{args.tag}_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    drop = (base[0][0] - cand[0][0]) * 100
    gain = (cand[1][0] - base[1][0]) * 100
    print(f"\n结论：原样变化 {-drop:+.2f} 个百分点，细线变化 {gain:+.2f} 个百分点", flush=True)
    if drop <= 0.3 and gain > 0.3:
        print(f"建议采用：把 {out_path.name} 复制成 latin_cnn.pt（先备份旧模型）", flush=True)
    else:
        print("建议保留主模型不动；候选模型已保存，可继续调参再试", flush=True)


if __name__ == "__main__":
    main()
