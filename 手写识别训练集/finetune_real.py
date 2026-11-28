# -*- coding: utf-8 -*-
"""
finetune_real.py —— 在「真实推理管线」生成的数据上微调汉字模型

背景：
    前两次微调（直接形态学加粗、高分辨率加粗）在内部指标上都涨，
    但端到端真实管线全部下降。根因找到了：训练侧和推理侧不是同一套变换。
    推理时笔画变粗的同时会重新裁剪、重新缩放，字身相对缩小；
    训练侧没有这一步，模型学到的是假鲁棒性。

    现在改用 make_realistic_chinese.py 生成的数据——它就是走推理那条代码路径
    产出的（渲染到 160px → 调笔宽 → prepare_image 归一化到 48），
    墨迹占比 13.8%，和真实鼠标书写（13.0%）一致。

数据配方：
    真实渲染版 45k + 原始干净图 45k（各半）
    为什么要混干净图：只喂粗笔画会让模型忘掉细笔画能力，
    而扫描件/图片导入那条路仍然需要它。各半是保守选择。

用法：
    python finetune_real.py --epochs 2 --lr 3e-4 --tag real
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import (evaluate, load_classes, make_loader, model_from_ckpt,
                    pick_device, random_affine_batch, seed_everything, take_main)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"


class Mixed(Dataset):
    """两套数据拼在一起：真实渲染版 + 干净原图。"""

    def __init__(self, real_dir: Path, clean_dir: Path, n_clean: int, seed: int):
        self.real_i = np.load(real_dir / "train_images.npy", mmap_mode="r")
        self.real_l = np.load(real_dir / "train_labels.npy")
        self.clean_i = np.load(clean_dir / "train_images.npy", mmap_mode="r")
        self.clean_l = np.load(clean_dir / "train_labels.npy")
        rng = np.random.default_rng(seed)
        self.clean_idx = rng.choice(len(self.clean_l),
                                    min(n_clean, len(self.clean_l)),
                                    replace=False)
        self.n_real = len(self.real_l)

    def __len__(self) -> int:
        return self.n_real + len(self.clean_idx)

    def __getitem__(self, i: int):
        if i < self.n_real:
            arr, lab = self.real_i[i], self.real_l[i]
        else:
            j = self.clean_idx[i - self.n_real]
            arr, lab = self.clean_i[j], self.clean_l[j]
        img = torch.from_numpy(np.asarray(arr, dtype=np.float32) / 255.0)
        return img.unsqueeze(0), int(lab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="chinese_cnn_stroke2.pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-clean", type=int, default=45060)
    ap.add_argument("--real-dir", default="chinese_real",
                    help="真实渲染训练集目录名（dataset/ 下）")
    ap.add_argument("--tag", default="real")
    args = ap.parse_args()

    seed_everything(42)
    device = pick_device()
    classes = load_classes(DATA / "chinese")

    ck = torch.load(ROOT / "models" / args.base, map_location="cpu",
                    weights_only=False)
    net = model_from_ckpt(ck)
    net.load_state_dict(ck["state_dict"])
    net.to(device)

    ds = Mixed(DATA / args.real_dir, DATA / "chinese", args.n_clean, seed=7)
    tr = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True)
    test_loader = make_loader(DATA / "chinese", "test", 256, num_workers=0)
    print(f"训练集 {len(ds)} 张（真实渲染 {ds.n_real} + 干净 {len(ds.clean_idx)}）")

    base_clean = evaluate(net, test_loader, device)[0]
    print(f"起点 {args.base}：干净 top1 {base_clean:.4f}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    for ep in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        tot = n = 0
        for images, labels in tr:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # 只做轻度仿射：笔画宽度已经由真实渲染覆盖，不再叠加人工加粗
            images = random_affine_batch(images, strength=0.6)

            opt.zero_grad()
            loss = crit(take_main(net(images)), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(labels)
            n += len(labels)
        sched.step()
        clean = evaluate(net, test_loader, device)[0]
        rec = {"epoch": ep, "loss": round(tot / n, 4),
               "clean_top1": round(clean, 6),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"第 {ep}/{args.epochs} 轮 | 损失 {rec['loss']:.4f} | "
              f"干净 {clean:.4f} | {rec['seconds']:.0f}s")

    out = ROOT / "models" / f"chinese_cnn_{args.tag}.pt"
    torch.save({
        "state_dict": net.state_dict(),
        "classes": classes,
        "input_size": int(ck.get("input_size", 48)),
        "width": int(ck.get("width", 40)),
        "arch": ck.get("arch", "cnn"),
        "n_super": 0,
        "task": "chinese",
        "note": "真实推理管线数据微调（渲染160px调笔宽→prepare_image）+ 干净图各半",
        "test_acc": round(float(history[-1]["clean_top1"]), 6),
        "test_top5": 0.0,
    }, out)
    (ROOT / "models" / f"chinese_{args.tag}_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n模型：{out}")


if __name__ == "__main__":
    main()