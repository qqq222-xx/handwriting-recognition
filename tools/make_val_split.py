# -*- coding: utf-8 -*-
"""
make_val_split.py —— 从训练集里切出独立验证集，消除「用测试集选模型」的泄露

背景：
    原来的 train.py 每轮都在 test 上评估、并保存 test 准确率最高的那一版。
    这等于用考卷挑模型、再用同一张考卷报分，属于模型选择泄漏
    （文档 05 第 116 行已经如实记录了这条缺陷）。
    现在从 train 里切一份验证集出来，选模型改用它，test 只在最后报一次分。

做法：
    按类分层抽样，每个类取 round(ratio * 该类训练样本数) 张，至少 1 张。
    写三个文件，完全不改动原 train_*.npy / test_*.npy：
        val_images.npy   (Nv, S, S) uint8
        val_labels.npy   (Nv,)      int16
        val_index.npy    (Nv,)      int32 —— 这些样本在原 train 数组里的下标，
                                             训练时用它在 train 中排除它俩

用法：
    python tools/make_val_split.py --task latin   --ratio 0.03
    python tools/make_val_split.py --task chinese --ratio 0.03
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
DATASET = ROOT / "dataset"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["latin", "chinese"])
    ap.add_argument("--ratio", type=float, default=0.03,
                    help="每个类抽多少比例做验证集（默认 3%%）")
    ap.add_argument("--seed", type=int, default=20261119, help="固定种子，保证可复现")
    ap.add_argument("--force", action="store_true", help="已存在也重新生成")
    args = ap.parse_args()

    d = DATASET / args.task
    if not (d / "train_labels.npy").exists():
        raise SystemExit(f"找不到 {d / 'train_labels.npy'}")

    if (d / "val_labels.npy").exists() and not args.force:
        print(f"{args.task} 已有验证集，跳过（要重切加 --force）")
        return 0

    labels = np.load(d / "train_labels.npy")
    n_total = len(labels)
    n_cls = int(labels.max()) + 1
    print(f"{args.task}: 训练集 {n_total} 张，{n_cls} 类")

    rng = np.random.default_rng(args.seed)

    # 按类分层抽样：每类取 round(ratio*n)，至少 1 张，最多留 1 张给训练
    picked = []
    for c in range(n_cls):
        idx = np.flatnonzero(labels == c)
        take = max(1, int(round(args.ratio * len(idx))))
        take = min(take, max(1, len(idx) - 1))       # 至少给训练集留 1 张
        picked.append(rng.choice(idx, take, replace=False))
    val_index = np.sort(np.concatenate(picked)).astype(np.int32)

    print(f"抽出 {len(val_index)} 张作为验证集（{len(val_index)/n_total*100:.2f}%）")

    # 拷图片：分块写，避免把 951 MB 一次性读进内存
    src = np.load(d / "train_images.npy", mmap_mode="r")
    shape = src.shape[1:]
    val_labels = labels[val_index].astype(np.int16)

    out_img = d / "val_images.npy"
    tmp = d / "val_images.npy.tmp"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=src.dtype,
                                    shape=(len(val_index),) + shape)
    step = 4096
    for s in range(0, len(val_index), step):
        sel = val_index[s:s + step]
        arr[s:s + len(sel)] = np.asarray(src[sel])
    arr.flush()
    del arr
    tmp.replace(out_img)

    np.save(d / "val_labels.npy", val_labels)
    np.save(d / "val_index.npy", val_index)

    # 记一份元信息，供文档与角色 C 引用
    meta = {
        "task": args.task,
        "source": "train",
        "ratio": args.ratio,
        "seed": args.seed,
        "n_total_train": int(n_total),
        "n_val": int(len(val_index)),
        "n_train_remaining": int(n_total - len(val_index)),
        "n_classes": n_cls,
        "method": "按类分层抽样，每类 max(1, round(ratio*n))，不放回",
        "note": "验证集只用于选最优轮次与自优化权重；测试集只在最终评估时使用一次",
    }
    (d / "val_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  val_images.npy  {out_img.stat().st_size/1e6:.1f} MB")
    print(f"  val_labels.npy  {val_labels.shape}")
    print(f"  val_index.npy   {val_index.shape}")
    print(f"  val_meta.json   已写")
    print(f"\n剩余训练样本 {n_total - len(val_index)} 张")
    return 0


if __name__ == "__main__":
    sys.exit(main())