# -*- coding: utf-8 -*-
"""
prepare_extra.py —— 给汉字训练集补更多书写人样本（CASIA-HWDB 1.0/1.1）

为什么需要它：
    现在的 dataset/chinese 只用了 CASIA 1.0 的 28 个训练分片，约 21 万张，
    平均每个字只有 56 张；而 1.0 总共有 166 个分片，还有 1.1/1.2。
    本脚本按「每类总样本数上限」从指定分片里均匀抽样，和原训练集合并，
    测试集原样保留——这样新旧模型能在同一份测试集上直接比较。

    补 1.0 全量（推荐，测试集也是 1.0 的不同书写人，没有域偏移）：
        python prepare_extra.py --raw D:\\hwr_10 --cap 200 \\
            --pattern "handwrite-1.0-train_chunk*.parquet"

输出：
    dataset/chinese_plus/train_images.npy / train_labels.npy
    dataset/chinese_plus/test_images.npy  / test_labels.npy   （从原数据集复制）
    dataset/chinese_plus/classes.json                          （类别表 + 新计数）

用法：
    python prepare_extra.py --raw D:\\hwr_full --cap 200
"""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import prepare_data as P

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "dataset" / "chinese"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="用 CASIA 1.1 扩充汉字训练集")
    p.add_argument("--raw", default=r"D:\hwr_full",
                   help="放 handwrite-1.1-train_chunk*.parquet 的目录")
    p.add_argument("--base", default=str(BASE_DIR),
                   help="原有汉字数据集目录（默认 dataset/chinese）")
    p.add_argument("--out", default=str(ROOT / "dataset" / "chinese_plus"),
                   help="输出目录（默认 dataset/chinese_plus）")
    p.add_argument("--cap", type=int, default=200,
                   help="每个字合并后的总样本上限（含原训练集）")
    p.add_argument("--seed", type=int, default=2026,
                   help="抽样随机种子，保证结果可复现")
    p.add_argument("--meta", default=None,
                   help="HuggingFace 数据集元数据 JSON；给了就按其中记录的文件大小"
                        "跳过还没下载完的分片")
    p.add_argument("--pattern", default="handwrite-1.1-train_chunk*.parquet",
                   help="分片文件名匹配模式（默认 1.1；补 1.0 全量时传 "
                        "\"handwrite-1.0-train_chunk*.parquet\"）")
    return p.parse_args()


def complete_files(raw: Path, meta_path: str | None, pattern: str) -> list:
    """
    列出可以安全读取的分片。

    下载是并行进行的，目录里会同时存在“已经写完整”和“正在写”的文件。
    直接读后者会得到 Parquet magic 错误。给了 --meta 时按官方文件大小过滤，
    没给时只检查文件非空（适合全部下载完的情况）。
    """
    files = sorted(raw.glob(pattern))
    if not meta_path:
        return [f for f in files if f.stat().st_size > 0]

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    expected = {s["rfilename"]: s.get("size", 0)
                for s in meta.get("siblings", [])}
    good = []
    for path in files:
        want = expected.get(path.name, 0)
        if want and path.stat().st_size == want:
            good.append(path)
        else:
            print(f"  跳过未下完的分片：{path.name}"
                  f"（{path.stat().st_size}/{want} 字节）")
    return good


def decode_labels(series) -> list:
    """
    把 parquet 里的标签列逐条解码成汉字。

    1.1 分片的标签是“两字节小端 Unicode”的字符串形式（如 '!\\x00'），
    直接复用 prepare_data.decode_char_label，保证和建原数据集时一致。
    """
    out = []
    for lab in series:
        ch = P.decode_char_label(lab)
        out.append(ch)
    return out


def collect_candidates(files: list, cls_index: dict, quota: np.ndarray):
    """
    扫描每个分片的标签列，按类别收集候选 (文件号, 行号)。

    只读标签列（很小），不碰图片，所以扫完 39 个分片只要几秒。
    参数:
        files:     分片路径列表
        cls_index: 字 -> 类别下标
        quota:     每个类还需要补多少张（下标同 cls_index）
    返回:
        candidates: 类别下标 -> [(文件号, 行号), ...]
    """
    candidates = defaultdict(list)
    for file_idx, path in enumerate(files):
        labels = decode_labels(pd.read_parquet(path, columns=["label"])["label"])
        for row_idx, ch in enumerate(labels):
            cls = cls_index.get(ch)
            if cls is not None and quota[cls] > 0:
                candidates[cls].append((file_idx, row_idx))
        print(f"  扫描标签 {file_idx + 1}/{len(files)}：{path.name}"
              f"（候选累计 {sum(len(v) for v in candidates.values())}）")
    return candidates


def plan_sample(candidates: dict, quota: np.ndarray, seed: int):
    """
    每个类别随机抽 quota 张，返回 {文件号: [(行号, 类别), ...]}。

    随机抽样而不是“从头取够为止”，是为了让补充样本分散在不同书写人，
    避免只学了排在前面的那几个分片（分片大致按书写人顺序切）。
    """
    rng = random.Random(seed)
    plan = defaultdict(list)
    short = 0
    for cls, need in enumerate(quota):
        if need <= 0:
            continue
        pool = candidates.get(cls, [])
        if len(pool) < need:
            short += 1
            chosen = pool
        else:
            chosen = rng.sample(pool, need)
        for file_idx, row_idx in chosen:
            plan[file_idx].append((row_idx, cls))
    if short:
        print(f"  注意：有 {short} 个类别候选不足，按实际数量补充")
    return plan


def main() -> None:
    """主流程：读旧数据 -> 扫标签 -> 抽样 -> 解码图片 -> 写新数据集。"""
    args = parse_args()
    raw = Path(args.raw)
    base_dir = Path(args.base)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((base_dir / "classes.json").read_text(encoding="utf-8"))
    classes = meta["classes"]
    cls_index = {ch: i for i, ch in enumerate(classes)}
    n_cls = len(classes)

    base_images = np.load(base_dir / "train_images.npy", mmap_mode="r")
    base_labels = np.load(base_dir / "train_labels.npy")
    base_counts = np.bincount(base_labels, minlength=n_cls)
    quota = np.maximum(0, args.cap - base_counts)
    print(f"原训练集 {len(base_labels)} 张，类别 {n_cls}，"
          f"每类 {base_counts.min()}~{base_counts.max()}")
    print(f"目标每类上限 {args.cap}，还需要补 {int(quota.sum())} 张")

    files = complete_files(raw, args.meta, args.pattern)
    if not files:
        raise SystemExit(f"{raw} 里没有可用的分片（模式：{args.pattern}）")
    print(f"找到 {len(files)} 个已下完的分片")

    candidates = collect_candidates(files, cls_index, quota)
    plan = plan_sample(candidates, quota, args.seed)
    total_new = sum(len(v) for v in plan.values())
    print(f"计划补充 {total_new} 张，分布在 {len(plan)} 个分片")

    # 预分配最终的 npy：先拷原训练集，再逐张填新样本，避免把几十万张图
    # 同时放在 Python 列表里（本机内存不宽裕）。
    total = len(base_labels) + total_new
    out_images = np.lib.format.open_memmap(
        out_dir / "train_images.npy", mode="w+", dtype=np.uint8,
        shape=(total, P.IMG_SIZE, P.IMG_SIZE))
    chunk = 8192
    for start in range(0, len(base_labels), chunk):
        # 最后一块可能不足 chunk，按实际长度切片，否则形状对不上
        n = min(chunk, len(base_labels) - start)
        out_images[start:start + n] = base_images[start:start + n]
    out_labels = np.empty(total, dtype=np.int16)
    out_labels[:len(base_labels)] = base_labels

    pos = len(base_labels)
    done = 0
    for file_idx in sorted(plan):
        path = files[file_idx]
        frame = pd.read_parquet(path, columns=["image"])
        for row_idx, cls in sorted(plan[file_idx]):
            img = P._to_pil(frame["image"].iat[row_idx])
            arr = P.normalize(img)
            out_images[pos] = arr
            out_labels[pos] = cls
            pos += 1
            done += 1
            if done % 25000 == 0:
                print(f"  已转换 {done}/{total_new}")
        del frame
        print(f"  完成分片 {path.name}")
    out_images.flush()
    del out_images
    np.save(out_dir / "train_labels.npy", out_labels)

    # 测试集原样复制，保证新旧模型评估口径完全一致
    for name in ("test_images.npy", "test_labels.npy"):
        shutil.copyfile(base_dir / name, out_dir / name)

    counts = np.bincount(out_labels, minlength=n_cls)
    new_meta = {
        "classes": classes,
        "train_counts": [int(x) for x in counts],
        "img_size": int(P.IMG_SIZE),
    }
    (out_dir / "classes.json").write_text(
        json.dumps(new_meta, ensure_ascii=False), encoding="utf-8")

    print(f"\n完成：训练 {total} 张（原 {len(base_labels)} + 新 {total_new}）")
    print(f"每类样本数：最少 {counts.min()}，中位数 {int(np.median(counts))}，"
          f"最多 {counts.max()}")
    print(f"输出目录：{out_dir}")


if __name__ == "__main__":
    main()
