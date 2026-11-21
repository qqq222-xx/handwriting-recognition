# -*- coding: utf-8 -*-
"""
eval_chinese.py —— 在完整测试集上评估「汉字」模型

和 eval_latin.py 是同一套思路，只是数据集换成汉字：
    * 可以一次评估多个模型（概率平均，用于比较集成效果）；
    * 输出总体 top1 / top5、最差的若干类、最常见的混淆；
    * 结果可以存成 JSON，方便和上一次训练对比。

用法：
    python eval_chinese.py                                  # 评估主模型
    python eval_chinese.py --model models/chinese_cnn_b.pt  # 评估第二个模型
    python eval_chinese.py --model a.pt b.pt --tta --save out.json
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from common import model_from_ckpt, predict_probs_batch, pick_device

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "chinese"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="在完整测试集上评估汉字模型")
    p.add_argument("--model", nargs="+",
                   default=[str(ROOT / "models" / "chinese_cnn.pt")],
                   help="模型文件路径；给多个时做概率平均（集成）")
    p.add_argument("--batch-size", type=int, default=256, help="推理批大小")
    p.add_argument("--tta", action="store_true",
                   help="开启测试时增强（软件默认开启）")
    p.add_argument("--save", default=None, help="把逐类准确率保存成 JSON 的路径")
    p.add_argument("--data-dir", default=None,
                   help="替换测试集目录（默认 dataset/chinese）。扩充实验里"
                        "如果新数据集复制了同一份测试集，用它指定")
    return p.parse_args()


def load_model(path: str):
    """
    加载一个汉字模型，返回 (网络, 类别表, 设备)。

    模型文件里同时存了类别表，所以不用再读 classes.json；
    这样模型输出的第 i 个分数和类别表第 i 个字永远对得上。
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    net = model_from_ckpt(ckpt)
    net.load_state_dict(ckpt["state_dict"])
    device = pick_device()
    net.to(device).eval()
    return net, classes, device


@torch.no_grad()
def fetch_probs(net, device, batch_size: int, tta: bool,
                data_dir: Path = DATASET) -> np.ndarray:
    """
    把整个汉字测试集过一遍，返回 (N, 类别数) 的概率矩阵。

    一次算完再统一统计，便于比较“错在哪些字”。
    参数:
        data_dir: 测试集所在目录，默认 dataset/chinese
    """
    images = np.load(Path(data_dir) / "test_images.npy", mmap_mode="r")
    total = len(images)
    probs = np.empty((total, len(net.classifier[-1].weight)), dtype=np.float32)

    for start in range(0, total, batch_size):
        part = np.asarray(images[start:start + batch_size], dtype=np.float32) / 255.0
        tensor = torch.from_numpy(part).unsqueeze(1).to(device)
        probs[start:start + len(part)] = predict_probs_batch(
            net, tensor, tta=tta).cpu().numpy()
    return probs


def summarize(probs: np.ndarray, labels: np.ndarray, classes: list) -> dict:
    """
    计算总体指标、逐类准确率和最常见的混淆。

    参数:
        probs:   (N, C) 概率
        labels:  (N,) 真实类别下标
        classes: 类别表
    返回:
        可直接写 JSON 的字典
    """
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    hit1 = pred == labels
    hit5 = (top5 == labels[:, None]).any(1)

    per_class = {}
    for idx, ch in enumerate(classes):
        mask = labels == idx
        if mask.any():
            per_class[ch] = {"n": int(mask.sum()),
                             "acc": round(float(hit1[mask].mean()), 6)}

    conf = Counter()
    for t, p in zip(labels[~hit1], pred[~hit1]):
        conf[(classes[int(t)], classes[int(p)])] += 1

    return {
        "top1": round(float(hit1.mean()), 6),
        "top5": round(float(hit5.mean()), 6),
        "per_class": per_class,
        "confusions": [[a, b, n] for (a, b), n in conf.most_common(30)],
    }


def main() -> None:
    """评估主流程：加载模型 -> 批量推理 -> 打印指标。"""
    args = parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else DATASET
    labels = np.load(data_dir / "test_labels.npy")
    started = time.time()

    loaded = [load_model(path) for path in args.model]
    classes = loaded[0][1]
    for path, (_, other_classes, _) in zip(args.model[1:], loaded[1:]):
        if other_classes != classes:
            raise SystemExit(f"{path} 的类别表和 {args.model[0]} 不一致，无法平均概率")

    # 多模型：每个都过一遍测试集，再把概率按列平均
    probs = None
    for net, _, device in loaded:
        p = fetch_probs(net, device, args.batch_size, args.tta, data_dir)
        probs = p if probs is None else probs + p
    probs = probs / len(loaded)

    report = summarize(probs, labels, classes)
    report["model"] = " + ".join(Path(path).name for path in args.model)
    report["tta"] = bool(args.tta)
    report["seconds"] = round(time.time() - started, 1)

    print(f"模型：{report['model']}    TTA：{'开' if args.tta else '关'}"
          f"    测试样本：{len(labels)}    用时：{report['seconds']}s")
    print(f"总体 top1：{report['top1']:.4%}    top5：{report['top5']:.4%}")

    worst = sorted(report["per_class"].items(),
                   key=lambda kv: kv[1]["acc"])[:15]
    print("最差的 15 个字：")
    print("  " + "  ".join(f"{ch}:{v['acc']:.0%}(n{v['n']})" for ch, v in worst))
    print("最常见的 10 个混淆：")
    print("  " + "  ".join(f"{a}->{b}:{n}" for a, b, n in report["confusions"][:10]))

    if args.save:
        Path(args.save).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"逐类结果已保存到 {args.save}")


if __name__ == "__main__":
    main()
