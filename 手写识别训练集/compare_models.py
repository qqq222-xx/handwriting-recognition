# -*- coding: utf-8 -*-
"""
compare_models.py —— 在同一份测试集上配对比较两个模型

为什么要单独写：
    总体准确率差 0.1 个百分点可能只是噪声。判断“新模型真的更好”要用
    McNemar 配对检验：只看两个模型判断不一致的样本，看谁对得多。
    本脚本同时给出 top1/top5、逐类变化和 McNemar z 值。

用法：
    python compare_models.py --a models/chinese_cnn.pt --b models/chinese_cnn_plus.pt \
        --data-dir dataset/chinese_plus --tta
"""

import argparse
import json
from pathlib import Path

import numpy as np

from eval_chinese import fetch_probs, load_model


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="配对比较两个汉字模型")
    p.add_argument("--a", required=True, help="基线模型（旧）")
    p.add_argument("--b", required=True, help="挑战模型（新）")
    p.add_argument("--data-dir", default="dataset/chinese", help="测试集目录")
    p.add_argument("--batch-size", type=int, default=256, help="推理批大小")
    p.add_argument("--tta", action="store_true", help="开启测试时增强")
    p.add_argument("--save", default=None, help="把比较结果保存成 JSON")
    return p.parse_args()


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    对两个模型的逐样本对错做 McNemar 检验。

    参数:
        correct_a: 基线模型每个样本是否认对（bool 数组）
        correct_b: 新模型每个样本是否认对
    返回:
        {"b01": 旧错新对, "b10": 旧对新错, "z": 统计量, "significant": 是否显著}
    判据 z >= 2.6，对应双侧 p < 0.01（项目里一直用这个门槛，避免把噪声当提升）。
    """
    b01 = int(np.sum(~correct_a & correct_b))
    b10 = int(np.sum(correct_a & ~correct_b))
    denom = b01 + b10
    z = (abs(b10 - b01) - 1) / np.sqrt(denom) if denom else 0.0
    return {"b01": b01, "b10": b10, "z": round(float(z), 3),
            "significant": bool(z >= 2.6)}


def main() -> None:
    """主流程：两个模型各跑一遍测试集，输出准确率与配对检验。"""
    args = parse_args()
    data_dir = Path(args.data_dir)
    labels = np.load(data_dir / "test_labels.npy")

    results = {}
    for name, path in (("a", args.a), ("b", args.b)):
        net, classes, device = load_model(path)
        probs = fetch_probs(net, device, args.batch_size, args.tta, data_dir)
        pred = probs.argmax(1)
        top5 = np.argsort(-probs, axis=1)[:, :5]
        correct = pred == labels
        results[name] = {
            "path": Path(path).name,
            "classes": classes,
            "correct": correct,
            "pred": pred,
            "top1": float(correct.mean()),
            "top5": float((top5 == labels[:, None]).any(1).mean()),
        }
        print(f"{name}: {Path(path).name}  top1 {results[name]['top1']:.4%}  "
              f"top5 {results[name]['top5']:.4%}")
        del probs

    if results["a"]["classes"] != results["b"]["classes"]:
        raise SystemExit("两个模型的类别表不一致，无法配对比较")

    test = mcnemar(results["a"]["correct"], results["b"]["correct"])
    print(f"McNemar：旧错新对 {test['b01']}，旧对新错 {test['b10']}，"
          f"z={test['z']:.2f}，{'显著' if test['significant'] else '不显著'}")

    classes = results["a"]["classes"]
    # 逐类看哪些字变化最大，方便判断提升是不是集中在某些结构上
    delta = []
    for idx, ch in enumerate(classes):
        mask = labels == idx
        if not mask.any():
            continue
        d = float(results["b"]["correct"][mask].mean()
                  - results["a"]["correct"][mask].mean())
        if abs(d) > 0:
            delta.append((round(d, 6), ch, int(mask.sum())))
    delta.sort()
    print("退步最多的 10 个字：",
          "  ".join(f"{ch}{d:+.0%}" for d, ch, _ in delta[:10]))
    print("进步最多的 10 个字：",
          "  ".join(f"{ch}{d:+.0%}" for d, ch, _ in delta[::-1][:10]))

    summary = {
        "a": results["a"]["path"], "b": results["b"]["path"],
        "a_top1": round(results["a"]["top1"], 6),
        "b_top1": round(results["b"]["top1"], 6),
        "a_top5": round(results["a"]["top5"], 6),
        "b_top5": round(results["b"]["top5"], 6),
        "mcnemar": test,
        "delta_examples": {
            "worst": [[d, ch, n] for d, ch, n in delta[:20]],
            "best": [[d, ch, n] for d, ch, n in delta[::-1][:20]],
        },
        "tta": bool(args.tta),
    }
    if args.save:
        Path(args.save).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"比较结果已保存到 {args.save}")


if __name__ == "__main__":
    main()
