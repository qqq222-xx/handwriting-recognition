# -*- coding: utf-8 -*-
"""
eval_latin.py —— 在完整测试集上评估「数字·字母」模型

和 verify_models.py 的区别：
    verify_models.py 只抽几百张，走的是「软件真实推理链路」，用来抓预处理不一致；
    本脚本跑完整测试集（6.8 万张），并按数字/大写/小写分组统计，
    用来比较两次训练到底谁更好，尤其是小写字母这种样本少、容易被总体准确率掩盖的部分。

用法：
    python eval_latin.py                                  # 默认评估 models/latin_cnn.pt
    python eval_latin.py --model models/latin_cnn_full.pt # 指定模型
    python eval_latin.py --model a.pt b.pt                # 多个模型做概率平均（集成）
    python eval_latin.py --tta                            # 开启测试时增强（软件默认开启）
    python eval_latin.py --save out.json                  # 把逐类准确率存成 JSON
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from common import model_from_ckpt, predict_probs_batch, pick_device

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "latin"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="在完整测试集上评估数字·字母模型")
    p.add_argument("--model", nargs="+",
                   default=[str(ROOT / "models" / "latin_cnn.pt")],
                   help="模型文件路径；给多个时做概率平均（集成）")
    p.add_argument("--batch-size", type=int, default=256, help="推理批大小")
    p.add_argument("--tta", action="store_true", help="开启测试时增强（更慢，但更接近软件实际效果）")
    p.add_argument("--save", default=None, help="把逐类准确率保存成 JSON 的路径")
    return p.parse_args()


def load_model(path: str):
    """
    加载模型文件，返回 (网络, 类别表, 设备)。

    模型文件里同时存了类别表和输入尺寸，所以不用再读 classes.json；
    这也保证「模型输出第 i 个分数」和「类别表第 i 个字符」永远对得上。
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    net = model_from_ckpt(ckpt)
    net.load_state_dict(ckpt["state_dict"])
    device = pick_device()
    net.to(device).eval()
    return net, classes, device


def fetch_probs(net, device, batch_size: int, tta: bool) -> np.ndarray:
    """
    把整个测试集过一遍，返回 (N, 类别数) 的概率矩阵。

    一次跑完再统一算指标，比边跑边统计更容易看清「错在哪些类」。
    """
    images = np.load(DATASET / "test_images.npy", mmap_mode="r")
    total = len(images)
    probs = np.empty((total, len(net.classifier[-1].weight)), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, total, batch_size):
            part = np.asarray(images[start:start + batch_size], dtype=np.float32) / 255.0
            tensor = torch.from_numpy(part).unsqueeze(1).to(device)
            probs[start:start + len(part)] = predict_probs_batch(
                net, tensor, tta=tta).cpu().numpy()
    return probs


def group_of(ch: str) -> str:
    """把一个类别字符归到「数字 / 大写 / 小写」三组之一。"""
    if ch.isdigit():
        return "digit"
    return "upper" if ch.isupper() else "lower"


def summarize(probs: np.ndarray, labels: np.ndarray, classes: list) -> dict:
    """
    计算整套指标。

    返回的字典里包含：
        top1 / top5            总体准确率
        balanced               逐类准确率的平均值（小写字母不会被样本多的大写淹没）
        groups                 数字 / 大写 / 小写三组的准确率
        per_class              每个类别的准确率和测试样本数
        confusions             混淆最多的 (真实, 预测) 对
    """
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    hit1 = pred == labels
    hit5 = (top5 == labels[:, None]).any(1)

    per_class = {}
    for idx, ch in enumerate(classes):
        mask = labels == idx
        if mask.any():
            per_class[ch] = {
                "n": int(mask.sum()),
                "acc": round(float(hit1[mask].mean()), 6),
            }

    groups = {}
    for name in ("digit", "upper", "lower"):
        idxs = [i for i, ch in enumerate(classes) if group_of(ch) == name]
        mask = np.isin(labels, idxs)
        if mask.any():
            groups[name] = {
                "n": int(mask.sum()),
                "acc": round(float(hit1[mask].mean()), 6),
            }

    conf = Counter()
    for t, p in zip(labels[~hit1], pred[~hit1]):
        conf[(classes[int(t)], classes[int(p)])] += 1

    # 字符级口径（大小写无关）：把 62 类折叠成 36 个超类
    # （数字 0-9 + 字母 A-Z）后再看预测对不对。
    # 这是手写识别（HTR/OCR）领域的标准报法，用来衡量"字形认得准不准"；
    # 62 类 top1 则额外苛求"还得猜对大小写"，而 C/c、O/o、S/s 这类字形
    # 在统一字高后几乎没有大小写线索，后者天然吃亏。
    super_ids = []
    s_index = {}
    for ch in classes:
        s = ch.upper() if ch.isalpha() else ch
        if s not in s_index:
            s_index[s] = len(s_index)
        super_ids.append(s_index[s])
    super_ids = np.array(super_ids, dtype=np.int64)
    hit_char = super_ids[pred] == super_ids[labels]

    return {
        "top1": round(float(hit1.mean()), 6),
        "top5": round(float(hit5.mean()), 6),
        "char_acc": round(float(hit_char.mean()), 6),
        "balanced": round(float(np.mean([v["acc"] for v in per_class.values()])), 6),
        "groups": groups,
        "per_class": per_class,
        "confusions": [[a, b, n] for (a, b), n in conf.most_common(30)],
    }


def main() -> None:
    """评估主流程：加载模型 -> 批量推理 -> 打印指标。"""
    args = parse_args()
    labels = np.load(DATASET / "test_labels.npy")

    start = time.time()
    loaded = [load_model(path) for path in args.model]
    classes = loaded[0][1]
    for path, (_, other_classes, _) in zip(args.model[1:], loaded[1:]):
        if other_classes != classes:
            raise SystemExit(f"{path} 的类别表和 {args.model[0]} 不一致，无法平均概率")

    # 多个模型：每个都过一遍测试集，再把概率按列平均。
    # 类别表已确认一致，所以按列相加不会错位。
    probs = None
    for net, _, device in loaded:
        p = fetch_probs(net, device, args.batch_size, args.tta)
        probs = p if probs is None else probs + p
    probs = probs / len(loaded)

    report = summarize(probs, labels, classes)
    report["model"] = " + ".join(str(Path(path).name) for path in args.model)
    report["tta"] = bool(args.tta)
    report["seconds"] = round(time.time() - start, 1)

    print(f"模型：{report['model']}    TTA：{'开' if args.tta else '关'}"
          f"    测试样本：{len(labels)}    用时：{report['seconds']}s")
    print(f"总体 top1：{report['top1']:.4%}    top5：{report['top5']:.4%}")
    print(f"字符级（大小写无关）：{report['char_acc']:.4%}")
    print(f"逐类平均：{report['balanced']:.4%}")
    for name in ("digit", "upper", "lower"):
        g = report["groups"][name]
        print(f"  {name:5}: {g['acc']:.4%}  (n={g['n']})")

    worst = sorted(report["per_class"].items(), key=lambda kv: kv[1]["acc"])[:15]
    print("最差的 15 个类：")
    print("  " + "  ".join(f"{ch}:{v['acc']:.0%}(n{v['n']})" for ch, v in worst))
    print("最常见的 10 个混淆：")
    print("  " + "  ".join(f"{a}->{b}:{n}" for a, b, n in report["confusions"][:10]))

    if args.save:
        Path(args.save).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"逐类结果已保存到 {args.save}")


if __name__ == "__main__":
    main()
