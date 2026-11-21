# -*- coding: utf-8 -*-
"""
select_ensemble.py —— 在独立验证集上挑集成成员和权重

为什么不用测试集挑？
    昨天已经把「用测试集选模型」这个泄露修掉了（见文档 06）。挑集成成员同理：
    如果拿测试集反复试组合、只报最好那一组，报出来的数字就是「挑过的最好成绩」，
    换个测试集就站不住。所以：**验证集选成员和权重，测试集只报一次**。

做法：
    1. 把每个候选模型在验证集上的概率都算一遍（只算一次，后面任意组合复用）；
    2. 枚举 1~3 个模型的组合，用 selfopt.choose_weights 在同一份验证集上
       挑权重（它带半集交叉校验，防止在验证集上过拟合）；
    3. 按验证集准确率排序，给出推荐组合。

用法：
    python tools/select_ensemble.py
    python tools/select_ensemble.py --models latin_cnn.pt latin_cnn_v5.pt latin_cnn_cap8000.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
sys.path.insert(0, str(ROOT))

from common import model_from_ckpt, pick_device, predict_probs_batch   # noqa: E402
import selfopt                                                          # noqa: E402

DATA = ROOT / "dataset" / "latin"
MODELS = ROOT / "models"


def load_val_probs(path: Path, batch_size: int, tta: bool) -> tuple[np.ndarray, list]:
    """把一个模型在验证集上的概率矩阵算出来（(n, C)）。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = model_from_ckpt(ckpt)
    net.load_state_dict(ckpt["state_dict"])
    device = pick_device()
    net.to(device).eval()

    images = np.load(DATA / "val_images.npy", mmap_mode="r")
    probs = np.empty((len(images), len(ckpt["classes"])), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            part = np.asarray(images[start:start + batch_size], dtype=np.float32) / 255.0
            tensor = torch.from_numpy(part).unsqueeze(1).to(device)
            probs[start:start + len(part)] = predict_probs_batch(
                net, tensor, tta=tta).cpu().numpy()
    return probs, ckpt["classes"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["latin_cnn.pt", "latin_cnn_cap8000.pt",
                             "latin_cnn_v3.pt", "latin_cnn_v5.pt"],
                    help="候选模型文件名（相对 models/）")
    ap.add_argument("--max-members", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--save", default="", help="结果写成 json")
    args = ap.parse_args()

    tta = not args.no_tta
    labels = np.load(DATA / "val_labels.npy")
    print(f"验证集：{len(labels)} 张（独立验证集，来自训练集的 3%）  TTA：{'开' if tta else '关'}")

    names, probs = [], []
    for name in args.models:
        path = MODELS / name
        if not path.exists():
            print(f"  跳过（文件不存在）：{name}")
            continue
        t0 = time.time()
        p, classes = load_val_probs(path, args.batch_size, tta)
        if names and len(classes) != probs[0].shape[1]:
            print(f"  跳过（类别数不一致）：{name}")
            continue
        names.append(name)
        probs.append(p)
        acc = float((p.argmax(1) == labels).mean())
        print(f"  {name:<24} 单模型验证 top1 {acc:.4%}   ({time.time() - t0:.0f}s)")

    if not names:
        raise SystemExit("没有可用的模型")

    probs = np.stack(probs)            # (k, n, C)
    results = []
    for k in range(1, min(args.max_members, len(names)) + 1):
        for combo in itertools.combinations(range(len(names)), k):
            sub = probs[list(combo)]
            base = [1.0 / k] * k
            res = selfopt.choose_weights(sub, labels, base)
            results.append({
                "members": [names[i] for i in combo],
                "uniform_acc": round(float(selfopt._accuracy(sub, labels, base)), 6),
                "weights": res["weights"],
                "val_acc": res["val_acc"],
            })

    results.sort(key=lambda r: -r["val_acc"])
    print("\n验证集上的组合排名（权重由 selfopt 挑，带半集交叉校验）：")
    print(f"{'组合':<58}{'均匀':>10}{'调权后':>10}  权重")
    for r in results[:15]:
        combo = " + ".join(m.replace("latin_cnn", "").replace(".pt", "") or "main"
                           for m in r["members"])
        ws = "/".join(f"{w:.2f}" for w in r["weights"])
        print(f"{combo:<58}{r['uniform_acc']:>9.4%}{r['val_acc']:>10.4%}  {ws}")

    best = results[0]
    print(f"\n推荐：{' + '.join(best['members'])}")
    print(f"      验证集 {best['val_acc']:.4%}（权重 {'/'.join(f'{w:.2f}' for w in best['weights'])}）")
    print("      注意：这只是验证集结论，测试集要单独跑一次 eval_latin.py 才算数")

    if args.save:
        Path(args.save).write_text(
            json.dumps({"tta": tta, "n_val": int(len(labels)), "results": results},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存：{args.save}")


if __name__ == "__main__":
    main()