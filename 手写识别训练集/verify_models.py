# -*- coding: utf-8 -*-
"""
verify_models.py —— 端到端自检脚本

只做一件事：把测试集里的图片，按「软件真实走的那条路」再过一遍，
看识别结果对不对。

为什么要单独跑这个？
    train.py 评估时直接把 npy 里的数组喂给模型，
    而软件（app.py）是先把图片交给 common.prepare_image 做裁剪/缩放再喂。
    两条路的预处理必须一致，否则训练准确率再高，软件里也照样认错。
    这个脚本走的就是 app.py 那条路，能把这种不一致当场抓出来。

用法：
    python verify_models.py            # 每个任务抽 300 张
    python verify_models.py --n 1000   # 抽 1000 张
"""

import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image

from app import Api

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="端到端自检：测试集图片 -> 软件同款预处理 -> 识别")
    p.add_argument("--n", type=int, default=300, help="每个任务抽样多少张")
    p.add_argument("--seed", type=int, default=2024, help="抽样随机种子")
    return p.parse_args()


def load_split(task: str, n: int, seed: int):
    """
    从 dataset/<task>/test_*.npy 里随机抽 n 条样本。

    返回:
        [(数据集原始尺寸的 uint8 图, 类别名), ...]
    """
    import json

    task_dir = DATASET / task
    images = np.load(task_dir / "test_images.npy")
    labels = np.load(task_dir / "test_labels.npy")
    classes = json.loads((task_dir / "classes.json").read_text(encoding="utf-8"))["classes"]

    rng = random.Random(seed)
    picked = rng.sample(range(len(labels)), min(n, len(labels)))
    return [(images[i], classes[int(labels[i])]) for i in picked]


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """
    把 npy 里的数组转成 PIL 图片，再转成「白底黑字」。

    数据集里存的是黑底白字；软件画板导出的是白底黑字。
    这里故意翻成白底黑字，模拟用户手写后软件拿到的那张图，
    这样才能真正检验 prepare_image 的反色/裁剪逻辑。
    """
    arr = 255 - arr                       # 黑底白字 -> 白底黑字
    img = Image.fromarray(arr)
    # 放大到 192x192，模拟画板分辨率（放大后仍是同样的形状，不改变字形比例）
    return img.resize((192, 192), Image.LANCZOS)


def check(api: Api, task: str, n: int, seed: int) -> tuple:
    """
    用软件同一条链路识别 n 张测试图。

    返回:
        (top1 正确率, top5 正确率, 失败样例列表)
    """
    samples = load_split(task, n, seed)
    model = api.latin if task == "latin" else api.chinese
    if not model.ready:
        raise SystemExit(f"{task} 模型还没训练，先跑 train.py --task {task}")

    hit1 = hit5 = 0
    fails = []
    for arr, truth in samples:
        # 走和 app.py 完全一样的路：PIL 图片 -> Model.predict -> prepare_image
        img = numpy_to_pil(arr)
        top = model.predict(img, k=5)

        guesses = [c for c, _ in top]
        if guesses and guesses[0] == truth:
            hit1 += 1
        if truth in guesses:
            hit5 += 1
        elif len(fails) < 8:
            fails.append((truth, guesses))

    total = len(samples)
    return hit1 / total, hit5 / total, fails


def main() -> None:
    """主流程：加载模型 -> 分别自检两个任务 -> 打印结果。"""
    args = parse_args()
    api = Api()

    for task in ("latin", "chinese"):
        acc1, acc5, fails = check(api, task, args.n, args.seed)
        print(f"[{task}] 抽样 {args.n} 张：top1 {acc1:.2%}    top5 {acc5:.2%}")
        for truth, guesses in fails:
            print(f"    真值 {truth!r} -> 猜成 {guesses}")
        print()


if __name__ == "__main__":
    main()
