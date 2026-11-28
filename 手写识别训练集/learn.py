# -*- coding: utf-8 -*-
"""
learn.py —— 用用户改过的字做增量学习（让模型越用越准）

思路：
    软件里认错一个字，用户可以点它改成正确的字。
    改过的这张图会被存到 userdata/corrections/<任务>/<正确的字>/ 下面。
    这里把这些“带答案的新样本”和原来训练集里的一小部分老样本混在一起，
    用很小的学习率再训几轮，模型就记住了这个人的写法。

为什么要混老样本（replay）？
    只拿几十张新样本接着训，模型会把之前学的全忘掉
    （这叫灾难性遗忘）。掺一部分老数据能让它“既学新的、又不忘旧的”。

为什么要做验收（accept/reject）？
    增量学习很容易把整体准确率训坏。所以训完必须在原来的测试集上复测，
    只要准确率掉超过 0.3 个百分点就丢弃这次结果，保留旧模型。

用法：
    python learn.py --task chinese            # 用收集到的改字样本微调
    python learn.py --task chinese --epochs 5
"""

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import (build_model, evaluate, make_loader, seed_everything,
                    train_one_epoch)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
MODELS = ROOT / "models"
CORRECTIONS = ROOT / "userdata" / "corrections"

# 微调时允许的整体准确率下降幅度（超过就拒绝这次学习）
MAX_DROP = 0.003


def safe_name(label: str) -> str:
    """把类别名变成能当文件夹名的字符串（汉字/字母都能用，特殊符号替换掉）。"""
    bad = '\\/:*?"<>|\x00-\x1f'
    out = "".join("_" if c in bad else c for c in label)
    return out or "blank"


def label_allowed(task: str, label: str) -> tuple[bool, str]:
    """
    检查一个改正标签是否可以存进指定任务。

    为什么需要这道闸？
        2026-11-28 实测踩坑：用户在「数字·字母」任务里保存了汉字标签
        （丁、骏、飞），增量学习把它们追加成第 63、64 个类别，
        导致 latin_cnn.pt 从 62 类变成 64 类。
        后果是集成成员类别表不一致 —— eval_latin.py 直接报
        「类别表不一致，无法平均概率」，app.py 也会静默跳过对比模型，
        89.57% 的集成效果直接失效。
        这和文档 05 记录的「2026-11-19 被误标样本改成 63 类」是同一个坑。

    规则：
        latin   —— 只接受单个 ASCII 数字或字母（0-9 / A-Z / a-z）。
                   拉丁模型的类别表固定 62 类，一旦追加新类就会破坏集成。
        chinese —— 接受单个汉字，或模型已有的 3755 个类别里的任意一个
                   （其中包含 171 个 ASCII/符号类，那是 CASIA 数据自带的）。

    参数:
        task:  latin / chinese
        label: 用户填写的正确标签
    返回:
        (是否允许, 拒绝理由)
    """
    if not label:
        return False, "标签为空"
    if len(label) != 1:
        return False, f"标签必须是单个字符，当前是 {len(label)} 个：{label!r}"

    if task == "latin":
        if label.isascii() and label.isalnum():
            return True, ""
        return False, (f"「{label}」不是数字或字母，不能存进「数字·字母」任务。"
                       f"如果它是汉字，请在「汉字」任务里改正——"
                       f"往拉丁模型里加汉字会让它的类别数从 62 变多，集成会失效。")

    if task == "chinese":
        o = ord(label)
        is_cjk = (0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
                  or 0xF900 <= o <= 0xFAFF)
        if is_cjk or label.isascii():
            return True, ""
        return False, f"「{label}」不是汉字也不是 ASCII 字符，汉字模型不认识"

    return False, f"未知任务 {task}"


def save_correction(task: str, label: str, image: np.ndarray) -> None:
    """
    保存一张“用户改过的字”到磁盘。

    参数:
        task:  latin / chinese
        label: 正确的字
        image: (S, S) uint8，已经是预处理过的“黑底白字”，可以直接当训练样本用

    文件夹名做了安全替换，所以同目录下还会写一份 _label.txt 记原始字符，
    读取时以它为准（否则像 '/' 这种字符还原不回来）。
    """
    folder = CORRECTIONS / task / safe_name(label)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_label.txt").write_text(label, encoding="utf-8")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    np.save(folder / f"{stamp}.npy", image)


def count_corrections(task: str) -> int:
    """
    统计某个任务已经收集了多少张**可用**的改字样本。

    为什么要做校验，而不是直接数 .npy 个数：
        这个数字被用来判断「攒够几个字可以自动开训」。如果目录里混进了
        0 字节文件、形状不对的数组、或者写坏的文件，直接数个数会让门槛
        提前触发，然后在 fine_tune 里炸掉。所以这里逐张检查：
            - 能被 np.load 读出来
            - 是二维 (S, S) 数组
            - 边长一致（同一任务的预处理尺寸相同）
        任何一项不通过就跳过并计数，最后汇总打印一次。
    """
    folder = CORRECTIONS / task
    if not folder.exists():
        return 0

    good = 0
    bad = 0
    side = None
    for p in folder.rglob("*.npy"):
        try:
            arr = np.load(p, mmap_mode="r")
            if arr.ndim != 2 or arr.size == 0:
                bad += 1
                continue
            if side is None:
                side = arr.shape[0]
            if arr.shape[0] != side or arr.shape[1] != side:
                bad += 1
                continue
            good += 1
        except Exception:
            bad += 1

    if bad:
        print(f"[改正样本] {task}: {good} 张可用，{bad} 张损坏已跳过", flush=True)
    return good


def folder_label(folder: Path) -> str:
    """读回某个改正样本目录对应的真实字符（优先用 _label.txt）。"""
    meta = folder / "_label.txt"
    if meta.exists():
        return meta.read_text(encoding="utf-8")
    return folder.name


def correction_label_counts(task: str) -> list:
    """
    按类别统计已收集的样本，训练模块用来展示“每个字攒了几张”。

    参数:
        task: latin / chinese
    返回:
        [{"label": "3", "count": 5}, ...]，数量多的在前；没有样本时返回空列表
    """
    folder = CORRECTIONS / task
    if not folder.exists():
        return []
    counts = {}
    for path in folder.rglob("*.npy"):
        label = folder_label(path.parent)
        counts[label] = counts.get(label, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"label": label, "count": count} for label, count in ordered]


def load_corrections(task: str, classes: list, min_new_class: int = 5) -> tuple:
    """
    读回所有改字样本。模型没见过的字会就地追加成新类别（通用识别的关键）。

    新类别有最小样本量要求：
        1~2 张图训一个全新的输出类，模型基本学不会，
        却会因为这个类分走一部分概率、把原来认对的字带偏。
        所以新类别至少要有 min_new_class 张样本才参与训练；
        不够的先留在磁盘上，下次攒够了自动生效。
        已经在类别表里的字不受此限制（它是“纠正”而非“新增”，1 张就有意义）。

    参数:
        task:          latin / chinese
        classes:       类别表（会被就地修改：遇到新字就 append）
        min_new_class: 新类别所需最少样本数
    返回:
        (图片数组 (N,S,S) uint8, 标签数组 (N,) int64)
    """
    folder = CORRECTIONS / task
    if not folder.exists():
        return np.zeros((0, 48, 48), dtype=np.uint8), np.zeros((0,), dtype=np.int64)

    # 第一遍：按标签分组并计数，决定哪些新标签够格参与训练
    groups: dict[str, list[Path]] = {}
    for path in sorted(folder.rglob("*.npy")):
        groups.setdefault(folder_label(path.parent), []).append(path)

    index = {c: i for i, c in enumerate(classes)}
    skipped = []
    images, labels = [], []
    for label, paths in groups.items():
        if label not in index and len(paths) < min_new_class:
            skipped.append((label, len(paths)))
            continue
        if label not in index:
            # 模型原本不认识这个字：现场给它加一个输出类别，
            # 这样“认不出的字”改几次之后就能被认出来了
            index[label] = len(classes)
            classes.append(label)
        for path in paths:
            try:
                arr = np.load(path)
            except Exception:
                continue
            if arr.ndim != 2 or arr.size == 0:
                continue
            images.append(arr)
            labels.append(index[label])

    if skipped:
        detail = "、".join(f"「{l}」{n}张" for l, n in skipped[:5])
        print(f"[改正样本] {len(skipped)} 个新字符样本不足 {min_new_class} 张，"
              f"本次不参与训练：{detail}", flush=True)

    if not images:
        return np.zeros((0, 48, 48), dtype=np.uint8), np.zeros((0,), dtype=np.int64)
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def expand_head(state_dict: dict, num_classes: int) -> dict:
    """
    把旧的分类头“加几行”，适配扩容后的类别数。

    参数:
        state_dict:  旧模型参数
        num_classes: 现在的类别总数（比旧的多就是扩容了）
    返回:
        可以直接 load_state_dict 的新参数字典
    """
    weight = state_dict["classifier.1.weight"]
    bias = state_dict["classifier.1.bias"]
    old_n = weight.shape[0]
    if old_n >= num_classes:
        return state_dict

    # 新类别的权重用小随机数初始化：既能被学到，又不会一上来就抢走别的类的票
    extra_w = torch.randn(num_classes - old_n, weight.shape[1]) * 0.02
    extra_b = torch.zeros(num_classes - old_n)
    out = dict(state_dict)
    out["classifier.1.weight"] = torch.cat([weight, extra_w], dim=0)
    out["classifier.1.bias"] = torch.cat([bias, extra_b], dim=0)
    return out


class MixDataset(torch.utils.data.Dataset):
    """
    “老样本 + 新改字”混合数据集。

    新样本会被重复若干次，让它在每个 batch 里占到一定比例，
    否则几十张新样本混进四万张老样本里，几乎学不到东西。
    """

    def __init__(self, base_images, base_labels, new_images, new_labels, repeat: int):
        """
        参数:
            base_images/new: 老样本
            new_images/new_labels: 用户改过的字
            repeat: 每张新样本重复几次
        """
        self.base_images, self.base_labels = base_images, base_labels
        self.new_images, self.new_labels = new_images, new_labels
        self.repeat = repeat
        self.total = len(base_labels) + len(new_labels) * repeat

    def __len__(self) -> int:
        """样本总数（含重复的新样本）。"""
        return self.total

    def __getitem__(self, index: int):
        """取样本：前半段是老样本，后半段循环取新样本。"""
        if index < len(self.base_labels):
            img, lab = self.base_images[index], self.base_labels[index]
        else:
            k = (index - len(self.base_labels)) % max(1, len(self.new_labels))
            img, lab = self.new_images[k], self.new_labels[k]
        tensor = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)
        return tensor, int(lab)


def _accept_loader(task_dir: Path, device):
    """
    构造「验收」用的数据加载器——只用于判断这次微调收不收，绝不能是测试集。

    优先级：
        1. dataset/<task>/val_*.npy（make_val_split.py 生成的独立验证集）
        2. 没有验证集时，取训练集最后 3000 张当留出段
    两者都与测试集无关，所以报告里的测试集成绩仍然干净。

    参数:
        task_dir: dataset/<task>
        device:   仅用于决定要不要锁页内存
    返回:
        (DataLoader, 说明文字)
    """
    if (task_dir / "val_images.npy").exists() and (task_dir / "val_labels.npy").exists():
        return (make_loader(task_dir, "val", 512,
                            pin_memory=device.type == "cuda"),
                "验证集")

    n = len(np.load(task_dir / "train_labels.npy", mmap_mode="r"))
    idx = np.arange(max(0, n - 3000), n)
    print("  [提示] 没有 val_*.npy，验收改用训练集留出段；"
          "运行 tools/make_val_split.py 可以更准确", flush=True)
    return (make_loader(task_dir, "train", 512,
                        pin_memory=device.type == "cuda", indices=idx),
            "训练集留出段")


def fine_tune(task: str, epochs: int = 3, lr: float = 3e-4,
              replay: int = 40000, seed: int = 7) -> dict:
    """
    用收集到的改字样本微调模型。

    参数:
        task:    latin / chinese
        epochs:  微调轮数
        lr:      学习率（一定要小，否则会把原模型学坏）
        replay:  从原训练集里抽多少张老样本一起训
        seed:    随机种子
    返回:
        {"ok": bool, "message": str, "test_acc": float, ...}
    """
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = MODELS / f"{task}_cnn.pt"
    if not ckpt_path.exists():
        return {"ok": False, "message": f"找不到 {ckpt_path.name}，请先训练模型"}

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    classes = list(ckpt["classes"])
    size = int(ckpt.get("input_size", 48))
    width = int(ckpt.get("width", 32))
    old_acc = float(ckpt.get("test_acc", 0.0))

    # 注意：load_corrections 可能会往 classes 里追加新字符（模型没见过、用户改出来的）
    new_images, new_labels = load_corrections(task, classes)
    if len(new_labels) == 0:
        return {"ok": False, "message": "还没有可用的改字样本"}

    # ---- 老样本回放：随机抽一部分，保证别把原来的本事忘光 ----
    task_dir = DATASET / task
    base_imgs = np.load(task_dir / "train_images.npy", mmap_mode="r")
    base_labs = np.load(task_dir / "train_labels.npy")
    rng = np.random.default_rng(seed)
    take = min(replay, len(base_labs))
    picked = rng.choice(len(base_labs), size=take, replace=False)
    replay_imgs = np.asarray(base_imgs[picked])
    replay_labs = np.asarray(base_labs[picked]).astype(np.int64)

    # 新样本重复到我占 8% 左右
    repeat = max(1, int(take * 0.08 / max(1, len(new_labels))))
    repeat = min(repeat, 300)

    dataset = MixDataset(replay_imgs, replay_labs, new_images, new_labels, repeat)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True,
                                         num_workers=0, pin_memory=device.type == "cuda")

    # 验收用独立验证集，绝不能用测试集。
    # 为什么：每次用户改几个字就会触发一次微调，如果拿测试集来判定"收不收这次学习"，
    # 就等于用考卷做模型选择——报告里的 89.57% / 98.42% 就不再是严格独立的测试结果。
    # 这和 train.py 里修过的模型选择泄漏是同一类问题（见文档 06）。
    # 验证集由 make_val_split.py 生成；没有它就退回训练集的一段尾巴，仍然不碰测试集。
    accept_loader, accept_name = _accept_loader(task_dir, device)

    model = build_model(len(classes),
                        width=width,
                        arch=str(ckpt.get("arch", "cnn")),
                        n_super=int(ckpt.get("n_super", 0))).to(device)
    model.load_state_dict(expand_head(ckpt["state_dict"], len(classes)))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss, acc = train_one_epoch(model, loader, optimizer, criterion, device,
                                    augment=True, strength=0.6)
        scheduler.step()
        print(f"  微调第 {epoch}/{epochs} 轮 | 损失 {loss:.4f} | 准确率 {acc:.4f} | "
              f"{time.time() - t0:.1f}s", flush=True)

    test_acc, test_top5 = evaluate(model, accept_loader, device)
    print(f"  微调后在{accept_name}上：top1 {test_acc:.4f}（原模型 {old_acc:.4f}）", flush=True)

    # ---- 验收：掉太多就不要了 ----
    if test_acc < old_acc - MAX_DROP:
        return {"ok": False, "test_acc": test_acc, "old_acc": old_acc,
                "accept_on": accept_name,
                "message": f"这次学习会让{accept_name}准确率从 {old_acc:.2%} 掉到 {test_acc:.2%}，已丢弃。"
                           f"多改几个字再试一次会稳一些。"}

    # 备份旧模型，再存新的
    shutil.copy2(ckpt_path, MODELS / f"{task}_cnn.prev.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "input_size": size,
        "width": width,
        "task": task,
        "test_acc": test_acc,
        "test_top5": test_top5,
        "corrections": int(len(new_labels)),
        "learned_at": datetime.now().isoformat(timespec="seconds"),
    }, ckpt_path)

    return {"ok": True, "test_acc": test_acc, "old_acc": old_acc,
            "message": f"学习完成：用了 {len(new_labels)} 个改正样本，"
                       f"整体准确率 {old_acc:.2%} → {test_acc:.2%}"}


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="用改字样本微调模型")
    p.add_argument("--task", choices=["latin", "chinese"], required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--replay", type=int, default=40000)
    return p.parse_args()


def main() -> None:
    """命令行入口：打印每个任务的改字样本数并执行微调。"""
    args = parse_args()
    print(f"[{args.task}] 已收集 {count_corrections(args.task)} 个改字样本")
    result = fine_tune(args.task, args.epochs, args.lr, args.replay)
    print(result["message"])


if __name__ == "__main__":
    main()
