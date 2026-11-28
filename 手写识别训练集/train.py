# -*- coding: utf-8 -*-
"""
train.py —— 训练手写识别模型

用法：
    python train.py --task latin    --epochs 8
    python train.py --task chinese  --epochs 6

--task latin   ：数字 0-9 + 大写 A-Z + 小写 a-z（62 类）
--task chinese ：常用汉字（类别数由 prepare_data.py 决定）

训练完成后会生成：
    models/<task>_cnn.pt          最优模型（含类别表）
    models/<task>_history.json    每一轮的损失与准确率（可用来画曲线）
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import (CharCNN, CharNet, evaluate, load_classes, make_loader,
                    seed_everything, train_one_epoch)

# 本文件所在目录 = 项目根目录（Desktop/手写识别训练集）
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
MODELS = ROOT / "models"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="训练手写识别模型")
    p.add_argument("--task", choices=["latin", "chinese"], required=True,
                   help="latin=数字+字母，chinese=汉字")
    p.add_argument("--epochs", type=int, default=8, help="训练轮数")
    p.add_argument("--batch-size", type=int, default=128, help="批大小")
    p.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--width", type=int, default=32,
                   help="第一层卷积通道数，越大模型越强也越慢（默认 32）")
    p.add_argument("--no-pin", action="store_true",
                   help="关掉 DataLoader 锁页内存：内存紧张的机器（同时开游戏/大程序）"
                        "用它换稳定，代价是每个 batch 拷贝稍慢")
    p.add_argument("--tag", default="",
                   help="模型文件名后缀：加 --tag b 会存成 <task>_cnn_b.pt，"
                        "用于训练“第二个模型”给集成/自优化用，不覆盖主模型")
    p.add_argument("--resume", action="store_true",
                   help="从 models/<task><tag>_last.pt 断点续训；--epochs 必须和最初一致")
    p.add_argument("--data-dir", default=None,
                   help="替换数据集目录（默认 dataset/<task>）。用于在扩充数据上"
                        "训练对比模型，例如 --data-dir dataset/chinese_plus")
    p.add_argument("--no-val", action="store_true",
                   help="忽略 dataset/<task>/val_*.npy，退回用测试集选最优轮次"
                        "（仅在需要复现历史数字时用；正常训练别加）")
    p.add_argument("--arch", choices=["cnn", "res"], default="cnn",
                   help="cnn=原来的 CharCNN（4 直筒卷积块）；res=CharNet 残差网络（更强）")
    p.add_argument("--elastic", type=float, default=0.0,
                   help="弹性形变增强幅度，推荐 0.10；0 表示关闭")
    p.add_argument("--clip", type=float, default=0.0,
                   help="梯度裁剪阈值，0 表示关闭；残差网建议 5.0")
    p.add_argument("--workers", type=int, default=4,
                   help="DataLoader 进程数，加速数据读取（Windows 上别超过 8）")
    p.add_argument("--aux-weight", type=float, default=0.0,
                   help="超类辅助损失权重，推荐 0.3（仅 --arch res 生效，"
                        "只对 latin 有意义：数字 0-9 + 字母 A-Z 共 36 个超类）")
    return p.parse_args()


def main() -> None:
    """训练主流程：准备数据 -> 建模型 -> 逐轮训练评估 -> 保存最优模型。"""
    args = parse_args()
    seed_everything(args.seed)

    # CPU 训练时把线程数拉满，否则默认只用一半核心
    torch.set_num_threads(max(1, (os.cpu_count() or 8)))

    # --data-dir 用于“扩充数据对比实验”：不动默认数据集，也能训练新模型
    task_dir = Path(args.data_dir) if args.data_dir else DATASET / args.task
    if not (task_dir / "classes.json").exists():
        raise SystemExit(f"找不到 {task_dir}\\classes.json，请先运行 prepare_data.py")

    classes = load_classes(task_dir)
    # --tag 让同一个任务可以保留多个模型（主模型 + 集成用的第二个模型）
    suffix = f"_{args.tag}" if args.tag else ""
    print(f"任务：{args.task}    类别数：{len(classes)}"
          + (f"    标签：{args.tag}" if args.tag else ""))

    # 自动选设备：有 CUDA 用显卡，否则用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备：{device}")

    # 训练集开数据增强，测试集不开
    # --no-pin：内存紧张时关掉锁页内存，避免把不可换出的物理内存占满
    pin = not args.no_pin

    # 独立验证集：若 dataset/<task>/ 里有 val_*.npy，就用它挑最优轮次，
    # 并把对应的样本从训练集里挖掉（否则验证样本会泄进训练，验证分虚高）。
    # 没有验证集时退回旧行为（用测试集选），会显式警告——那是模型选择泄漏。
    val_img = task_dir / "val_images.npy"
    val_lab = task_dir / "val_labels.npy"
    val_idx = task_dir / "val_index.npy"
    has_val = val_img.exists() and val_lab.exists()
    use_val = has_val and not args.no_val

    train_indices = None
    if use_val and val_idx.exists():
        held = np.load(val_idx)
        n_train_all = len(np.load(task_dir / "train_labels.npy", mmap_mode="r"))
        mask = np.ones(n_train_all, dtype=bool)
        mask[held] = False
        train_indices = np.flatnonzero(mask)
        print(f"验证集：{len(held)} 张（已从训练集排除），训练只剩 {len(train_indices)} 张")
    elif use_val:
        print("验证集：val_images/val_labels 存在但缺 val_index.npy，"
              "无法从训练集排除，为避免泄露，改回用测试集选模型")
        use_val = False

    if not use_val:
        # 没有验证集时不再"静默改用测试集"——那会把模型选择泄漏带回来，
        # 报告里的测试成绩就不可信了。直接报错，让人先去切验证集。
        raise SystemExit(
            "找不到独立验证集（dataset/<task>/val_*.npy）。\n"
            "  用测试集挑最优轮次会造成模型选择泄漏，训练结果不可信，因此这里直接停止。\n"
            "  请先运行：\n"
            f"      python tools/make_val_split.py --task {args.task} --ratio 0.03\n"
            "  确实需要复现历史数字（旧版用测试集选轮次）时，显式加 --no-val。")

    train_loader = make_loader(task_dir, "train", args.batch_size,
                               num_workers=args.workers,
                               pin_memory=pin, indices=train_indices)
    test_loader = make_loader(task_dir, "test", args.batch_size,
                              num_workers=args.workers, pin_memory=pin)
    val_loader = (make_loader(task_dir, "val", args.batch_size,
                              num_workers=args.workers, pin_memory=pin)
                  if use_val else None)
    # 输入边长从数据本身读，而不是写死：换了 48x48 数据集后，
    # 模型文件里记错尺寸会让识别端用错误的缩放，准确率凭空掉一截
    input_size = int(train_loader.dataset.images.shape[1])
    print(f"训练样本：{len(train_loader.dataset)}    测试样本：{len(test_loader.dataset)}"
          f"    输入尺寸：{input_size}x{input_size}")

    # 断点续训：先把上次的完整状态读出来，宽度以检查点里的为准，
    # 否则续训时会悄悄换成一个结构不同的网络，权重根本加载不进去。
    MODELS.mkdir(exist_ok=True)
    last_path = MODELS / f"{args.task}{suffix}_last.pt"
    resume_ck = None
    width = args.width
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"找不到 {last_path}，无法续训")
        resume_ck = torch.load(last_path, map_location="cpu", weights_only=True)
        width = int(resume_ck.get("width", width))
        if int(resume_ck.get("total_epochs", args.epochs)) != args.epochs:
            raise SystemExit(
                f"断点记录的总轮数是 {resume_ck.get('total_epochs')}，"
                f"和 --epochs {args.epochs} 不一致；余弦学习率依赖总轮数，必须保持一致")

    # 超类辅助头：把 62 类映射回 36 个"大小写无关"的超类
    # （数字 0-9 + 字母 A-Z）。汉字任务没有大小写概念，不启用。
    super_map = None
    n_super = 0
    if args.arch == "res" and args.aux_weight > 0 and args.task == "latin":
        supers = []
        for c in classes:
            # 字母统一到大写；数字和符号保持自身
            supers.append(c.upper() if c.isalpha() else c)
        uniq = sorted(set(supers))
        s_index = {s: i for i, s in enumerate(uniq)}
        super_map = torch.tensor([s_index[s] for s in supers], dtype=torch.long)
        n_super = len(uniq)
        print(f"超类辅助头：{len(classes)} 类 -> {n_super} 个超类，"
              f"辅助损失权重 {args.aux_weight}")
    elif args.aux_weight > 0:
        print("提示：超类辅助损失只对 --arch res + --task latin 生效，已忽略")

    if args.arch == "res":
        model = CharNet(len(classes), width=width, n_super=n_super).to(device)
        print(f"网络：CharNet 残差网（width {width}，"
              f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M 参数）")
    else:
        model = CharCNN(len(classes), width=width).to(device)

    # 标签平滑 0.05：缓解“过于自信”，泛化更好
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # 余弦退火：学习率从 lr 平滑降到接近 0
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    history = []
    start_epoch = 1

    # 真正恢复状态：网络权重、优化器动量、学习率进度、历史记录都要接着上次的
    if resume_ck is not None:
        if resume_ck["classes"] != classes:
            raise SystemExit("断点的类别表和当前 dataset/*/classes.json 不一致，无法续训")
        if int(resume_ck.get("input_size", 0)) != input_size:
            raise SystemExit("断点的输入尺寸和当前数据集不一致，无法续训")
        model.load_state_dict(resume_ck["state_dict"])
        optimizer.load_state_dict(resume_ck["optimizer"])
        scheduler.load_state_dict(resume_ck["scheduler"])
        best_acc = float(resume_ck.get("best_acc", 0.0))
        history = list(resume_ck.get("history", []))
        start_epoch = int(resume_ck["epoch"]) + 1
        print(f"断点续训：已完成 {resume_ck['epoch']}/{args.epochs} 轮，"
              f"最佳 {best_acc:.4f}，从第 {start_epoch} 轮继续")

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer,
                                                criterion, device, augment=True,
                                                elastic=args.elastic,
                                                aux_weight=args.aux_weight,
                                                super_map=super_map,
                                                clip=args.clip)
        # 选模型看验证集；测试集只报告、不参与挑模型（否则就是拿考卷挑模型）
        if val_loader is not None:
            sel_acc, sel_top5 = evaluate(model, val_loader, device)
            sel_name = "验证"
        else:
            sel_acc, sel_top5 = evaluate(model, test_loader, device)
            sel_name = "测试(泄露)"
        test_acc, test_top5 = evaluate(model, test_loader, device)
        scheduler.step()
        cost = time.time() - start

        print(f"第 {epoch:2d}/{args.epochs} 轮 | 训练损失 {train_loss:.4f} | "
              f"训练准确率 {train_acc:.4f} | {sel_name} top1 {sel_acc:.4f} | "
              f"验证 top5 {sel_top5:.4f} | 测试 top1 {test_acc:.4f} | "
              f"用时 {cost:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "select_acc": round(sel_acc, 6),
            "select_source": "val" if val_loader is not None else "test",
            "test_acc": round(test_acc, 6),
            "test_top5": round(test_top5, 6),
            "seconds": round(cost, 2),
        })

        # 只保存「验证集」准确率最高的那一版（给软件用）
        if sel_acc > best_acc:
            best_acc = sel_acc
            torch.save({
                "state_dict": model.state_dict(),
                "classes": classes,
                "input_size": input_size,
                "width": width,
                "arch": args.arch,
                "n_super": n_super,
                "task": args.task,
                "select_acc": sel_acc,
                "select_source": "val" if val_loader is not None else "test",
                "test_acc": test_acc,
                "test_top5": test_top5,
            }, MODELS / f"{args.task}_cnn{suffix}.pt")
            print(f"   -> 新纪录，已保存 models/{args.task}_cnn{suffix}.pt")

        # 每轮都落盘一次完整状态，进程被系统杀掉也能从下一轮接着跑。
        # 这里保存的是「当前轮」而不是「最佳轮」，续训才能沿着原来的学习率轨迹走。
        torch.save({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "classes": classes,
            "input_size": input_size,
            "width": width,
            "arch": args.arch,
            "n_super": n_super,
            "task": args.task,
            "epoch": epoch,
            "total_epochs": args.epochs,
            "best_acc": best_acc,
            "history": history,
        }, last_path)
        # 历史也每轮写一次：被中断时至少能看到已经跑到哪、准确率怎么变的
        (MODELS / f"{args.task}_history{suffix}.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    # 正常跑完就删掉断点，避免下次 --resume 从一个“已经结束”的轮次继续
    last_path.unlink(missing_ok=True)
    print(f"\n完成。最佳{'验证' if val_loader is not None else '测试'}准确率 "
          f"{best_acc:.4f}，模型在 models/{args.task}_cnn{suffix}.pt")


if __name__ == "__main__":
    main()
