# -*- coding: utf-8 -*-
"""
selfopt.py —— 软件内部的自优化

软件启动后（以及每次增量学习前后）会在后台拿一小段**独立验证集**，
比较「单个模型」和「各种权重组合」的准确率，自动决定：

    1. 用哪几个模型；
    2. 每个模型的概率占多大权重。

验证样本从哪来（2026-11-19 修正）：
    优先用 dataset/<task>/val_*.npy —— 从训练集按类分层切出、训练时会被
    排除掉的那部分，和测试集完全无关。
    没有独立验证集时才退回从测试集抽样，并在日志里打警告：
    那等于"拿考卷调参"，属于口径缺陷，只能用于复现历史结果。

为什么需要它？
    全量数据训练的主模型和封顶 8000 的对比模型各有长短，
    固定 50/50 平均不一定是最优的；而且模型重新训练后，
    最优权重会变。与其把权重写死在代码里，不如让软件自己用数据挑。

怎么防止“挑过头”？
    验证集只有几千张，扫太多组合容易把噪声当成提升。所以：
      * 权重只按 0.1 的步长搜索（组合数很少）；
      * 把验证集分成两半，要求两半都不能比默认方案差；
      * 平均准确率至少提升 0.05 个百分点；
      * 还要通过 McNemar 配对检验（按 Bonferroni 校正到 z≥2.6），
        确认“变对的样本显著多于变错的”才采用新权重；
      * 分数相同时选权重更均匀（熵更大）的组合，避免偏科。
    换句话说：没有足够证据时，宁可按默认的 50/50，也不瞎调。

配置文件：models/<task>_selfopt.json，记录成员、权重、验证准确率和文件时间戳。
模型文件没变时直接复用上次结果，不重复扫描。
"""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from common import predict_probs_batch

# 自优化算法的版本号。算法一改，旧配置文件就作废，避免沿用按老规则算出的权重。
ALGO_VERSION = 2

# 每个任务用多少张验证图。数字·字母样本多，用 6000；
# 汉字独立验证集只有 7510 张，1500 张足够比较权重，又不至于让启动变慢。
VAL_SIZE = {"latin": 6000, "chinese": 1500}
# 纯 CPU 推理慢一个数量级，验证集减半，避免启动时后台跑太久
CPU_VAL_SIZE = {"latin": 2000, "chinese": 800}
# 抽样随机种子：固定下来，保证每次自优化看到的是同一批图，结果可复现
SEED = 2027
# 权重搜索步长（0.1 表示 0.0/0.1/.../1.0）
STEP = 0.1
# 平均准确率至少多 0.05 个百分点，才有资格进入显著性检验
MIN_GAIN = 0.0005
# 验证集分成两半做交叉检查；任一半掉超过 0.1 个百分点就否决
MAX_HALF_DROP = 0.001
# McNemar 检验的单侧 z 门槛。一次要比较 11 种权重，按 Bonferroni 校正，
# z≈2.6 约等于单次 p<0.005；只有提升统计显著才改权重，防止把噪声当优化。
Z_MIN = 2.6


def config_path(models_dir: Path, task: str) -> Path:
    """返回某个任务的自优化配置文件路径。"""
    return Path(models_dir) / f"{task}_selfopt.json"


def load_weights(path: Path, model_names: list):
    """
    读取上次的自优化权重。

    参数:
        path:        配置文件路径
        model_names: 本次实际加载的模型文件列表
    返回:
        权重列表；文件不存在、成员对不上或数据非法时返回 None
    """
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        if cfg.get("algo") != ALGO_VERSION:
            return None
        weights = [float(w) for w in cfg["weights"]]
        if cfg.get("members") != list(model_names) or len(weights) != len(model_names):
            return None
        if not all(w >= 0 for w in weights) or sum(weights) <= 0:
            return None
        total = sum(weights)
        return [w / total for w in weights]
    except Exception:
        return None


def file_stamps(paths: list) -> dict:
    """记录模型文件的修改时间和大小，用来判断“模型有没有换过”。"""
    stamps = {}
    for path in paths:
        try:
            stat = Path(path).stat()
            stamps[Path(path).name] = [int(stat.st_mtime_ns), int(stat.st_size)]
        except OSError:
            stamps[Path(path).name] = [0, 0]
    return stamps


def is_fresh(path: Path, model_names: list, model_paths: list) -> bool:
    """
    判断能不能直接复用上次的自优化结果。

    条件：配置里的成员一致，并且每个模型文件的 mtime/大小都没变。
    模型重新训练或增量学习后 mtime 会变，就会自动重新扫描。
    """
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return (cfg.get("algo") == ALGO_VERSION
                and cfg.get("members") == list(model_names)
                and cfg.get("stamps") == file_stamps(model_paths))
    except Exception:
        return False


def load_validation(task_dir: Path, n: int, seed: int = SEED):
    """
    取一小段验证样本来比较模型组合。

    优先用独立验证集 dataset/<task>/val_*.npy（从训练集分层切出，和测试集完全无关）；
    没有独立验证集时才退回从测试集里抽（会在调用方打警告），
    因为那属于「用测试集调参」，是口径上的已知缺陷。

    参数:
        task_dir: dataset/<task> 目录
        n:        用多少张；超过验证集大小时用全部
        seed:     随机种子（只在退回测试集抽样时用到）
    返回:
        (图片数组的 mmap, 抽样下标数组, 标签数组)
    """
    task_dir = Path(task_dir)
    val_img = task_dir / "val_images.npy"
    val_lab = task_dir / "val_labels.npy"
    if val_img.exists() and val_lab.exists():
        images = np.load(val_img, mmap_mode="r")
        labels = np.load(val_lab)
        count = min(int(n), len(labels))
        # 固定取前 count 张即可：验证集本身已是随机分层抽样过的
        picked = np.arange(count, dtype=np.int64)
        return images, picked, labels[picked], "val"

    images = np.load(task_dir / "test_images.npy", mmap_mode="r")
    labels = np.load(task_dir / "test_labels.npy")
    rng = np.random.default_rng(seed)
    count = min(int(n), len(labels))
    picked = np.sort(rng.choice(len(labels), count, replace=False))
    return images, picked, labels[picked], "test"


@torch.no_grad()
def collect_probs(models: list, device, images, picked, labels,
                  tta: bool = True, batch_size: int = 256) -> np.ndarray:
    """
    让每个模型都对验证样本推理一遍，返回 (模型数, 样本数, 类别数) 的概率。

    概率只算一次，后面所有权重组合都在这份概率上做加权，
    所以扫描 11 种权重几乎不花时间。
    """
    all_probs = []
    for net in models:
        chunks = []
        for start in range(0, len(picked), batch_size):
            idx = picked[start:start + batch_size]
            part = np.asarray(images[idx], dtype=np.float32) / 255.0
            tensor = torch.from_numpy(part).unsqueeze(1).to(device)
            chunks.append(predict_probs_batch(net, tensor, tta=tta).cpu().numpy())
        all_probs.append(np.concatenate(chunks, axis=0))
    return np.stack(all_probs, axis=0)


def weight_candidates(count: int, step: float = STEP) -> list:
    """
    生成所有权重组合（每个权重是 step 的整数倍，加起来等于 1）。

    参数:
        count: 模型个数
        step:  权重步长
    返回:
        形如 [[0.5, 0.5], [0.6, 0.4], ...] 的列表
    """
    units = int(round(1.0 / step))
    out = []

    def walk(prefix, left, slots):
        """递归枚举把 left 份权重分给 slots 个模型的所有分法。"""
        if slots == 1:
            out.append(prefix + [left])
            return
        for k in range(left + 1):
            walk(prefix + [k], left - k, slots - 1)

    walk([], units, count)
    return [[k / units for k in combo] for combo in out]


def _entropy(weights) -> float:
    """权重的熵：越均匀越大，用来在分数相同时优先选“不偏科”的组合。"""
    w = np.asarray(weights, dtype=np.float64)
    w = w[w > 0]
    return float(-(w * np.log(w)).sum())


def _mix(probs: np.ndarray, weights) -> np.ndarray:
    """按权重把各模型的概率加起来，返回 (样本数, 类别数)。"""
    return np.tensordot(np.asarray(weights, dtype=np.float32), probs, axes=(0, 0))


def _accuracy(probs, labels, weights) -> float:
    """在验证样本上算某个权重组合的 top-1 准确率。"""
    return float((_mix(probs, weights).argmax(axis=1) == labels).mean())


def choose_weights(probs: np.ndarray, labels: np.ndarray, base_weights: list,
                   allow_single: bool = True) -> dict:
    """
    在所有候选权重里挑一个，返回结果说明。

    参数:
        probs:        (M, N, C) 每个模型对验证样本的概率
        labels:       验证样本的真实类别下标
        base_weights: 当前使用的权重（默认方案）
        allow_single: 是否允许把某些模型权重压到 0（只用单个模型）
    返回:
        {"weights": [...], "val_acc": ..., "base_acc": ...,
         "singles": [...], "changed": bool}
    """
    model_count = probs.shape[0]
    n = len(labels)

    # 两半验证集：偶数下标为 A，奇数下标为 B。
    # 要求两半都不比默认方案差，避免“一半涨、一半跌”的噪声被当成提升。
    part_a = np.arange(0, n, 2)
    part_b = np.arange(1, n, 2)

    def acc_on(weights, subset):
        """在某一半验证集上算准确率。"""
        mix = _mix(probs[:, subset], weights)
        return float((mix.argmax(axis=1) == labels[subset]).mean())

    base_pred = _mix(probs, base_weights).argmax(axis=1)
    base_correct = base_pred == labels
    base_acc = float(base_correct.mean())
    base_a, base_b = acc_on(base_weights, part_a), acc_on(base_weights, part_b)

    best = None
    for weights in weight_candidates(model_count):
        if not allow_single and any(w <= 0 for w in weights):
            continue
        pred = _mix(probs, weights).argmax(axis=1)
        correct = pred == labels
        acc = float(correct.mean())
        if acc < base_acc + MIN_GAIN:
            continue

        # McNemar 配对检验：只看两种方案判断不一致的样本。
        # c = 新方案对、默认方案错；b = 默认方案对、新方案错。
        # z 越大说明“变对的多于变错的”越不可能是巧合。
        c = int((correct & ~base_correct).sum())
        b = int((base_correct & ~correct).sum())
        if c + b == 0:
            continue
        z = (c - b) / math.sqrt(c + b)
        if z < Z_MIN:
            continue

        acc_a, acc_b = acc_on(weights, part_a), acc_on(weights, part_b)
        if acc_a < base_a - MAX_HALF_DROP or acc_b < base_b - MAX_HALF_DROP:
            continue
        # 先按准确率（保留 4 位，避免 0.00001 的噪声决定胜负），再优先均匀权重
        key = (round(acc, 4), _entropy(weights))
        if best is None or key > best[0]:
            best = (key, weights, acc)

    if best is None:
        chosen, chosen_acc = list(base_weights), base_acc
    else:
        chosen, chosen_acc = best[1], best[2]

    singles = []
    for i in range(model_count):
        weights = [0.0] * model_count
        weights[i] = 1.0
        singles.append(_accuracy(probs, labels, weights))

    return {
        "weights": [round(w, 4) for w in chosen],
        "val_acc": round(chosen_acc, 6),
        "base_acc": round(base_acc, 6),
        "singles": [round(v, 6) for v in singles],
        "changed": any(abs(a - b) > 1e-9 for a, b in zip(chosen, base_weights)),
    }


@torch.no_grad()
def tune(model, task_dir: Path, task: str, tta: bool = True,
         n: int | None = None, seed: int = SEED) -> dict:
    """
    对一个任务的模型组合做一次自优化。

    参数:
        model:    需要带 models（网络列表）、model_names、weights、device 属性
        task_dir: dataset/<task> 目录
        task:     latin / chinese
        tta:      验证时是否开启测试时增强（和软件推理保持一致）
        n:        验证样本数，None 表示用 VAL_SIZE 里的默认值
        seed:     抽样种子
    返回:
        包含 weights、val_acc、base_acc、singles、样本数和耗时的字典
    """
    import time

    started = time.time()
    count = int(n or VAL_SIZE.get(task, 2000))
    if model.device.type == "cpu":
        # CPU 上光验证集就要跑十几秒，启动时别让后台任务拖太久
        count = min(count, CPU_VAL_SIZE.get(task, 800))
    images, picked, labels, source = load_validation(task_dir, count, seed)
    if source == "test":
        print("[自优化] 警告：没有独立验证集，仍在测试集上抽样调权重（口径缺陷）")

    # 只有一个模型时没有“融合”可调，直接返回它的准确率
    if len(model.models) == 1:
        probs = collect_probs(model.models, model.device, images, picked, labels, tta)
        acc = _accuracy(probs, labels, [1.0])
        return {
            "weights": [1.0], "val_acc": round(acc, 6), "base_acc": round(acc, 6),
            "singles": [round(acc, 6)], "changed": False, "val_source": source,
            "val_n": int(len(labels)), "seconds": round(time.time() - started, 2),
        }

    probs = collect_probs(model.models, model.device, images, picked, labels, tta)
    result = choose_weights(probs, labels, model.weights)
    result.update({
        "val_source": source,
        "val_n": int(len(labels)),
        "seconds": round(time.time() - started, 2),
    })
    return result


def save_result(path: Path, task: str, model_names: list, model_paths: list,
                base_weights: list, result: dict) -> None:
    """
    把自优化结果写进 JSON，下次启动时可以直接复用。

    除了权重和准确率，还记下模型文件的 mtime/大小：
    文件一变（重新训练过），下次就会自动重新扫描。
    """
    payload = {
        "algo": ALGO_VERSION,
        "task": task,
        "members": list(model_names),
        "weights": result["weights"],
        "base_weights": [round(w, 4) for w in base_weights],
        "val_n": result.get("val_n"),
        "val_acc": result.get("val_acc"),
        "base_acc": result.get("base_acc"),
        "singles": result.get("singles"),
        "stamps": file_stamps(model_paths),
        "updated": datetime.now().isoformat(timespec="seconds"),
        "note": "由软件内部自优化生成；模型文件变化后会自动重新计算",
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                          encoding="utf-8")
