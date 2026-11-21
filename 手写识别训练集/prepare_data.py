# -*- coding: utf-8 -*-
"""
prepare_data.py —— 把下载好的原始数据整理成训练集

输入（默认放在 D:\\hwr_raw，可用 --raw 改）：
    mnist_train.parquet / mnist_test.parquet                 —— MNIST 手写数字
    emnist_byclass/emnist-byclass-train-images-idx3-ubyte.gz —— EMNIST 大写 + 小写字母
    emnist_byclass/emnist-byclass-train-labels-idx1-ubyte.gz
    emnist_byclass/emnist-byclass-test-images-idx3-ubyte.gz
    emnist_byclass/emnist-byclass-test-labels-idx1-ubyte.gz
    casia_train_*.parquet / casia_test_*.parquet             —— CASIA 手写汉字

输出（本目录下）：
    dataset/latin/   数字 0-9 + 字母 A-Z + 字母 a-z（共 62 类）的 npy 缓存、类别表
    dataset/chinese/ 汉字的 npy 缓存、类别表、PNG 图片

为什么大小写字母都从 EMNIST ByClass 取，而不用 EMNIST Letters？
    EMNIST Letters 的 26 个类别本身是“不分大小写”的：它的 A 类里混着大量
    小写 a，E 类里混着 e。拿它当“大写”去训练 62 类模型，等于给同一个字形
    标了两个互相矛盾的答案，模型怎么学都会左右摇摆。实测 62 类模型卡在
    76%，而把大小写合并起来算的准确率有 96.4%——差的那 20 个点几乎全是
    标签打架造成的。ByClass 的大小写是分开标注的（标签 10-35 = A-Z，
    36-61 = a-z），而且和 MNIST 一样来自 NIST，风格能对上。

关于图片方向（这里踩过坑）：
    EMNIST 的 IDX 文件和 HuggingFace 上的 EMNIST parquet 里，图片都是
    “横躺”的，要 np.transpose 一次才正过来；但 MNIST 的 parquet 本来就是
    正的，再转一次会把数字拧成 90 度。所以 transpose 只用于 EMNIST。

所有图片统一处理成 IMG_SIZE×IMG_SIZE 灰度、白字黑底、字形居中，训练和识别保持一致。

用法：
    python prepare_data.py
    python prepare_data.py --raw D:\\hwr_raw --min-chinese 20
"""

import argparse
import gzip
import json
import io
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
IMG_SIZE = 48      # 统一输入尺寸（可由 --size 覆盖）
BODY = 40          # 字形最长边占的像素（其余留白），约等于 IMG_SIZE * 0.83

# Windows 文件名里不能出现的字符，导出 PNG 时替换掉
ILLEGAL = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="整理手写识别训练集")
    p.add_argument("--raw", default=r"D:\hwr_raw", help="原始 parquet 所在目录")
    p.add_argument("--min-chinese", type=int, default=15,
                   help="汉字类别至少要有的训练样本数，太少的类别丢弃")
    p.add_argument("--max-chinese", type=int, default=3755,
                   help="最多保留多少个汉字类别（按样本数从多到少）")
    p.add_argument("--max-upper", type=int, default=8000,
                   help="每个大写字母最多取多少训练样本（ByClass 里 O/S 有 2 万以上，"
                        "不封顶会把常见字母压成一家独大）")
    p.add_argument("--max-lower", type=int, default=8000,
                   help="每个小写字母最多取多少训练样本（ByClass 里 e/t/l 有 1.5~2.5 万，"
                        "不封顶会把常见字母压成一家独大）")
    p.add_argument("--size", type=int, default=48,
                   help="统一缩放到的边长（像素）。改了必须重新训练模型")
    p.add_argument("--no-png", action="store_true", help="只生成 npy，不导出 PNG 图片")
    p.add_argument("--only", choices=["latin", "chinese"], default=None,
                   help="只整理其中一个子任务（方便分步调试）")
    return p.parse_args()


# ---------------------------------------------------------------- 通用工具

def _to_pil(value) -> Image.Image | None:
    """
    把 parquet 里的一个“图片字段”转成 PIL 图片。

    兼容三种存法：
      1. HuggingFace 的 {'bytes': b'...', 'path': '...'}
      2. 直接的 bytes
      3. 文件路径字符串
    返回 None 表示这个字段不是图片。
    """
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw:
            return Image.open(io.BytesIO(raw))
        path = value.get("path")
        if path and Path(path).exists():
            return Image.open(path)
        return None
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value)))
    if isinstance(value, str) and Path(value).exists():
        return Image.open(value)
    return None


def find_column(df: pd.DataFrame, candidates) -> str:
    """在表里找第一个存在的候选列名，找不到就报错。"""
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"找不到列，候选={candidates}，实际列={list(df.columns)}")


def normalize(img: Image.Image) -> np.ndarray:
    """
    统一预处理：灰度 -> 白字黑底 -> 裁掉空白 -> 等比缩放 -> 居中到 IMG_SIZE。

    这一步在训练、PNG 导出、识别界面三处必须完全一致，
    否则模型看到的分布和实际手写的不一样，准确率会莫名下降。
    """
    img = img.convert("L")                       # 灰度
    arr = np.asarray(img, dtype=np.uint8)

    # 白底黑字的图要反色（MNIST/EMNIST 本身是黑底白字，不用反）
    if arr.mean() > 127:
        arr = 255 - arr
    img = Image.fromarray(arr)

    # 裁出字形范围
    bbox = img.getbbox()
    if bbox is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    img = img.crop(bbox)

    # 等比缩放，最长边 = BODY
    w, h = img.size
    scale = float(BODY) / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                     Image.LANCZOS)

    # 居中贴到 IMG_SIZE x IMG_SIZE 的黑底上
    out = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    out.paste(img, ((IMG_SIZE - img.width) // 2, (IMG_SIZE - img.height) // 2))
    return np.asarray(out, dtype=np.uint8)


def fix_emnist(arr: np.ndarray) -> np.ndarray:
    """
    EMNIST 的图片在文件里是“横躺”的，需要转正。

    NIST 原始数据按列优先存储，实际验证下来只要做一次转置，
    字母就正过来了（已用 A~Z 字形拼图逐类核对）。
    这个变换只对 EMNIST 用，MNIST 本来就是正的。
    """
    return np.transpose(arr)


def rows_from_parquet(path: Path, image_candidates, label_candidates):
    """
    读一个 parquet，逐行产出 (图片数组, 标签)。

    参数:
        path:              parquet 文件
        image_candidates:  可能的图片列名
        label_candidates:  可能的标签列名
    """
    df = pd.read_parquet(path)
    img_col = find_column(df, image_candidates)
    lab_col = find_column(df, label_candidates)

    for img_val, lab_val in zip(df[img_col], df[lab_col]):
        pil = _to_pil(img_val)
        if pil is None:
            continue
        yield np.asarray(pil.convert("L"), dtype=np.uint8), lab_val


def rows_from_idx(images_path: Path, labels_path: Path, chunk: int = 4096):
    """
    逐条读取 EMNIST 的 IDX 格式文件（.gz 压缩），产出 (28×28 原始数组, 标签号)。

    IDX 是最朴素的二进制格式：
        图片文件头 16 字节 = 魔数 2051 + 样本数 + 行数 + 列数
        标签文件头  8 字节 = 魔数 2049 + 样本数
        之后图片按“一张接一张”紧排，标签是每个样本一个 uint8。

    为什么要分块读而不是一次全读进来？
        ByClass 训练集解压后有 547 MB，一次性读会和后面已经处理好的
        几十万张 48×48 图一起把内存顶爆；按 4096 张一块流式处理，
        峰值内存只多几 MB。
    参数:
        images_path: 图片 IDX.gz 路径
        labels_path: 标签 IDX.gz 路径
        chunk:       每次读多少张
    返回:
        生成器，逐条给出 (28×28 uint8 数组, 标签号)
    """
    with gzip.open(images_path, "rb") as fi, gzip.open(labels_path, "rb") as fl:
        head = fi.read(16)
        if len(head) < 16 or int.from_bytes(head[0:4], "big") != 2051:
            raise ValueError(f"{images_path.name} 不是 IDX 图片文件")
        n = int.from_bytes(head[4:8], "big")
        rows = int.from_bytes(head[8:12], "big")
        cols = int.from_bytes(head[12:16], "big")

        lhead = fl.read(8)
        if len(lhead) < 8 or int.from_bytes(lhead[0:4], "big") != 2049:
            raise ValueError(f"{labels_path.name} 不是 IDX 标签文件")
        if int.from_bytes(lhead[4:8], "big") != n:
            raise ValueError("图片和标签的样本数对不上，文件可能下坏了")

        per = rows * cols
        done = 0
        while done < n:
            m = min(chunk, n - done)
            buf = fi.read(m * per)
            labs = np.frombuffer(fl.read(m), dtype=np.uint8)
            if len(buf) < m * per or len(labs) < m:
                raise ValueError(f"{images_path.name} 提前结束，文件不完整")
            imgs = np.frombuffer(buf, dtype=np.uint8).reshape(m, rows, cols)
            for i in range(m):
                yield imgs[i], int(labs[i])
            done += m


def decode_char_label(lab) -> str | None:
    """
    把数据集里的“汉字标签”还原成真正的字符。

    CASIA 这份数据的标签有两种存法，必须都兼容：
      * 正常的单字符串，例如 '一'；
      * 把 Unicode 码位按小端序存成两个字节，再当字符串读出来，
        例如 '一'(U+4E00) 会变成 '\\x00N'，'!'(U+0021) 会变成 '!\\x00'。
    第二种情况用 latin-1 把两个字符还原成字节，再按小端整数转回码位。
    """
    if isinstance(lab, (bytes, bytearray)):
        try:
            lab = bytes(lab).decode("utf-8")
        except UnicodeDecodeError:
            return None

    s = str(lab).strip()
    if len(s) == 1:
        return s                                  # 正常单字符
    if len(s) == 2 and all(ord(c) < 256 for c in s):
        code = int.from_bytes(s.encode("latin-1"), "little")
        if 0 < code <= 0x10FFFF:
            return chr(code)                      # 小端码位
    return None


def save_task(out_dir: Path, classes, train_imgs, train_labels,
              test_imgs, test_labels, export_png: bool) -> None:
    """
    把一个子任务（latin / chinese）写盘。

    生成：
        classes.json
        train_images.npy / train_labels.npy
        test_images.npy  / test_labels.npy
        png/train/<序号_类别>/*.png（可选，方便直接浏览训练集）
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先写 npy 缓存：训练时用内存映射读，比一张张读 PNG 快得多
    np.save(out_dir / "train_images.npy", np.asarray(train_imgs, dtype=np.uint8))
    np.save(out_dir / "train_labels.npy", np.asarray(train_labels, dtype=np.int16))
    np.save(out_dir / "test_images.npy", np.asarray(test_imgs, dtype=np.uint8))
    np.save(out_dir / "test_labels.npy", np.asarray(test_labels, dtype=np.int16))

    # 类别表 + 每个类别样本数，方便检查是否均衡
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64),
                         minlength=len(classes))
    meta = {
        "classes": list(classes),
        "train_counts": {c: int(counts[i]) for i, c in enumerate(classes)},
        "img_size": IMG_SIZE,
    }
    (out_dir / "classes.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if not export_png:
        return

    # 导出 PNG：这是给人看的“训练集”本体
    png_root = out_dir / "png"
    if png_root.exists():
        shutil.rmtree(png_root)            # 重新生成时先清旧图，避免混入脏数据

    for split, imgs, labels in (("train", train_imgs, train_labels),
                                ("test", test_imgs, test_labels)):
        for idx, (img, lab) in enumerate(zip(imgs, labels)):
            label = classes[lab]
            safe = ILLEGAL.sub("_", label) or "blank"
            folder = png_root / split / f"{lab:04d}_{safe}"
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(folder / f"{idx:06d}.png")


# ---------------------------------------------------------------- 三个数据源

def build_latin(raw: Path, out_root: Path, export_png: bool,
                max_upper: int = 8000, max_lower: int = 8000) -> None:
    """
    整理数字 0-9 + 大写 A-Z + 小写 a-z，共 62 类。

    数据源只有两个：
        MNIST          → 数字 0-9（图片本来就是正的，不做 transpose）
        EMNIST ByClass → 标签 10-35 = 大写 A-Z，36-61 = 小写 a-z（要 transpose）

    参数:
        max_upper: 每个大写字母最多取多少训练样本
        max_lower: 每个小写字母最多取多少训练样本
    """
    classes = ([str(i) for i in range(10)]
               + [chr(ord("A") + i) for i in range(26)]
               + [chr(ord("a") + i) for i in range(26)])
    cls_index = {c: i for i, c in enumerate(classes)}

    def load_digits(path: Path):
        """读一个 MNIST parquet，返回 [(IMG_SIZE 图, 数字字符)]。"""
        items = []
        for arr, lab in rows_from_parquet(
                path, ["image", "img", "picture"], ["label", "target", "char"]):
            ch = str(int(lab)) if str(lab).isdigit() else None
            if ch in cls_index:
                # 注意：MNIST 的图本来就是正的，这里不能再 transpose，
                # 否则训练集里的数字全是横躺的，写数字永远认不出来。
                items.append((normalize(Image.fromarray(arr)), ch))
        return items

    print("读取 MNIST 数字…")
    train = load_digits(raw / "mnist_train.parquet")
    test = load_digits(raw / "mnist_test.parquet")
    print(f"  MNIST：训练 {len(train)}，测试 {len(test)}")

    # ---------------- 大写 A-Z + 小写 a-z（EMNIST ByClass） ----------------
    idx_dir = raw / "emnist_byclass"
    splits = {
        "train": ("emnist-byclass-train-images-idx3-ubyte.gz",
                  "emnist-byclass-train-labels-idx1-ubyte.gz"),
        "test": ("emnist-byclass-test-images-idx3-ubyte.gz",
                 "emnist-byclass-test-labels-idx1-ubyte.gz"),
    }
    missing = [name for pair in splits.values() for name in pair
               if not (idx_dir / name).exists()]
    if missing:
        raise SystemExit(
            f"缺少字母数据：{idx_dir}\\{missing[0]}\n"
            "大小写字母都要从 ByClass 取，才能把 A 和 a 分开学。\n"
            "可从 hf-mirror.com 的 Royc30ne/emnist-byclass 下载那 4 个 .gz 文件。")

    print("读取 EMNIST ByClass（大写 + 小写）…")
    for split, (img_name, lab_name) in splits.items():
        target = train if split == "train" else test
        seen: dict[str, dict[str, int]] = {"upper": {}, "lower": {}}
        added = {"upper": 0, "lower": 0}
        for arr, lab in rows_from_idx(idx_dir / img_name, idx_dir / lab_name):
            if 10 <= lab <= 35:                 # 大写 A-Z
                kind, ch, cap = "upper", classes[lab], max_upper
            elif 36 <= lab <= 61:               # 小写 a-z
                kind, ch, cap = "lower", classes[lab], max_lower
            else:
                continue                        # 0-9 用 MNIST，其余标签跳过
            if split == "train":
                if seen[kind].get(ch, 0) >= cap:
                    continue
                seen[kind][ch] = seen[kind].get(ch, 0) + 1
            target.append((normalize(Image.fromarray(fix_emnist(arr))), ch))
            added[kind] += 1
        print(f"  {split}：大写 {added['upper']} 个，小写 {added['lower']} 个"
              f"（训练集每类上限 {max_upper}/{max_lower}）")

    print(f"  合并后：训练 {len(train)}，测试 {len(test)}")

    _write("latin", classes, train, test, out_root, export_png)


def build_chinese(raw: Path, out_root: Path, min_per_class: int,
                  max_classes: int, export_png: bool) -> None:
    """
    整理汉字数据集。

    训练集来自 casia_train_*.parquet，测试集来自 casia_test_*.parquet。
    只保留训练样本数 >= min_per_class 的类别，最多保留 max_classes 个。
    """
    train_files = sorted(raw.glob("casia_train_*.parquet"))
    test_files = sorted(raw.glob("casia_test_*.parquet"))

    # 没有可用的独立测试集时，留最后两个 writer 当测试集。
    # 这样训练集和测试集仍然是“不同的人写的”，评估才有意义。
    if not test_files and len(train_files) > 4:
        print("没有找到 casia_test_*.parquet，改用最后 2 个 writer 做测试集")
        test_files = train_files[-2:]
        train_files = train_files[:-2]

    if not train_files:
        raise SystemExit(f"{raw} 里没有 casia_train_*.parquet，请先下载汉字数据")

    def load(files):
        """逐个 parquet 读取，返回 [(IMG_SIZE 图, 汉字)]。"""
        items = []
        for f in files:
            print(f"  读取 {f.name} …")
            for arr, lab in rows_from_parquet(
                    f, ["image", "img", "picture", "bitmap"],
                    ["label", "char", "character", "text", "target"]):
                s = decode_char_label(lab)       # 兼容两种标签编码
                if s is None:
                    continue
                items.append((normalize(Image.fromarray(arr)), s))
        return items

    print("读取 CASIA 汉字训练集…")
    train = load(train_files)
    print(f"  训练样本 {len(train)}")
    print("读取 CASIA 汉字测试集…")
    test = load(test_files)
    print(f"  测试样本 {len(test)}")

    # 统计每个字的训练样本数，过滤太少的
    from collections import Counter
    counter = Counter(ch for _, ch in train)
    test_set = {ch for _, ch in test}
    kept = [ch for ch, n in counter.most_common()
            if n >= min_per_class and ch in test_set][:max_classes]
    kept_set = set(kept)
    classes = sorted(kept)                     # 排序，保证类别顺序稳定

    train = [(img, ch) for img, ch in train if ch in kept_set]
    test = [(img, ch) for img, ch in test if ch in kept_set]
    print(f"保留 {len(classes)} 个汉字类别，训练 {len(train)}，测试 {len(test)}")

    _write("chinese", classes, train, test, out_root, export_png)


def _write(task: str, classes, train, test, out_root: Path, export_png: bool) -> None:
    """把 (图, 类别名) 列表转成 (图, 类别号) 并落盘。"""
    cls_index = {c: i for i, c in enumerate(classes)}
    train_imgs = [img for img, _ in train]
    train_labels = [cls_index[ch] for _, ch in train]
    test_imgs = [img for img, _ in test]
    test_labels = [cls_index[ch] for _, ch in test]

    print(f"写入 dataset/{task} …")
    save_task(out_root / task, classes, train_imgs, train_labels,
              test_imgs, test_labels, export_png)
    print(f"  dataset/{task} 完成：{len(classes)} 类，"
          f"训练 {len(train)}，测试 {len(test)}\n")


def main() -> None:
    """主流程：依次整理 latin 和 chinese 两个子任务。"""
    global IMG_SIZE, BODY
    args = parse_args()

    # 尺寸统一：字形最长边占 83%，其余留作边距（和 common.prepare_image 保持一致）
    IMG_SIZE = args.size
    BODY = int(round(args.size * 0.83))

    raw = Path(args.raw)
    DATASET.mkdir(exist_ok=True)

    if args.only != "chinese":
        build_latin(raw, DATASET, export_png=not args.no_png,
                    max_upper=args.max_upper, max_lower=args.max_lower)
    if args.only != "latin":
        build_chinese(raw, DATASET, args.min_chinese, args.max_chinese,
                      export_png=not args.no_png)

    print("全部完成。下一步：")
    print("  python train.py --task latin --epochs 8")
    print("  python train.py --task chinese --epochs 6")


if __name__ == "__main__":
    main()
