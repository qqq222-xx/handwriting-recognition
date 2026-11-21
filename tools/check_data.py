# -*- coding: utf-8 -*-
"""
check_data.py —— 队友给的数据能不能用，一条命令判定

它会自动识别你给的是哪种形态：
  A) 原始数据（hwr_raw 形态）  —— 37 个原始文件，之后还要跑 prepare_data.py
  B) 处理好的数据集（dataset 形态）—— 直接能训练/评估，最省事

用法：
    python check_data.py D:\\某个目录
    python check_data.py D:\\HWR_DATA.zip        # 也支持直接给 zip，自动解到 D:\\_verify

判定完会打印 可用 / 不可用，以及缺什么。
"""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

# 原始数据 37 个文件的精确字节数（少一个、差一字节都算不合格）
RAW_EXPECT = {
    "mnist_train.parquet": 15561616,
    "mnist_test.parquet": 2595890,
    "emnist_byclass/emnist-byclass-train-images-idx3-ubyte.gz": 173367313,
    "emnist_byclass/emnist-byclass-train-labels-idx1-ubyte.gz": 491603,
    "emnist_byclass/emnist-byclass-test-images-idx3-ubyte.gz": 28908322,
    "emnist_byclass/emnist-byclass-test-labels-idx1-ubyte.gz": 81839,
    "emnist_byclass/mapping.txt": 447,
}
_CASIA = {
    2: 17572756, 3: 16588589, 4: 16514313, 5: 20553719, 6: 19130404,
    7: 17106432, 8: 19738531, 9: 15381876, 10: 18216193, 11: 17748324,
    12: 19905554, 13: 20011047, 14: 21435394, 15: 18017831, 16: 17532613,
    17: 19554980, 18: 18613003, 19: 22814523, 20: 18576238, 21: 19063094,
    22: 18099775, 23: 16041950, 24: 19125127, 25: 19975514, 26: 16976293,
    27: 19184405, 28: 21063583, 29: 22645712, 30: 23089551, 31: 21786328,
}
for _n, _sz in _CASIA.items():
    RAW_EXPECT[f"casia_train_{_n}.parquet"] = _sz

# 处理好的数据集：三个子目录，各自的样本数
DATASET_EXPECT = {
    "latin":         {"train": 412897, "test": 68405, "classes": 62},
    "latin_cap8000": {"train": 319238, "test": 68405, "classes": 62},
    "chinese":       {"train": 211347, "test": 14984, "classes": 3755},
}


def npy_rows(p: Path) -> int:
    """只读 npy 头，拿行数，不加载整块数据。"""
    import numpy as np
    return int(np.load(p, mmap_mode="r").shape[0])


def check_raw(root: Path) -> tuple:
    """检查是不是完整原始数据。"""
    ok, bad, miss = 0, [], []
    for rel, size in RAW_EXPECT.items():
        p = root / rel.replace("/", os.sep)
        if not p.exists():
            # 也可能多套了几层目录，按文件名兜底找一下
            cands = list(root.rglob(Path(rel).name))
            p = cands[0] if cands else p
        if not p.exists():
            miss.append(rel)
            continue
        if p.stat().st_size != size:
            bad.append((rel, p.stat().st_size, size))
            continue
        ok += 1
    return ok, bad, miss


def check_dataset(root: Path) -> tuple:
    """检查是不是处理好的 dataset（含 npy 缓存）。"""
    report = []
    allok = True
    for task, exp in DATASET_EXPECT.items():
        d = root / task
        if not d.exists():
            # 允许 dataset/latin 这种多套一层
            cands = [x for x in root.rglob(task) if x.is_dir()]
            d = cands[0] if cands else d
        if not d.exists():
            report.append((task, "目录缺失", False))
            allok = False
            continue

        cls_p = d / "classes.json"
        if not cls_p.exists():
            report.append((task, "classes.json 缺失", False))
            allok = False
            continue
        cls = json.loads(cls_p.read_text(encoding="utf-8"))
        n_cls = len(cls["classes"])
        row = [f"{n_cls} 类", n_cls == exp["classes"]]
        allok &= n_cls == exp["classes"]

        for split, key in (("train", "train"), ("test", "test")):
            ip = d / f"{split}_images.npy"
            lp = d / f"{split}_labels.npy"
            if not (ip.exists() and lp.exists()):
                report.append((f"{task}/{split}", "npy 缺失", False))
                allok = False
                continue
            n_img, n_lab = npy_rows(ip), npy_rows(lp)
            good = (n_img == n_lab == exp[key])
            report.append((f"{task}/{split}", f"{n_img} 张 (期望 {exp[key]})", good))
            allok &= good
        report.append((f"{task}/classes", *row))
    return allok, report


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])

    # 给的是 zip 就解开
    if src.suffix.lower() == ".zip":
        out = Path(r"D:\_verify")
        print(f"解压 {src} -> {out} …")
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            bad = z.testzip()
            if bad:
                print(f"[!] 压缩包损坏，第一个坏文件：{bad}")
            z.extractall(out)
        src = out

    if not src.exists():
        print(f"[!] 路径不存在：{src}")
        return 2

    print(f"检查目录：{src}\n")
    ok, bad, miss = check_raw(src)
    if ok and not bad and not miss:
        print(f"[可用] 原始数据完整：37/37 个文件，字节数全部吻合。")
        print("       下一步：python prepare_data.py --raw " + str(src))
        return 0

    data_ok, report = check_dataset(src)
    if data_ok:
        print("[可用·最佳] 这是已经处理好的数据集，不用再跑 prepare_data.py。")
        for name, info, good in report:
            print(f"  {'OK ' if good else 'BAD'} {name:22s} {info}")
        print("\n       直接进入评估：")
        print("       python eval_latin.py  --model models/latin_cnn.pt models/latin_cnn_cap8000.pt --tta")
        print("       python eval_chinese.py --tta")
        return 0

    print("[不可用] 原始数据缺 %d 个、字节数不符 %d 个：" % (len(miss), len(bad)))
    for m in miss[:12]:
        print("   缺：", m)
    if len(miss) > 12:
        print(f"   …还有 {len(miss)-12} 个")
    for rel, got, exp in bad[:8]:
        print(f"   不符：{rel}  {got} != {exp}")

    if report:
        print("\n  按 dataset 形态也不合格：")
        for name, info, good in report:
            print(f"   {'OK ' if good else 'BAD'} {name:22s} {info}")
    return 1


if __name__ == "__main__":
    sys.exit(main())