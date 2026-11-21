# -*- coding: utf-8 -*-
"""
get_hwr_raw_v2.py —— 重建手写识别项目的原始数据集（D:\\hwr_raw）

相比 v1：加了 User-Agent、429 长退避、按 manifest 校验字节数、断点续传、
下载后逐文件比对大小。hf-mirror 对裸 requests 会回 429，必须带 UA 且放慢节奏。

用法：
    python get_hwr_raw_v2.py                # 下到 D:\\hwr_raw
    python get_hwr_raw_v2.py --raw E:\\raw  # 换目录
    python get_hwr_raw_v2.py --only casia   # 只补汉字分片（mnist/emnist 已好时）

退出码 0 = 37 个文件全部到位且字节数完全对得上。
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import requests

ENDPOINT = "https://hf-mirror.com"
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
}
CHUNK = 1 << 20
GAP = 1.5            # 每个文件之间的间隔，别把镜像打成 429

# (repo, repo 内路径, 落地相对路径, 精确字节数)
MANIFEST = [
    ("ylecun/mnist", "mnist/train-00000-of-00001.parquet",
     "mnist_train.parquet", 15561616),
    ("ylecun/mnist", "mnist/test-00000-of-00001.parquet",
     "mnist_test.parquet", 2595890),
    ("Royc30ne/emnist-byclass", "emnist-byclass-train-images-idx3-ubyte.gz",
     "emnist_byclass/emnist-byclass-train-images-idx3-ubyte.gz", 173367313),
    ("Royc30ne/emnist-byclass", "emnist-byclass-train-labels-idx1-ubyte.gz",
     "emnist_byclass/emnist-byclass-train-labels-idx1-ubyte.gz", 491603),
    ("Royc30ne/emnist-byclass", "emnist-byclass-test-images-idx3-ubyte.gz",
     "emnist_byclass/emnist-byclass-test-images-idx3-ubyte.gz", 28908322),
    ("Royc30ne/emnist-byclass", "emnist-byclass-test-labels-idx1-ubyte.gz",
     "emnist_byclass/emnist-byclass-test-labels-idx1-ubyte.gz", 81839),
    ("Royc30ne/emnist-byclass", "emnist-byclass-mapping.txt",
     "emnist_byclass/mapping.txt", 447),
]
# CASIA 只用 1.0 的 train 分片 2..31 共 30 个（依据 prep_chinese_48.log 反推）
_CASIA = {
    2: 17572756, 3: 16588589, 4: 16514313, 5: 20553719, 6: 19130404,
    7: 17106432, 8: 19738531, 9: 15381876, 10: 18216193, 11: 17748324,
    12: 19905554, 13: 20011047, 14: 21435394, 15: 18017831, 16: 17532613,
    17: 19554980, 18: 18613003, 19: 22814523, 20: 18576238, 21: 19063094,
    22: 18099775, 23: 16041950, 24: 19125127, 25: 19975514, 26: 16976293,
    27: 19184405, 28: 21063583, 29: 22645712, 30: 23089551, 31: 21786328,
}
for _i, _sz in _CASIA.items():
    MANIFEST.append(("UndefinedCpp/casia-char-1",
                     f"handwrite-1.0-train_chunk{_i}.parquet",
                     f"casia_train_{_i}.parquet", _sz))


def url_for(repo: str, path: str) -> str:
    return f"{ENDPOINT}/datasets/{repo}/resolve/main/{path}"


def fetch_one(repo: str, path: str, dest: Path, size: int, max_tries: int = 10) -> None:
    """流式下载单个文件，断点续传 + 429 长退避 + 字节数校验。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = url_for(repo, path)

    if dest.exists() and dest.stat().st_size == size:
        print(f"  [skip] {dest.name}  {size/1e6:.1f} MB 已完整")
        return

    for attempt in range(1, max_tries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have > size:
            dest.unlink()
            have = 0
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(20, 120), allow_redirects=True) as r:
                if r.status_code == 429:
                    wait = min(30 * attempt, 180)
                    print(f"  [429] {dest.name} 第 {attempt} 次，等 {wait}s")
                    time.sleep(wait)
                    continue
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                done, t0 = have, time.time()
                with open(dest, mode) as f:
                    for block in r.iter_content(CHUNK):
                        if block:
                            f.write(block)
                            done += len(block)
                dt = max(time.time() - t0, 1e-6)
                print(f"  [ok]   {dest.name}  {done/1e6:.1f} MB  "
                      f"{(done-have)/1e6/dt:.2f} MB/s")
                break
        except Exception as e:
            wait = min(10 * attempt, 90)
            print(f"  [err]  {dest.name} 第 {attempt} 次：{type(e).__name__} "
                  f"{str(e)[:80]}，等 {wait}s")
            time.sleep(wait)
    else:
        raise SystemExit(f"放弃：{url}")

    got = dest.stat().st_size if dest.exists() else 0
    if got != size:
        raise SystemExit(f"字节数不符：{dest.name} 期望 {size}，实际 {got}")
    time.sleep(GAP)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"D:\hwr_raw")
    ap.add_argument("--only", choices=["all", "casia", "small"], default="all")
    args = ap.parse_args()
    raw = Path(args.raw)

    todo = MANIFEST
    if args.only == "casia":
        todo = [m for m in MANIFEST if "casia" in m[2]]
    elif args.only == "small":
        todo = [m for m in MANIFEST if "casia" not in m[2]]

    print(f"目标 {raw}  待下 {len(todo)} 个文件  "
          f"合计 {sum(m[3] for m in todo)/1e9:.3f} GB")
    raw.mkdir(parents=True, exist_ok=True)

    for repo, path, rel, size in todo:
        print(f" -> {rel}")
        fetch_one(repo, path, raw / rel, size)

    print("\n=== 校验 ===")
    total = 0
    for repo, path, rel, size in MANIFEST:
        p = raw / rel
        ok = p.exists() and p.stat().st_size == size
        total += size
        print(f"  {'OK ' if ok else 'BAD'} {rel}  {p.stat().st_size if p.exists() else 0}/{size}")
        if not ok:
            return 1
    print(f"\n全部到位，合计 {total/1e9:.3f} GB")
    print("下一步：python prepare_data.py --raw 该目录")
    return 0


if __name__ == "__main__":
    sys.exit(main())
