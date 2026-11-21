# -*- coding: utf-8 -*-
"""
get_hwr_raw.py —— 重建手写识别项目的原始数据集（D:\\hwr_raw）

用途：提交包按 CASIA 许可不随包分发数据，本脚本按 文档/05_数据集与模型说明.md
第 1 节的来源与目录结构，把三份原始数据重新拉到 D:\\hwr_raw，命名对齐
prepare_data.py 期待的格式。

关键点（依据 prep_*.log 反推，务必保持一致，否则 89.57% / 98.28% 复现不了）：
  - MNIST 走 ylecun/mnist，parquet 需要改名成 mnist_train.parquet / mnist_test.parquet
  - EMNIST ByClass 四个 idx.gz 名字本来就对，mapping.txt 要改名成 mapping.txt
  - CASIA 用的是 handwrite-1.0-train_chunk2..31 共 30 个分片（不是全量 166 个），
    改名成 casia_train_<N>.parquet；不放 casia_test_*，
    让 prepare_data.py 走"最后 2 个文件当测试集"的分支（字典序最后是 8、9）
"""

import sys
import time
from pathlib import Path

import requests

RAW = Path(r"D:\hwr_raw")
ENDPOINT = "https://hf-mirror.com"
CHUNK = 1 << 20          # 1 MiB 流式写盘

# (repo, repo 内路径, 落地文件名)
MNIST = [
    ("ylecun/mnist", "mnist/train-00000-of-00001.parquet", "mnist_train.parquet"),
    ("ylecun/mnist", "mnist/test-00000-of-00001.parquet",  "mnist_test.parquet"),
]

EMNIST = [
    ("Royc30ne/emnist-byclass", "emnist-byclass-train-images-idx3-ubyte.gz",
     "emnist_byclass/emnist-byclass-train-images-idx3-ubyte.gz"),
    ("Royc30ne/emnist-byclass", "emnist-byclass-train-labels-idx1-ubyte.gz",
     "emnist_byclass/emnist-byclass-train-labels-idx1-ubyte.gz"),
    ("Royc30ne/emnist-byclass", "emnist-byclass-test-images-idx3-ubyte.gz",
     "emnist_byclass/emnist-byclass-test-images-idx3-ubyte.gz"),
    ("Royc30ne/emnist-byclass", "emnist-byclass-test-labels-idx1-ubyte.gz",
     "emnist_byclass/emnist-byclass-test-labels-idx1-ubyte.gz"),
    ("Royc30ne/emnist-byclass", "emnist-byclass-mapping.txt",
     "emnist_byclass/mapping.txt"),
]

# 与 prep_chinese_48.log 一致：chunk 2..31
CASIA_CHUNKS = list(range(2, 32))


def url_for(repo: str, path: str) -> str:
    return f"{ENDPOINT}/datasets/{repo}/resolve/main/{path}"


def download(repo: str, path: str, dest: Path, retries: int = 4) -> None:
    """流式下载，支持断点续传；已完整则跳过。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = url_for(repo, path)

    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:          # 已经下完
                    print(f"  [skip] {dest.name} ({have/1e6:.1f} MB 已存在)")
                    return
                r.raise_for_status()
                total = r.headers.get("Content-Length")
                total = int(total) + have if total else None
                mode = "ab" if have and r.status_code == 206 else "wb"
                if mode == "wb":
                    have = 0
                done = have
                t0 = time.time()
                with open(dest, mode) as f:
                    for block in r.iter_content(CHUNK):
                        f.write(block)
                        done += len(block)
                dt = max(time.time() - t0, 1e-6)
                pct = f"{done/total*100:.1f}%" if total else "?"
                print(f"  [ok] {dest.name}  {done/1e6:.1f} MB  {pct}  "
                      f"{(done-have)/1e6/dt:.1f} MB/s")
                return
        except Exception as e:
            print(f"  [retry {attempt}/{retries}] {dest.name}: {e}")
            time.sleep(3 * attempt)
    raise SystemExit(f"下载失败：{url}")


def parquet_rows(p: Path) -> int:
    import pyarrow.parquet as pq
    return pq.ParquetFile(p).metadata.num_rows


def main() -> None:
    print(f"目标目录：{RAW}")
    RAW.mkdir(parents=True, exist_ok=True)

    print("\n=== 1/4 MNIST ===")
    for repo, path, name in MNIST:
        download(repo, path, RAW / name)

    print("\n=== 2/4 EMNIST ByClass ===")
    for repo, path, rel in EMNIST:
        download(repo, path, RAW / rel)

    print("\n=== 3/4 CASIA 分片 2..31（先取 8 号验行数） ===")
    download("UndefinedCpp/casia-char-1",
             "handwrite-1.0-train_chunk8.parquet",
             RAW / "casia_train_8.parquet")
    n8 = parquet_rows(RAW / "casia_train_8.parquet")
    print(f"  chunk8 行数 = {n8}")
    expect = 16192 // 2
    if n8 != expect:
        print(f"  [警告] 期望每个分片 {expect} 行（16192 测试样本 / 2 片），实际 {n8}。")
        print("         继续下载，但 prep 输出的样本数会和 prep_chinese_48.log 不一致。")

    for n in CASIA_CHUNKS:
        if n == 8:
            continue
        download("UndefinedCpp/casia-char-1",
                 f"handwrite-1.0-train_chunk{n}.parquet",
                 RAW / f"casia_train_{n}.parquet")

    print("\n=== 4/4 汇总 ===")
    files = sorted(RAW.rglob("*"))
    total = sum(p.stat().st_size for p in files if p.is_file())
    print(f"共 {sum(1 for p in files if p.is_file())} 个文件，{total/1e9:.2f} GB")
    for p in files:
        if p.is_file():
            print(f"  {p.relative_to(RAW)}  {p.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
