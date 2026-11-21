# -*- coding: utf-8 -*-
"""
fetch_data.py —— 用 huggingface_hub 拉取手写识别项目的原始数据

为什么不用裸 requests：
  hf-mirror 是全站配额限流（5 分钟 10 万次 resolver 请求），会间歇性 429 / 502。
  huggingface_hub 自带指数退避重试 + 断点续传，比手写重试稳。

策略：
  1. HF_HUB_DISABLE_XET=1 —— 关闭 Xet 桥（cas-bridge.xethub.hf.co 在国内只有 ~0.06 MB/s）
  2. 关闭 hf_transfer —— 它每文件发多路 range 请求，撞配额更频繁
  3. 逐文件 hf_hub_download，失败外层再重试一轮
  4. 下完按 manifest 改名/搬运，逐个比对字节数

用法：
  python fetch_data.py            # 全部
  python fetch_data.py --only small
  python fetch_data.py --only casia
"""

import argparse
import os
import shutil
import sys
import time

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

from huggingface_hub import hf_hub_download  # noqa: E402

RAW = r"D:\hwr_raw"
STAGE = os.path.join(RAW, "_stage")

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
_CASIA = {
    2: 17572756, 3: 16588589, 4: 16514313, 5: 20553719, 6: 19130404,
    7: 17106432, 8: 19738531, 9: 15381876, 10: 18216193, 11: 17748324,
    12: 19905554, 13: 20011047, 14: 21435394, 15: 18017831, 16: 17532613,
    17: 19554980, 18: 18613003, 19: 22814523, 20: 18576238, 21: 19063094,
    22: 18099775, 23: 16041950, 24: 19125127, 25: 19975514, 26: 16976293,
    27: 19184405, 28: 21063583, 29: 22645712, 30: 23089551, 31: 21786328,
}
for _n, _sz in _CASIA.items():
    MANIFEST.append(("UndefinedCpp/casia-char-1",
                     f"handwrite-1.0-train_chunk{_n}.parquet",
                     f"casia_train_{_n}.parquet", _sz))


def target_ok(path: str, size: int) -> bool:
    return os.path.exists(path) and os.path.getsize(path) == size


def grab(repo: str, path: str, dest_rel: str, size: int, rounds: int = 6) -> bool:
    dest = os.path.join(RAW, dest_rel.replace("/", os.sep))
    if target_ok(dest, size):
        print(f"  [skip] {dest_rel} 已完整", flush=True)
        return True

    for rnd in range(1, rounds + 1):
        try:
            got = hf_hub_download(
                repo_id=repo, repo_type="dataset", filename=path,
                local_dir=os.path.join(STAGE, repo.replace("/", "_")),
            )
            if os.path.getsize(got) != size:
                raise ValueError(f"字节数不符 {os.path.getsize(got)} != {size}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if os.path.exists(dest):
                os.remove(dest)
            shutil.move(got, dest)
            print(f"  [ok]   {dest_rel}  {size/1e6:.1f} MB", flush=True)
            return True
        except Exception as e:
            msg = str(e).split("\n")[0][:110]
            wait = min(20 * rnd, 180)
            print(f"  [r{rnd}/{rounds}] {dest_rel}: {msg}  -> {wait}s", flush=True)
            time.sleep(wait)
    print(f"  [FAIL] {dest_rel}", flush=True)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "small", "casia"], default="all")
    args = ap.parse_args()

    todo = MANIFEST
    if args.only == "small":
        todo = [m for m in MANIFEST if "casia" not in m[2]]
    elif args.only == "casia":
        todo = [m for m in MANIFEST if "casia" in m[2]]

    os.makedirs(RAW, exist_ok=True)
    print(f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}  XET=off")
    print(f"待取 {len(todo)} 个文件，合计 {sum(m[3] for m in todo)/1e9:.3f} GB\n",
          flush=True)

    done_list = []
    t0 = time.time()
    for i, (repo, path, rel, size) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {rel}  ({size/1e6:.1f} MB)", flush=True)
        ok = grab(repo, path, rel, size)
        done_list.append((rel, size, ok))
        got = sum(s for r, s, o in done_list if o)
        el = time.time() - t0
        print(f"    进度 {got/1e6:.1f}/{sum(m[3] for m in todo)/1e6:.1f} MB  "
              f"用时 {el/60:.1f} 分钟  均速 {got/1e6/el:.3f} MB/s\n", flush=True)

    print("=== 校验 ===")
    bad = 0
    for repo, path, rel, size in MANIFEST:
        dest = os.path.join(RAW, rel.replace("/", os.sep))
        ok = target_ok(dest, size)
        if not ok:
            bad += 1
            cur = os.path.getsize(dest) if os.path.exists(dest) else 0
            print(f"  BAD {rel}  {cur}/{size}")
    if bad:
        print(f"\n还有 {bad} 个文件不完整，重跑本脚本会续传。")
        return 1
    print("37 个文件全部到位，字节数全部吻合。")
    print("下一步：python prepare_data.py --raw D:\\hwr_raw")
    return 0


if __name__ == "__main__":
    sys.exit(main())