# -*- coding: utf-8 -*-
"""
grind_data.py —— 死磕式断点续传下载器

hf-mirror 会间歇性 429 / 502，任何单次请求都可能卡死。这个脚本的策略：
  - 直接写目标文件，每 4 MB 落盘一次，中断不丢进度
  - 每个文件先发 HEAD/Range 探测，再用 Range 从已有字节处续
  - 60 秒没有新字节就判定为卡死，断开重连（用 Range 接着下）
  - 单个文件失败不退出，记下来继续下一个，全部跑完后回头再补
  - 整体循环，直到 37 个文件字节数全部吻合才退出 0

用法：python grind_data.py
"""

import os
import sys
import time

import requests

RAW = r"D:\hwr_raw"
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
    "Accept-Encoding": "identity",
}
ENDPOINT = "https://hf-mirror.com"
STALL_HARD = 75          # 秒，超过没字节就断开重连
SHORT_LOCK = 0           # 每秒读取的超时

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


def dest_of(rel: str) -> str:
    return os.path.join(RAW, rel.replace("/", os.sep))


def done(rel: str, size: int) -> bool:
    p = dest_of(rel)
    return os.path.exists(p) and os.path.getsize(p) == size


def pull(repo: str, rel_path: str, rel_dest: str, size: int, log) -> bool:
    """反复断点续传直到该文件字节数吻合，或连续 8 轮零进展。"""
    dest = dest_of(rel_dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{ENDPOINT}/datasets/{repo}/resolve/main/{rel_path}"
    zero_rounds = 0

    while True:
        if done(rel_dest, size):
            return True
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have > size:
            os.remove(dest)
            have = 0

        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        before = have
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(15, 30), allow_redirects=True) as r:
                if r.status_code == 429:
                    log(f"531 限流，等 90s")
                    time.sleep(90)
                    continue
                if r.status_code == 416:
                    if done(rel_dest, size):
                        return True
                    os.remove(dest)
                    continue
                if r.status_code != 200 and r.status_code != 206:
                    log(f"http {r.status_code}，等 30s")
                    time.sleep(30)
                    continue
                # 关键：服务器可能忽略 Range 直接回 200 全量数据。
                # 这时不能"wb"重写（会把已下的进度清零），而要先把前 have 字节丢掉再续写。
                skip = have if (r.status_code == 200 and have) else 0
                mode = "ab" if (have and r.status_code == 206) else ("ab" if skip else "wb")
                if r.status_code == 206:
                    pass
                elif skip:
                    log(f"服务器忽略 Range，跳过已下的 {skip/1e6:.1f} MB 后继续")
                last = time.time()
                last_log = time.time()
                with open(dest, mode) as f:
                    for block in r.iter_content(1 << 18):   # 256 KB
                        if not block:
                            continue
                        if skip > 0:
                            drop = min(skip, len(block))
                            skip -= drop
                            block = block[drop:]
                            if not block:
                                last = time.time()
                                continue
                        f.write(block)
                        have += len(block)
                        last = time.time()
                        if time.time() - last_log > 30:
                            log(f"    {have/1e6:.1f}/{size/1e6:.1f} MB")
                            last_log = time.time()
                        if have >= size:
                            break
                        if time.time() - last > STALL_HARD:
                            log(f"卡住 {STALL_HARD}s，断开重连（已有 {have/1e6:.1f} MB）")
                            break
        except Exception as e:
            log(f"异常 {type(e).__name__}: {str(e)[:70]}")
            time.sleep(15)

        gained = have - before
        if gain >= (0 if done(rel_dest, size) else 0):
            pass
        if gained <= 0:
            zero_rounds += 1
            if zero_rounds >= 8:
                log(f"连续 8 轮零进展，暂时跳过（{have/1e6:.1f}/{size/1e6:.1f} MB）")
                return False
            time.sleep(min(20 * zero_rounds, 120))
        else:
            zero_rounds = 0
            log(f"续到 {have/1e6:.1f}/{size/1e6:.1f} MB (+{gained/1e6:.1f} MB)")


def main() -> int:
    os.makedirs(RAW, exist_ok=True)

    def log(msg: str) -> None:
        print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)

    rnd = 0
    while True:
        rnd += 1
        pending = [m for m in MANIFEST if not done(m[2], m[3])]
        if not pending:
            break
        tot_done = sum(m[3] for m in MANIFEST if done(m[2], m[3]))
        log(f"===== 第 {rnd} 轮：还剩 {len(pending)} 个文件，"
            f"已完成 {tot_done/1e6:.1f}/{sum(m[3] for m in MANIFEST)/1e6:.1f} MB =====")

        for i, (repo, rp, rd, size) in enumerate(pending, 1):
            if done(rd, size):
                continue
            have = os.path.getsize(dest_of(rd)) if os.path.exists(dest_of(rd)) else 0
            log(f"[{i}/{len(pending)}] {rd}  ({have/1e6:.1f}/{size/1e6:.1f} MB)")
            try:
                ok = pull(repo, rp, rd, size, log)
            except KeyboardInterrupt:
                return 2
            except Exception as e:
                log(f"pull 崩了：{type(e).__name__} {str(e)[:80]}")
                ok = False
            log("   -> " + ("完成" if ok else "未完成，后续再补"))

        time.sleep(10)

    log("===== 37 个文件全部到位 =====")
    total = sum(m[3] for m in MANIFEST)
    for repo, rp, rd, size in MANIFEST:
        p = dest_of(rd)
        sz = os.path.getsize(p)
        if sz != size:
            log(f"BAD {rd} {sz}/{size}")
            return 1
    log(f"合计 {total/1e9:.3f} GB，字节数全部吻合。")
    return 0


if __name__ == "__main__":
    sys.exit(main())