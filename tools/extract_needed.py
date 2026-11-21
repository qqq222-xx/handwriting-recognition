# -*- coding: utf-8 -*-
"""
extract_needed.py —— 从 312117 个条目的巨型 zip 里只取需要的东西

为什么不能直接右键解压：
  包里 dataset/chinese/png/ 下有 30 万张 1KB 的预览小图，Windows 资源管理器
  处理十万级条目会卡死或直接报错。这里按白名单只解：
    - dataset/<task>/*.npy、classes.json   （训练/测试缓存，2.5 GB）
    - models/*                             （模型与评估记录）
    - *.py *.bat *.md requirements.txt     （代码）
    - 文档/*、userdata/*                    （文档与学习记录）
  跳过 dataset/**/png/ 整个目录。
"""

import os
import sys
import time
import zipfile

ZIP = r"D:\人工智能\手写识别训练集.zip"
DEST = r"D:\人工智能\_新包"

SKIP_PARTS = ("/png/", "__pycache__/")
WANT_EXT = (".npy", ".json", ".pt", ".py", ".bat", ".md", ".txt",
            ".docx", ".pdf", ".js", ".html", ".css", ".log")


def wanted(name: str) -> bool:
    if any(s in name for s in SKIP_PARTS):
        return False
    if name.endswith("/"):
        return False
    base = name.rsplit("/", 1)[-1]
    if base in ("classes.json", "requirements.txt"):
        return True
    return base.lower().endswith(WANT_EXT)


def main() -> int:
    t0 = time.time()
    z = zipfile.ZipFile(ZIP)
    infos = [i for i in z.infolist() if wanted(i.filename)]
    total = sum(i.file_size for i in infos)
    print(f"待解 {len(infos)} 个条目，{total/1e6:.0f} MB", flush=True)

    done = 0
    for n, info in enumerate(infos, 1):
        out = os.path.join(DEST, info.filename.replace("/", os.sep))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with z.open(info) as src, open(out, "wb") as dst:
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                dst.write(b)
        done += info.file_size
        if n % 10 == 0 or n == len(infos):
            el = time.time() - t0
            print(f"  [{n}/{len(infos)}] {done/1e6:.0f}/{total/1e6:.0f} MB  "
                  f"{done/1e6/max(el,1e-6):.1f} MB/s  {el:.0f}s", flush=True)
    print(f"\n完成，用时 {time.time()-t0:.0f}s，输出在 {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())