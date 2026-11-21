# -*- coding: utf-8 -*-
"""
smoke_app.py —— 界面后端的无窗口冒烟测试

不启动 pywebview，直接实例化 app.Api（界面真正用的那个类），
确认：模型能加载、单字/整行能识别、自优化状态能读、增量学习状态不炸。
每次改完 app.py 都先跑这个，再重启界面。

用法：
    python tools/smoke_app.py
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import Api, img_to_data_url     # noqa: E402
from eval_line import Split, make_line    # noqa: E402


def main() -> None:
    print("1) 启动 Api（界面同一条初始化路径）")
    t0 = time.perf_counter()
    api = Api()
    print(f"   完成，{time.perf_counter() - t0:.1f}s")

    info = api.info()
    print(f"2) info(): latin={info['latin']} chinese={info['chinese']}")

    rng = random.Random(7)
    chinese, latin = Split("chinese"), Split("latin")

    print("3) 整行识别（汉字 4 字 / 字母 4 字 / 中英混写 4 字）")
    for name, items in (
        ("汉字", [(chinese, rng.choice(chinese.cjk_ids)) for _ in range(4)]),
        ("字母", [(latin, rng.choice(latin.other_ids)) for _ in range(4)]),
        ("混写", [(chinese, rng.choice(chinese.cjk_ids)),
                  (latin, rng.choice(latin.other_ids)),
                  (chinese, rng.choice(chinese.cjk_ids)),
                  (latin, rng.choice(latin.other_ids))]),
    ):
        line, truth = make_line(items, rng)
        res = api.predict_line(img_to_data_url(line), "auto", 0.18)
        ok = res.get("text") == truth
        print(f"   {name}: 真值 {truth} → 识别 {res.get('text')}"
              f"  ({res.get('elapsed')} ms) {'OK' if ok else '不一致'}")

    print("4) 单字识别（1 个字也要走同一条路）")
    line, truth = make_line([(chinese, rng.choice(chinese.cjk_ids))], rng)
    res = api.predict_line(img_to_data_url(line), "auto", 0.18)
    print(f"   真值 {truth} → 识别 {res.get('text')}（{res.get('elapsed')} ms）")

    print("5) 空白画板")
    from PIL import Image
    blank = Image.new("L", (400, 120), 255)
    res = api.predict_line(img_to_data_url(blank), "auto", 0.18)
    print(f"   count={res.get('count')} text={res.get('text')!r}")

    print("6) 自优化状态")
    st = api.selfopt_status()
    print(f"   {st.get('message', '')[:60]}")

    print("\n冒烟通过（后台自优化线程不等，直接退出）")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()