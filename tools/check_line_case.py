# -*- coding: utf-8 -*-
"""
check_line_case.py —— 用指定汉字拼一行，走界面同一条路径（dataURL），打印识别结果

用途：复现/回归「赖骏壕」这类具体案例，确认修复真的生效。
不是评测脚本，只做单例验证。

用法：
    python tools/check_line_case.py 赖骏壕 --gap 0.18
    python tools/check_line_case.py 轴玲 --seed 3
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import Api, Model, img_to_data_url      # noqa: E402
from eval_line import Split, make_line            # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", help="要拼成一行写的字，比如 赖骏壕")
    ap.add_argument("--gap", type=float, default=0.18, help="字距阈值（界面滑块）")
    ap.add_argument("--seed", type=int, default=0, help="同一批字里换一张样本")
    ap.add_argument("--task", default="auto", choices=["auto", "chinese", "latin"])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    chinese, latin = Split("chinese"), Split("latin")

    items = []
    missing = []
    for ch in args.text:
        for split in (chinese, latin):
            if ch in split.classes:
                items.append((split, split.classes.index(ch)))
                break
        else:
            missing.append(ch)
    if missing:
        raise SystemExit(f"测试集里没有这些字的类别：{''.join(missing)}")

    line, truth = make_line(items, rng)
    if line is None:
        raise SystemExit("拼行失败（测试集里缺样本）")

    rec = Api.__new__(Api)
    rec.chinese = Model("chinese")
    rec.latin = Model("latin")

    # 和界面完全一样：dataURL 进、dict 出
    res = rec.predict_line(img_to_data_url(line), args.task, args.gap)
    print(f"真值：{truth}")
    print(f"识别：{res.get('text','')}   用时 {res.get('elapsed')} ms")
    for i, c in enumerate(res.get("chars", [])):
        alt = c.get("alt") or {}
        print(f"  [{i}] {c['best']}  模型={c['model']}  置信度={c['conf']:.3f}"
              f"  另一模型={alt.get('best')}({alt.get('conf', 0):.3f})"
              f"  候选={[(ch, round(p, 2)) for ch, p in c['top'][:3]]}")


if __name__ == "__main__":
    main()