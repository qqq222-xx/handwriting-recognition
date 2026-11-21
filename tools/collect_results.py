# -*- coding: utf-8 -*-
"""
collect_results.py —— 把所有评估记录汇总成一张对比表

用途：
    答辩材料、文档 05 的评估章节、以及角色 C 的评估表都要"每个数字有出处"。
    这个脚本扫 models/eval_*.json，读出指标和模型组合，按时间排好。

用法：
    python tools/collect_results.py
    python tools/collect_results.py --markdown   # 输出 Markdown 表格，便于贴进文档
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
MODELS = ROOT / "models"


def load_one(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"file": p.name, "error": str(e)[:40]}
    return {
        "file": p.name,
        "model": d.get("model", "?"),
        "tta": "开" if d.get("tta") else "关",
        "top1": d.get("top1"),
        "top5": d.get("top5"),
        "char_acc": d.get("char_acc"),
        "balanced": d.get("balanced"),
        "seconds": d.get("seconds"),
        "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%m-%d %H:%M"),
    }


def fmt(v, pct=True):
    if v is None:
        return "—"
    return f"{v*100:.2f}%" if pct else str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    rows = [load_one(p) for p in sorted(MODELS.glob("eval_*.json"))]
    rows = [r for r in rows if "error" not in r]
    rows.sort(key=lambda r: (r["mtime"], r["file"]))

    if args.markdown:
        print("| 记录文件 | 模型组合 | TTA | top1 | top5 | 字符级 | 逐类平均 |")
        print("| --- | --- | :---: | ---: | ---: | ---: | ---: |")
        for r in rows:
            print(f"| `{r['file']}` | {r['model']} | {r['tta']} | "
                  f"{fmt(r['top1'])} | {fmt(r['top5'])} | "
                  f"{fmt(r['char_acc'])} | {fmt(r['balanced'])} |")
        return

    w = max(len(r["model"]) for r in rows) if rows else 10
    head = (f"{'记录文件':<30}{'TTA':^5}{'top1':>9}{'top5':>9}{'字符级':>9}"
            f"{'逐类':>9}  {'模型组合':<{w}}")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['file']:<30}{r['tta']:^5}{fmt(r['top1']):>9}"
              f"{fmt(r['top5']):>9}{fmt(r['char_acc']):>9}"
              f"{fmt(r['balanced']):>9}  {r['model']:<{w}}")

    print()
    if rows:
        best = max((r for r in rows if r["top1"] is not None),
                   key=lambda r: r["top1"], default=None)
        if best:
            print(f"最高 top1：{fmt(best['top1'])}  ←  {best['model']}  ({best['file']})")
        bestc = max((r for r in rows if r["char_acc"] is not None),
                    key=lambda r: r["char_acc"], default=None)
        if bestc:
            print(f"最高字符级：{fmt(bestc['char_acc'])}  ←  {bestc['model']}  ({bestc['file']})")


if __name__ == "__main__":
    main()