# -*- coding: utf-8 -*-
"""
eval_line.py —— 整行识别（多字连写）离线评测

为什么要有这个脚本？
    界面上「写一整行字」走的是 segment_line 切分 + 两个模型 + 一堆语境规则，
    这条链路以前从来没有量化过：改一条规则，只能靠手写几个字目测「好像好一点」。
    这个脚本把测试集的真实字图拼成多字行，端到端跑生产代码（app.Api 那一份，
    不是复制品），输出 逐字准确率 / 整行准确率 / 切分失败率，并且能逐条关掉
    语境规则做消融，回答「这条规则到底值多少分」。

口径：
    逐字准确率  —— 按位置比对，缺字、多字都算错
    整行准确率  —— 整行完全正确才算对（界面「一句话全对」的概率）
    切分失败率  —— 切出来的块数和真实字数不一致的行占比

用法：
    python tools/eval_line.py                          # 全部规则，三类行各 60 行
    python tools/eval_line.py --lines 100 --kinds chinese,latin,mixed
    python tools/eval_line.py --ablate none            # 关掉所有语境规则（基线）
    python tools/eval_line.py --ablate none,ctx        # 只开整行语境
    python tools/eval_line.py --no-tta                 # 关 TTA，快 5 倍，数字会低一点
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1] / "手写识别训练集"
sys.path.insert(0, str(ROOT))

from app import Api, Model            # noqa: E402  生产代码，不是复制品
from common import load_classes       # noqa: E402

DATA = ROOT / "dataset"
IMG = 48
# 测试集里存的是「黑底白字」，拼字画板要「白底黑字」，所以贴之前先反色
PAD = 8


# ----------------------------------------------------------------------
# 数据集
# ----------------------------------------------------------------------

class Split:
    """一个子任务的测试集：类别表 + 图片 + 标签 + 每类的样本下标。"""

    def __init__(self, name: str):
        self.name = name
        d = DATA / name
        self.classes = load_classes(d)
        self.images = np.load(d / "test_images.npy", mmap_mode="r")
        self.labels = np.load(d / "test_labels.npy")
        self.by_label: dict[int, list[int]] = {}
        for i, y in enumerate(self.labels):
            self.by_label.setdefault(int(y), []).append(i)
        self.cjk_ids = [i for i, ch in enumerate(self.classes)
                        if Api._is_cjk(ch)]
        self.other_ids = [i for i, ch in enumerate(self.classes)
                          if not Api._is_cjk(ch)]

    def pick(self, label_id: int, rng: random.Random) -> Image.Image:
        """按类别下标随机取一张图，返回白底黑字的 PIL 图。"""
        idxs = self.by_label.get(label_id)
        if not idxs:
            return None
        arr = np.asarray(self.images[rng.choice(idxs)])
        return Image.fromarray((255 - arr).astype(np.uint8), mode="L")


# ----------------------------------------------------------------------
# 造整行图
# ----------------------------------------------------------------------

def _realistic_tile(img: Image.Image, pen_h: int, pen: float) -> Image.Image:
    """
    把数据集里的 48×48 字图改造成「鼠标手写」的样子。

    为什么需要这一步？
        数据集的字是 NIST 扫描件归一化来的，48×48 图上笔画宽度约占字高 16.7%
        （README 实测：笔画半宽中位数 4 像素）。
        而用户在画板上写字，笔宽是字高的 8%（app.py 里 pen width = 字高×8%），
        归一化到 48×48 之后笔画只剩一半粗——分布明显偏细。
        实测这就是「赖骏壕」里「骏」被认成 M 的直接原因：
        汉字模型在细笔画上退化，吐出 ASCII 类（它的 3755 个类里混了 171 个 ASCII）。

    做法：
        先按 pen_h 放大（保持笔画比例不变），再对黑字做形态学腐蚀把笔画变细，
        得到约等于真实笔宽的图。--erode 0.08 大约对应 8% 字高的笔宽。

    参数:
        img:    白底黑字的字图（已裁到墨迹边界）
        pen_h:  放大后的字高（画板上的真实字高，默认 160）
        pen:    笔画调整量，正=加粗 负=变细 0=不变（核大小 = |pen|*pen_h）
    返回:
        改造后的 PIL 图
    """
    w = max(1, int(round(img.width * pen_h / max(img.height, 1))))
    big = img.resize((w, pen_h), Image.LANCZOS)
    big = big.point(lambda v: 0 if v < 128 else 255)      # 二值化成纯黑白
    if pen:
        k = max(1, int(round(abs(pen) * pen_h)))
        if k % 2 == 0:
            k += 1
        # 白底黑字：MinFilter 让黑色扩张（加粗），MaxFilter 让黑色收缩（变细）
        big = big.filter(ImageFilter.MinFilter(k) if pen > 0
                         else ImageFilter.MaxFilter(k))
    return big


def make_line(items: list[tuple[Split, int]], rng: random.Random,
              gap: int = 12, pen_h: int = 0, pen: float = 0.0
              ) -> tuple[Image.Image, str]:
    """
    把若干个字横着贴成一行，模拟用户写在画板上的一行字。

    关键细节：先按墨迹裁掉每张图四周的空白，再按「墨迹之间的空隙」贴。
    为什么不直接贴 48×48 的原图？
        原图四周有空白，贴出来两字的墨迹间距会变成 空白+gap+空白，
        和用户实际写字时的字距对不上，切分会被严重高估（实测切分失败率虚高到 40%）。
        按墨迹贴之后，字与字之间的空隙才是真正的字距，同一个字内部的空隙
        （比如「演」的 氵 和 寅）也保持数据集原样，切分难度和真实使用一致。

    参数:
        items: [(数据集, 类别下标), ...] 每个元素是一个字
        gap:   两个字墨迹之间的空隙像素（画板上的字距，默认 12）
        pen_h: >0 时进入「真实手写」模式，把字放大到 pen_h 像素高
        pen:   真实手写模式下的笔画调整量（见 _realistic_tile）
    返回:
        (整行 PIL 图, 真值字符串)
    """
    tiles = []
    text = ""
    for split, label_id in items:
        img = split.pick(label_id, rng)
        if img is None:
            continue
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        if pen_h > 0:
            img = _realistic_tile(img, pen_h, pen)
        tiles.append(img)
        text += split.classes[label_id]
    if not tiles:
        return None, ""

    scale = pen_h / IMG if pen_h > 0 else 1.0
    gap = int(round(gap * scale))
    gaps = [max(4, gap + rng.randint(-3, 3)) for _ in range(len(tiles) - 1)]
    width = sum(t.width for t in tiles) + sum(gaps) + 2 * PAD
    height = max(t.height for t in tiles) + 2 * PAD
    canvas = Image.new("L", (width, height), 255)

    x = PAD
    for i, tile in enumerate(tiles):
        y = (height - tile.height) // 2 + rng.randint(-2, 2)
        y = max(0, min(height - tile.height, y))
        canvas.paste(tile, (x, y))
        x += tile.width + (gaps[i] if i < len(gaps) else 0)
    return canvas, text


def build_cases(rng: random.Random, kinds: list[str], per_kind: int,
                latin: Split, chinese: Split,
                min_chars: int = 3, max_chars: int = 6,
                pen_h: int = 0, pen: float = 0.0) -> list[dict]:
    """按类别造评测用例：纯汉字行 / 纯字母数字行 / 中英混写行。"""
    cases = []
    for kind in kinds:
        for _ in range(per_kind):
            n = rng.randint(min_chars, max_chars)
            if kind == "chinese":
                items = [(chinese, rng.choice(chinese.cjk_ids)) for _ in range(n)]
            elif kind == "latin":
                items = [(latin, rng.choice(latin.other_ids)) for _ in range(n)]
            else:  # mixed：一半汉字一半字母数字，模拟「A4纸」「第3章」
                items = []
                for pos in range(n):
                    if rng.random() < 0.5:
                        items.append((chinese, rng.choice(chinese.cjk_ids)))
                    else:
                        items.append((latin, rng.choice(latin.other_ids)))
            line, truth = make_line(items, rng, pen_h=pen_h, pen=pen)
            if line is None:
                continue
            cases.append({"kind": kind, "img": line, "truth": truth})
    return cases


# ----------------------------------------------------------------------
# 规则消融
# ----------------------------------------------------------------------

def apply_ablation(names: list[str]) -> list[str]:
    """
    把指定的语境规则替换成空操作，返回实际关掉的规则名。

    names 里出现 "none" 表示全关（纯「单字选模型」基线）。
    """
    all_rules = {"ctx": "_apply_context", "cjk": "_prefer_cjk",
                 "digits": "_prefer_digits"}
    if "none" in names:
        names = list(all_rules)
    seen = set()
    off = []
    for key in names:
        if key in seen:
            continue
        seen.add(key)
        attr = all_rules.get(key)
        if not attr:
            continue
        if key == "digits":
            # _prefer_digits 是就地修改、返回 None
            setattr(Api, attr, classmethod(lambda cls, picks, tops: None))
        elif key == "ctx":
            setattr(Api, attr, staticmethod(lambda picks, tops, task: picks))
        else:  # cjk
            setattr(Api, attr, staticmethod(lambda picks, tops: picks))
        off.append(key)
    return off


# ----------------------------------------------------------------------
# 跑评测
# ----------------------------------------------------------------------

def run(cases: list[dict], task: str, gap_ratio: float, tta: bool,
        show_errors: int = 8, chinese_models: list = None) -> dict:
    rec = Api.__new__(Api)                    # 不跑 __init__，免得触发后台自优化
    rec.chinese = Model("chinese")
    rec.latin = Model("latin")

    # --chinese-models：把中文模型换成指定的一批（等权集成）
    if chinese_models:
        import torch as _t
        from common import model_from_ckpt as _mfc
        nets, names, paths = [], [], []
        for mp in chinese_models:
            _ck = _t.load(mp, map_location="cpu", weights_only=False)
            _net = _mfc(_ck)
            _net.load_state_dict(_ck["state_dict"])
            _net.to(rec.chinese.device).eval()
            if not nets:
                rec.chinese.classes = _ck["classes"]
                rec.chinese.size = int(_ck.get("input_size", 48))
                rec.chinese.body = int(round(rec.chinese.size * 0.83))
            nets.append(_net)
            names.append(Path(mp).name)
            paths.append(Path(mp))
        rec.chinese.models = nets
        rec.chinese.model = nets[0]
        rec.chinese.model_names = names
        rec.chinese.model_paths = paths
        rec.chinese.weights = [1.0 / len(nets)] * len(nets)
        print(f"  中文模型已替换为 {len(nets)} 个：{', '.join(names)}")
    print(f"  模型：chinese={'就绪' if rec.chinese.ready else '缺失'}"
          f" / latin={'就绪' if rec.latin.ready else '缺失'}"
          f"  (latin {len(rec.latin.models)} 个成员, chinese {len(rec.chinese.models)} 个)")

    stat = {k: {"lines": 0, "chars": 0, "char_ok": 0, "line_ok": 0, "seg_bad": 0}
            for k in ("chinese", "latin", "mixed")}
    ascii_steal = {"chars": 0, "cjk_truth": 0, "stolen": 0}
    errors = []
    elapsed = []

    for case in cases:
        res = rec.recognize_line_image(case["img"], task=task,
                                       gap_ratio=gap_ratio, embed_crops=False)
        elapsed.append(float(res.get("elapsed", 0.0)))
        pred = res.get("text", "")
        truth = case["truth"]
        s = stat[case["kind"]]
        s["lines"] += 1
        s["chars"] += len(truth)
        for i, ch in enumerate(truth):
            if i < len(pred) and pred[i] == ch:
                s["char_ok"] += 1

        # 统计「汉字真值被判成非汉字」的次数——这就是 ASCII 抢位（骏→M）的量化指标
        for i, ch in enumerate(truth):
            if not Api._is_cjk(ch):
                continue
            ascii_steal["cjk_truth"] += 1
            if i < len(pred) and pred[i] and not Api._is_cjk(pred[i]):
                ascii_steal["stolen"] += 1

        if pred == truth:
            s["line_ok"] += 1
        if len(pred) != len(truth):
            s["seg_bad"] += 1
        if pred != truth and len(errors) < show_errors:
            errors.append((case["kind"], truth, pred, res.get("chars", [])))

    total = {"lines": 0, "chars": 0, "char_ok": 0, "line_ok": 0, "seg_bad": 0}
    for s in stat.values():
        for k in total:
            total[k] += s[k]

    return {"stat": stat, "total": total, "errors": errors, "elapsed": elapsed,
            "ascii_steal": ascii_steal}


def fmt(report: dict, kinds: list[str]) -> str:
    lines = []
    head = f"{'行类型':<10}{'行数':>5}{'逐字准确率':>12}{'整行全对':>12}{'切分失败':>10}"
    lines.append(head)
    lines.append("-" * len(head.encode("gbk")))
    for kind in kinds:
        s = report["stat"][kind]
        if not s["lines"]:
            continue
        lines.append(f"{kind:<10}{s['lines']:>5}"
                     f"{s['char_ok'] / max(1, s['chars']) * 100:>11.2f}%"
                     f"{s['line_ok'] / s['lines'] * 100:>11.2f}%"
                     f"{s['seg_bad'] / s['lines'] * 100:>9.1f}%")
    t = report["total"]
    lines.append("-" * len(head.encode("gbk")))
    lines.append(f"{'合计':<10}{t['lines']:>5}"
                 f"{t['char_ok'] / max(1, t['chars']) * 100:>11.2f}%"
                 f"{t['line_ok'] / t['lines'] * 100:>11.2f}%"
                 f"{t['seg_bad'] / t['lines'] * 100:>9.1f}%")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="整行识别离线评测")
    ap.add_argument("--lines", type=int, default=60, help="每类行数（默认 60）")
    ap.add_argument("--kinds", default="chinese,latin,mixed",
                    help="行类型，逗号分隔：chinese,latin,mixed")
    ap.add_argument("--min-chars", type=int, default=3, help="每行最少几个字（默认 3）")
    ap.add_argument("--max-chars", type=int, default=6, help="每行最多几个字（默认 6）")
    ap.add_argument("--task", default="auto", choices=["auto", "chinese", "latin"],
                    help="识别模式，默认 auto（界面上不选语言时的行为）")
    ap.add_argument("--gap", type=float, default=0.18, help="字间距阈值（界面上那个滑块）")
    ap.add_argument("--ablate", default="", help="关掉的规则：none / ctx / cjk / digits")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--no-tta", action="store_true", help="关掉 TTA（快 5 倍）")
    ap.add_argument("--no-auto-gap", action="store_true",
                    help="关掉自动字距（只按滑块值切一次）")
    ap.add_argument("--save", default="", help="把结果写成 json 的路径")
    ap.add_argument("--chinese-models", default="",
                    help="逗号分隔的中文模型路径列表，多个时按等权概率平均（集成）")
    ap.add_argument("--models-dir", default="",
                    help="换一个模型目录（里面要有 latin_cnn.pt / chinese_cnn.pt），"
                         "用于 A/B 对比不同模型，不动生产模型")
    ap.add_argument("--realistic", action="store_true",
                    help="真实手写模式：把字放大到画板字号并变细笔画，"
                         "模拟鼠标书写（复现「骏→M」这类分布偏移）")
    ap.add_argument("--pen-h", type=int, default=160,
                    help="真实手写模式下的字高像素（默认 160，约等于画板实际字高）")
    ap.add_argument("--pen", type=float, default=0.08,
                    help="真实手写模式下笔画腐蚀比例（默认 0.08 ≈ 8%% 字高的笔宽）")
    ap.add_argument("--ctx-unsure", type=float, default=None,
                    help="覆盖 Api.CTX_ALT_UNSURE（整行语境兜底档门槛）；设 1.0 等于关掉兜底档")
    ap.add_argument("--ctx-sure", type=float, default=None,
                    help="覆盖 Api.CTX_ALT_SURE（常规档门槛）")
    args = ap.parse_args()

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    off = apply_ablation([k.strip() for k in args.ablate.split(",") if k.strip()])

    if args.ctx_unsure is not None:
        Api.CTX_ALT_UNSURE = args.ctx_unsure
    if args.ctx_sure is not None:
        Api.CTX_ALT_SURE = args.ctx_sure
    if args.no_auto_gap:
        Api._auto_resegment = lambda self, img, gap, crops, all_tops, picks, task: \
            (crops, all_tops, picks)
    print(f"语境门槛：常规档 alt≥{Api.CTX_ALT_SURE} / 兜底档 conf<{Api.CTX_CONF_UNSURE}"
          f" 且 alt≥{Api.CTX_ALT_UNSURE}")

    # --models-dir：换模型目录做 A/B，不影响生产模型
    if args.models_dir:
        import app as app_mod
        app_mod.MODELS = Path(args.models_dir)
        print(f"模型目录已切换到：{args.models_dir}")

    rng = random.Random(args.seed)
    latin, chinese = Split("latin"), Split("chinese")
    cases = build_cases(rng, kinds, args.lines, latin, chinese,
                        min_chars=args.min_chars, max_chars=args.max_chars,
                        pen_h=args.pen_h if args.realistic else 0,
                        pen=args.pen if args.realistic else 0.0)

    print(f"用例：{len(cases)} 行  task={args.task}  gap_ratio={args.gap}"
          f"  tta={not args.no_tta}"
          + (f"  真实手写模式：字高 {args.pen_h}px，笔画调整 {args.pen:+.2f}"
             if args.realistic else "  合成行（数据集原图）"))
    print(f"关掉的规则：{off or '无（全部启用）'}")

    # --no-tta 时临时把推理函数换成 tta=False 的包装
    if args.no_tta:
        import app as app_mod
        orig = app_mod.Model.predict_many
        app_mod.Model.predict_many = lambda self, images, k=5, tta=True: \
            orig(self, images, k=k, tta=False)

    report = run(cases, args.task, args.gap, not args.no_tta,
                 chinese_models=[x.strip() for x in args.chinese_models.split(',') if x.strip()])
    print()
    print(fmt(report, kinds))

    st = report.get("ascii_steal") or {}
    if st.get("cjk_truth"):
        print(f"\nASCII 抢位：{st['stolen']}/{st['cjk_truth']} 个汉字被认成非汉字"
              f"（{st['stolen']/st['cjk_truth']*100:.2f}%）")

    el = sorted(report["elapsed"])
    if el:
        p95 = el[min(len(el) - 1, int(len(el) * 0.95))]
        print(f"\n单行耗时：均值 {sum(el) / len(el):.0f} ms，P95 {p95:.0f} ms"
              f"（含切分、双模型推理与自动字距）")

    if report["errors"]:
        print("\n前几条错例：")
        for kind, truth, pred, chars in report["errors"]:
            detail = " | ".join(
                f"{c['best']}({c['conf']:.2f},{c['model'][:2]},alt={c['alt']['best'] if c['alt'] else '-'}"
                f"{c['alt']['conf']:.2f})" if c["alt"] else f"{c['best']}({c['conf']:.2f})"
                for c in chars)
            print(f"  [{kind}] 真值 {truth} -> 识别 {pred}")
            print(f"          逐字 {detail}")

    if args.save:
        payload = {
            "task": args.task, "gap": args.gap, "tta": not args.no_tta,
            "ablate": off, "seed": args.seed, "kinds": kinds,
            "lines_per_kind": args.lines,
            "stat": {k: v for k, v in report["stat"].items()},
            "total": report["total"],
        }
        Path(args.save).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\n已保存：{args.save}")


if __name__ == "__main__":
    main()