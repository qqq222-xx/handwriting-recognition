# -*- coding: utf-8 -*-
"""
segment.py —— 把一整行手写切成一个个字

整句识别的第一步不是模型，而是“切字”：
把画板上写的一行字，按空隙切成若干个单字图，再逐字送进识别模型。

做法是经典的行切分（projection profile，投影法）：
    1. 先按行方向找墨迹范围，把上下的空白裁掉；
    2. 统计每一列有没有墨迹；
    3. 连续有墨迹的列算一个“块”，块与块之间的空隙就是字间距；
    4. 空隙太小的（提笔、笔画断开）合并成同一个字；
    5. 太窄的碎块（比如“氵”被单独写出来）并到旁边的字里；
    6. 太宽的块再按中间的空隙拆开（两个连在一起的字）。

注意：切分永远不可能 100% 正确。
比如“江”的“氵”和“工”之间的空隙，可能比两个相邻汉字之间的空隙还大。
所以界面里留了一个“字间距”滑块，用户可以自己微调；认错的字也能手动改。
"""

from typing import List

import numpy as np
from PIL import Image


def ink_mask(img: Image.Image, threshold: int = 100) -> np.ndarray:
    """
    把图片转成“有墨迹 / 没墨迹”的布尔矩阵。

    参数:
        img:       任意手写图片（白底黑字或黑底白字都行）
        threshold: 灰度低于这个值算墨迹
    返回:
        形状 (H, W) 的 bool 数组，True 表示这里有笔画
    """
    gray = np.asarray(img.convert("L"), dtype=np.uint8)

    # 黑底白字的图要反色，统一成“黑的才是墨”。
    # 这里看的是四条边框而不是全图平均：字写得粗、裁得紧时全图平均会被墨迹拉低，
    # 用均值判断会把白底黑字的图误当成黑底，结果是整块字都认反。
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) < 127:
        gray = 255 - gray

    return gray < threshold


def _runs(flags: np.ndarray, merge_gap: int = 0) -> List[tuple]:
    """
    找出布尔数组里所有连续为 True 的区间。

    参数:
        flags:     一维布尔数组（某一列/某一行有没有墨迹）
        merge_gap: 间隔不超过这么多列/行的两段，直接合并成一段
    返回:
        [(start, end), ...] 闭区间列表
    """
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []

    runs = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev - 1 <= merge_gap:
            prev = i                      # 空隙很小，接着算同一段
        else:
            runs.append((start, prev))    # 空隙够大，断开
            start = prev = i
    runs.append((start, prev))
    return runs


def segment_line(img: Image.Image, gap_ratio: float = 0.18,
                 narrow_ratio: float = 0.32) -> List[Image.Image]:
    """
    把一行字切成若干单字图。

    参数:
        img:          画板导出的整行图片
        gap_ratio:    字间距阈值（相对字高）。越大越倾向于把东西并成一个字
        narrow_ratio: 宽度小于“字高 × 该比例”的碎块会被并到旁边的字里
    返回:
        PIL 图片列表，从左到右
    """
    mask = ink_mask(img)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return []

    top, bottom = int(rows[0]), int(rows[-1]) + 1
    band = mask[top:bottom, :]
    height = bottom - top

    cols = band.any(axis=0)
    merge_gap = max(1, int(round(gap_ratio * height)))
    runs = _runs(cols, merge_gap=merge_gap)
    if not runs:
        return []

    # ---- 第 1 步：把太窄的碎块并到相邻的字里 ----
    narrow_width = max(2.0, narrow_ratio * height)
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        width = end - start + 1
        prev_width = merged[-1][1] - merged[-1][0] + 1
        # 当前这块很窄，而且和上一块离得不远 -> 认为是同一个字的偏旁
        if width < narrow_width and (start - merged[-1][1]) <= merge_gap * 1.6:
            merged[-1][1] = end
        elif prev_width < narrow_width and (start - merged[-1][1]) <= merge_gap * 1.6:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    # ---- 第 2 步：把太宽的块从中间的空隙拆开（两个连写的字）----
    final = []
    for start, end in merged:
        final.extend(_split_wide(band, start, end, height, gap_ratio))

    # ---- 第 3 步：按区间裁出单字图 ----
    # 关键：每块四周留一点边距（约字高的 8%）。
    # 为什么不贴着墨迹裁？
    #   笔画边缘有抗锯齿的灰色过渡带，按“灰色 < 100 才算墨”去裁会把它削掉，
    #   字看起来变“瘦”了，和训练集（保留灰边）的分布不一致，
    #   实测中会把 A 认成 4、Y 认成 2、V 认成 7。
    #   留边距之后，prepare_image 会按“非零像素”自己精确裁，灰边就保住了。
    pad = max(1, int(round(0.08 * height)))
    crops = []
    for start, end in final:
        x0 = max(0, start - pad)
        x1 = min(img.width, end + 1 + pad)
        y0 = max(0, top - pad)
        y1 = min(img.height, bottom + pad)
        crops.append(img.crop((x0, y0, x1, y1)))
    return crops


def _split_wide(band: np.ndarray, start: int, end: int, height: int,
                gap_ratio: float) -> List[list]:
    """
    一个块如果明显比字高宽（超过 1.7 倍），就在内部最空的列位置拆开，递归处理。

    参数:
        band:      整行的墨迹矩阵（已裁到墨迹上下边界）
        start,end: 这一块的列区间（闭区间）
        height:    字高，用来判断“宽不宽”
        gap_ratio: 字间距阈值
    返回:
        若干个 [start, end] 区间
    """
    width = end - start + 1
    if width <= 1.7 * height:
        return [[start, end]]

    # 统计区间内每一列的墨迹强度，找最空的位置
    profile = band[:, start:end + 1].sum(axis=0).astype(float)
    if profile.sum() <= 0:
        return [[start, end]]

    # 只允许在中间 80% 的范围里切，避免切出很小的边角
    lo = int(width * 0.25)
    hi = int(width * 0.75)
    if hi <= lo:
        return [[start, end]]

    cut = lo + int(np.argmin(profile[lo:hi]))
    # 切点附近必须是真的有缝隙，否则就是硬切笔画，宁可不切
    if profile[max(0, cut - 1):cut + 2].min() > 0.02 * height:
        return [[start, end]]

    left = [start, start + cut - 1]
    right = [start + cut, end]
    return _split_wide(band, left[0], left[1], height, gap_ratio) + \
        _split_wide(band, right[0], right[1], height, gap_ratio)


def segment_page(img: Image.Image, gap_ratio: float = 0.18) -> List[List[Image.Image]]:
    """
    多行切分：先按行切开，再对每一行调用 segment_line。

    参数:
        img:       整张纸的图片
        gap_ratio: 同 segment_line
    返回:
        [[第一行各字], [第二行各字], ...]
    """
    mask = ink_mask(img)
    rows = mask.any(axis=1)
    if not rows.any():
        return []

    ink_rows = np.flatnonzero(rows)
    height_hint = int(ink_rows[-1] - ink_rows[0]) + 1
    # 行与行之间的空隙通常很大；这里用“字高的一半”当作分行的门槛
    line_runs = _runs(rows, merge_gap=max(2, height_hint // 12))

    lines = []
    for top, bottom in line_runs:
        piece = img.crop((0, top, img.width, bottom + 1))
        chars = segment_line(piece, gap_ratio)
        if chars:
            lines.append(chars)
    return lines
