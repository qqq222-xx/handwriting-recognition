# -*- coding: utf-8 -*-
"""
recognize.py —— 手写识别小界面

双击运行（或在命令行执行 python recognize.py）后：
  * 左边白色画板用鼠标写一个字/数字/字母；
  * 右边同时给出「数字字母模型」和「汉字模型」的前 5 个候选；
  * 也可以点“打开图片”识别一张现成的白底黑字图片。

注意：必须先运行过 prepare_data.py 和 train.py，models/ 里有模型才能识别。
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tkinter import Tk, Canvas, Frame, Label, Button, StringVar, Toplevel, filedialog

from common import CharCNN, IMG_SIZE, prepare_image

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATASET = ROOT / "dataset"

# 画板尺寸（像素）
CANVAS_SIZE = 420
# 画笔粗细
BRUSH = 18


def load_model(task: str):
    """
    加载某个任务的模型、类别表和输入尺寸。

    参数:
        task: "latin" 或 "chinese"
    返回:
        (model, classes, size) —— 模型不存在时返回 (None, None, IMG_SIZE)
    """
    path = MODELS / f"{task}_cnn.pt"
    if not path.exists():
        return None, None, IMG_SIZE

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = CharCNN(len(ckpt["classes"]), width=int(ckpt.get("width", 32)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()          # 推理模式
    # 尺寸跟着模型文件走：旧模型是 32，新模型可能是 48
    size = int(ckpt.get("input_size", IMG_SIZE))
    return model, ckpt["classes"], size


def strokes_to_image(strokes) -> Image.Image:
    """
    把画板上的笔画画成一张白底黑字的大图。

    这里只负责“画出来”，裁剪/缩放/居中全部交给 common.prepare_image，
    保证和训练、主界面（app.py）走的是同一套预处理。

    参数:
        strokes: [(x0, y0, x1, y1), ...] 每一段线
    返回:
        PIL 灰度图（白底黑字，尺寸为画板大小）
    """
    big = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)   # 白底
    draw = ImageDraw.Draw(big)
    for x0, y0, x1, y1 in strokes:
        draw.line((x0, y0, x1, y1), fill=0, width=BRUSH)    # 黑笔
    return big


@torch.no_grad()
def predict(model, classes, img: Image.Image, size: int, k: int = 5):
    """
    用单个模型预测，返回 [(类别, 概率), ...] 共 k 个。

    参数:
        model:   CharCNN
        classes: 类别表
        img:     任意手写图片（白底黑字或黑底白字都行）
        size:    模型训练时的输入边长（从模型文件里读）
        k:       返回前 k 个候选
    """
    # 和训练完全一致的预处理：灰度 -> 反色 -> 裁白边 -> 等比缩放 -> 居中
    tensor = prepare_image(img, size=size, body=int(round(size * 0.83)))
    logits = model(tensor)
    probs = F.softmax(logits, dim=1)[0]
    top = probs.topk(min(k, len(classes)))
    return [(classes[i], float(p)) for p, i in zip(top.values, top.indices)]


class App:
    """整个识别界面的状态与事件处理。"""

    def __init__(self, root: Tk):
        """构造函数：加载模型、搭界面。"""
        self.root = root
        root.title("手写识别 —— 数字 / 字母 / 汉字")
        root.resizable(False, False)

        self.latin_model, self.latin_classes, self.latin_size = load_model("latin")
        self.chinese_model, self.chinese_classes, self.chinese_size = load_model("chinese")

        # 当前笔画缓存：每段 (x0,y0,x1,y1)
        self.strokes = []
        self.last_xy = None

        self._build_ui()

    def _build_ui(self) -> None:
        """搭界面：左边画板，右边结果栏。"""
        left = Frame(self.root, padx=12, pady=12)
        left.pack(side="left")

        self.canvas = Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE,
                             bg="white", cursor="pencil",
                             highlightthickness=1, highlightbackground="#888")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        btns = Frame(left)
        btns.pack(fill="x", pady=(8, 0))
        Button(btns, text="识别 (Enter)", width=12, command=self.recognize).pack(side="left")
        Button(btns, text="清空", width=8, command=self.clear).pack(side="left", padx=6)
        Button(btns, text="打开图片…", width=10, command=self.open_image).pack(side="left")

        right = Frame(self.root, padx=12, pady=12)
        right.pack(side="left", fill="both", expand=True)

        # 两个结果面板：数字字母 / 汉字
        self.latin_title = StringVar(value=self._title("数字·字母", self.latin_model,
                                                       len(self.latin_classes or [])))
        self.chinese_title = StringVar(value=self._title("汉字", self.chinese_model,
                                                         len(self.chinese_classes or [])))

        Label(right, textvariable=self.latin_title, font=("Microsoft YaHei UI", 11, "bold"),
              anchor="w").pack(fill="x")
        self.latin_box = Label(right, text="—", font=("Consolas", 15), justify="left",
                               anchor="nw", width=24, height=7, relief="groove",
                               bg="#fafafa", padx=8, pady=6)
        self.latin_box.pack(fill="x", pady=(2, 12))

        Label(right, textvariable=self.chinese_title, font=("Microsoft YaHei UI", 11, "bold"),
              anchor="w").pack(fill="x")
        self.chinese_box = Label(right, text="—", font=("Microsoft YaHei UI", 22),
                                 justify="left", anchor="nw", width=14, height=7,
                                 relief="groove", bg="#fafafa", padx=8, pady=6)
        self.chinese_box.pack(fill="x", pady=(2, 12))

        self.status = StringVar(value="在左边画一个字符，然后点“识别”或按 Enter。")
        Label(right, textvariable=self.status, fg="#666", wraplength=260,
              justify="left").pack(fill="x")

        self.root.bind("<Return>", lambda _e: self.recognize())

    @staticmethod
    def _title(name: str, model, n: int) -> str:
        """生成面板标题，模型没加载时提示原因。"""
        if model is None:
            return f"{name}：模型未训练（先运行 train.py --task ...）"
        return f"{name}：Top-5（共 {n} 类）"

    # ---------- 画板事件 ----------

    def on_press(self, event) -> None:
        """鼠标按下：记录起点。"""
        self.last_xy = (event.x, event.y)

    def on_drag(self, event) -> None:
        """鼠标拖动：连成一段线并画出来。"""
        if self.last_xy is None:
            return
        x0, y0 = self.last_xy
        self.canvas.create_line(x0, y0, event.x, event.y,
                                fill="black", width=BRUSH,
                                capstyle="round", smooth=True)
        self.strokes.append((x0, y0, event.x, event.y))
        self.last_xy = (event.x, event.y)

    def on_release(self, _event) -> None:
        """鼠标松开：结束当前一笔。"""
        self.last_xy = None

    def clear(self) -> None:
        """清空画板和结果。"""
        self.canvas.delete("all")
        self.strokes.clear()
        self.latin_box.config(text="—")
        self.chinese_box.config(text="—")
        self.status.set("已清空，重新写一个字符吧。")

    def recognize(self) -> None:
        """把画板内容转成图，分别喂给两个模型。"""
        if not self.strokes:
            self.status.set("画板是空的，先写点什么。")
            return
        img = strokes_to_image(self.strokes)
        self._show_predictions(img)

    # ---------- 图片输入 ----------

    def open_image(self) -> None:
        """选择一张图片文件，转成白字黑底后识别。"""
        path = filedialog.askopenfilename(
            title="选择一张手写图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.gif"), ("所有文件", "*.*")])
        if not path:
            return

        # 反色、裁边、缩放都交给 prepare_image（在 predict 里统一做）
        img = Image.open(path).convert("L")
        self._show_predictions(img)

    # ---------- 结果显示 ----------

    def _show_predictions(self, img: Image.Image) -> None:
        """对两个模型分别推理，把 Top-5 写进右侧面板。"""
        lines = []

        if self.latin_model is not None:
            res = predict(self.latin_model, self.latin_classes, img, self.latin_size)
            lines.append("  ".join(f"{c}:{p*100:.0f}%" for c, p in res))
            self.latin_box.config(text="\n".join(
                f"{i+1}. {c}   {p*100:5.1f}%" for i, (c, p) in enumerate(res)))
        else:
            self.latin_box.config(text="（未训练）")

        if self.chinese_model is not None:
            res = predict(self.chinese_model, self.chinese_classes, img, self.chinese_size)
            self.chinese_box.config(text="   ".join(
                f"{c}{p*100:.0f}%" for c, p in res))
        else:
            self.chinese_box.config(text="（未训练）")

        self.status.set("识别完成。写得不满意就点“清空”重来。")


def main() -> None:
    """程序入口：创建窗口并进入事件循环。"""
    root = Tk()
    try:
        # Windows 高 DPI 下文字更清晰（失败也不影响运行）
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
