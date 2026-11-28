# -*- coding: utf-8 -*-
"""
app.py —— 手写识别桌面软件（正式入口）

双击运行后打开一个像网页一样的小窗口，有两种模式：

    单字模式：写一个字，同时给出「数字·字母」和「汉字」两个模型的 Top-5；
    整句模式：写一整行，自动切字、逐字识别，拼成一句话。
               认错的字点一下就能改，改过的字会存下来供“学习”使用。

窗口由 pywebview 用系统自带的 WebView2 渲染，Python 只负责推理和存数据，
两边通过 window.pywebview.api 调用。

依赖：pip install pywebview torch pillow numpy
运行：python app.py
"""

import base64
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import webview
from PIL import Image

import selfopt as selfopt_mod
from common import (BODY, model_from_ckpt, pick_device, predict_probs_batch,
                    prepare_image)
from learn import (correction_label_counts, count_corrections, fine_tune,
                   label_allowed, save_correction)
from segment import segment_line

ROOT = Path(__file__).resolve().parent
UI = ROOT / "ui" / "index.html"
MODELS = ROOT / "models"
LEARN_STATE = ROOT / "userdata" / "learn_state.json"

# 攒够多少个“新改正”就自动在后台学习一次。
# 原来是 2 —— 改两个字就在后台跑一次完整微调，CPU 上要几分钟，
# 而且每次都覆盖 chinese_cnn.pt（只留一份 .prev 备份），风险太大。
# 提到 5：既能满足「改几个字就能学会个人写法」的使用预期，
# 又让每次学习的样本量足以稳住结果（少于 5 张时微调收益不明显）。
AUTO_EVERY = 5
# 自动学习时微调几轮。轮数越多越慢，3 轮在“学会这个人的写法”和“不把旧本事忘掉”之间比较稳
AUTO_EPOCHS = 3

# 「数字·字母」额外参与的模型（和主模型做概率平均）。
# 全量 EMNIST 训练出的主模型和每类封顶 8000 的老模型，错误分布互补：
# 完整测试集（68,405 张，开 TTA）上总体 top1 从 89.08% / 89.04% 提到 89.26%。
# 两者的具体权重不是写死的，由 selfopt.py 在后台用验证集自动挑选。
# 注意：用户一旦开始增量学习（改过字），就只用被微调过的主模型，
# 否则刚学到的个人写法会被老模型平均回去，学习效果被稀释。
# 汉字也试过两模型集成，但两个模型的错误高度重叠：最好的权重组合只比强模型
# 单干高 0.03 个百分点（McNemar z=0.73，不显著），所以汉字只保留一个主模型。
# 结论和完整数据见 README 的「汉字为什么没有做集成」。
EXTRA_MODELS = {"latin": ("latin_cnn_cap8000.pt",)}

# ----------------------------------------------------------------------
# 书写介质自适应：按笔画粗细自动选模型
# ----------------------------------------------------------------------
# 为什么需要这个？
#     数据集里的字是扫描件归一化来的，48×48 上墨迹占比中位数 5.5%；
#     而用户在画板上写字，笔宽是字高的 8%，归一化后墨迹占比中位数 13.0%。
#     汉字模型在粗笔画上会退化，把「骏」认成 M（3755 个类里混了 171 个 ASCII）。
#     实测：扫描件条件下原模型 98.4%、鼠标条件下只有 83.2%；
#     用粗笔画微调过的版本正好相反（97.9% / 92.8%）。
#     两者墨迹占比分布几乎不重叠（扫描件 P90 = 7.7%，鼠标 P10 = 9.6%），
#     所以按墨迹占比切换就能两种介质都拿到最好成绩。
ROUTE_INK_THRESHOLD = 0.09          # 墨迹占比超过它 → 判为鼠标手写
ROUTE_MODELS = {"chinese": ("chinese_cnn_stroke2.pt",)}


def load_learn_baseline() -> dict:
    """
    读取每个任务「上次学习时已经学到第几个改正样本」。

    为什么要记到磁盘？
        如果只记在内存里，关掉软件再打开就归零，
        用户以前攒下的改正样本会被当成新样本，反复触发学习。
    返回:
        {"latin": int, "chinese": int}；文件不存在时都是 0
    """
    try:
        data = json.loads(LEARN_STATE.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    return {task: int(data.get(task, 0)) for task in ("latin", "chinese")}


def save_learn_baseline(baseline: dict) -> None:
    """把「已经学到第几个样本」写回磁盘（失败不影响识别，只是下次会多学一遍）。"""
    try:
        LEARN_STATE.parent.mkdir(parents=True, exist_ok=True)
        LEARN_STATE.write_text(json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        print(f"[学习状态] 保存失败：{exc}", flush=True)


class Model:
    """
    一个加载好的识别模型 + 它需要的预处理参数。

    为什么要单独包一层？
        48x48 和 32x32 的模型预处理不一样（缩放尺寸、留白比例都不同），
        把 size/body 和模型绑在一起，就不会出现“用 32 的参数喂 48 的模型”。
    """

    def __init__(self, task: str):
        """
        从 models/<task>_cnn.pt 加载模型。

        参数:
            task: latin / chinese
        """
        self.task = task
        self.model = None
        self.models = []          # 参与概率平均的所有网络
        self.model_names = []     # 实际加载成功的模型文件名（用于核对集成实测值）
        self.model_paths = []     # 对应的文件路径（自优化判断模型有没有变）
        self.weights = []         # 每个模型的融合权重，和 models 一一对应
        self.route_models = []    # 粗笔画专用模型（鼠标手写），按墨迹占比切换
        self.route_names = []
        self.classes = []
        self.size = 48
        self.body = BODY
        self.test_acc = 0.0
        self.device = pick_device()

        path = MODELS / f"{task}_cnn.pt"
        if not path.exists():
            return

        # 主模型 + 可选的额外模型（见 EXTRA_MODELS）。
        # 只有还没收集任何改字样本时才启用额外模型：增量学习微调的是主模型，
        # 这时候再把老模型的概率平均进来，会稀释刚学到的个人写法。
        members = [path]
        if task in EXTRA_MODELS and count_corrections(task) == 0:
            members += [MODELS / name for name in EXTRA_MODELS[task]]

        for member in members:
            if not member.exists():
                continue
            ckpt = torch.load(member, map_location="cpu", weights_only=True)

            if not self.models:
                # 第一个成功加载的模型决定类别表、输入尺寸和预处理参数
                self.classes = ckpt["classes"]
                self.size = int(ckpt.get("input_size", 48))
                self.body = int(round(self.size * 0.83))
                self.test_acc = float(ckpt.get("test_acc", 0.0))
            elif (ckpt["classes"] != self.classes
                  or int(ckpt.get("input_size", 48)) != self.size):
                # 类别表或输入尺寸不一致就不能平均概率（列的含义对不上），直接跳过
                print(f"[模型] 跳过 {member.name}：类别表或输入尺寸和主模型不一致",
                      flush=True)
                continue

            net = model_from_ckpt(ckpt)
            net.load_state_dict(ckpt["state_dict"])
            net.to(self.device)
            net.eval()
            self.models.append(net)
            self.model_names.append(member.name)
            self.model_paths.append(member)

        if not self.models:
            return
        self.model = self.models[0]

        # 默认权重：主模型占一半，其余模型平分另一半。
        # 两个模型时就是 0.5/0.5，和之前的集成方案一致。
        if len(self.models) == 1:
            self.weights = [1.0]
        else:
            share = 0.5 / (len(self.models) - 1)
            self.weights = [0.5] + [share] * (len(self.models) - 1)

        # 上次自优化算出的权重：成员和模型文件都没变才沿用，
        # 模型重新训练过就先按默认权重跑，等后台重新评估完再换。
        cfg_path = selfopt_mod.config_path(MODELS, task)
        if selfopt_mod.is_fresh(cfg_path, self.model_names, self.model_paths):
            saved = selfopt_mod.load_weights(cfg_path, self.model_names)
            if saved:
                self.weights = saved

        # 书写介质自适应：额外加载「粗笔画专用」模型，推理时按墨迹占比切换。
        # 加载失败不影响主模型，静默跳过（老版本没这个文件也能跑）。
        self.route_models = []
        self.route_names = []
        for name in ROUTE_MODELS.get(task, ()):
            p = MODELS / name
            if not p.exists():
                continue
            try:
                ck = torch.load(p, map_location="cpu", weights_only=True)
                if ck.get("classes") != self.classes:
                    print(f"[模型] 跳过路由模型 {name}：类别表不一致", flush=True)
                    continue
                net = model_from_ckpt(ck)
                net.load_state_dict(ck["state_dict"])
                net.to(self.device).eval()
                self.route_models.append(net)
                self.route_names.append(name)
            except Exception as e:
                print(f"[模型] 路由模型 {name} 加载失败：{e}", flush=True)
        if self.route_models:
            print(f"[模型] {task} 已启用书写介质自适应："
                  f"细笔画用主模型，粗笔画用 {', '.join(self.route_names)}", flush=True)

        # 多模型时优先显示“集成后”的实测准确率（由完整测试集评估得到）；
        # 评估文件不存在或成员对不上，就退回主模型自己的准确率。
        if len(self.models) > 1:
            cfg_path = MODELS / f"{task}_ensemble.json"
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                # 只有实际加载的成员与评估时的成员完全一致，才采用集成后的实测值
                if cfg.get("members") == self.model_names:
                    self.test_acc = float(cfg.get("test_acc", self.test_acc))
            except Exception:
                pass

    @property
    def ready(self) -> bool:
        """模型是否加载成功。"""
        return self.model is not None

    def set_weights(self, weights: list) -> None:
        """
        更新融合权重（自优化算完后调用）。

        参数:
            weights: 和 self.models 等长的非负数列表；程序会自动归一化，
                     非法长度或全 0 时抛 ValueError，避免把模型权重弄坏。
        """
        if len(weights) != len(self.models):
            raise ValueError(f"权重个数 {len(weights)} 和模型数 {len(self.models)} 不一致")
        clean = [max(0.0, float(w)) for w in weights]
        total = sum(clean)
        if total <= 0:
            raise ValueError("权重不能全是 0")
        self.weights = [w / total for w in clean]

    def to_tensor(self, img: Image.Image) -> torch.Tensor:
        """按这个模型自己的参数做预处理，并放到模型所在的设备上。"""
        return prepare_image(img, size=self.size, body=self.body).to(self.device)

    @torch.no_grad()
    def predict_many(self, images: list, k: int = 5, tta: bool = True) -> list:
        """
        一次给多张图做推理（整句识别用）。

        为什么要批量？
            整行 10 个字逐张推理，要跑 10×5 次前向；批量之后只要 5 次，
            显卡上还能再快一个数量级。结果和逐张推理完全一样。

        参数:
            images: PIL 图片列表
            k:      每个字取前几个候选
            tta:    是否开启测试时增强
        返回:
            与 images 等长的列表，每项是 [[类别, 概率], ...]
        """
        if not self.ready or not images:
            return []

        tensors = torch.cat([self.to_tensor(img) for img in images], dim=0)

        probs = self._forward_routed(tensors, tta)

        top = probs.topk(min(k, len(self.classes)), dim=1)
        return [[[self.classes[i], round(float(p), 4)]
                 for p, i in zip(vals, idxs)]
                for vals, idxs in zip(top.values, top.indices)]

    def _weighted(self, tensors: torch.Tensor, tta: bool = True) -> torch.Tensor:
        """主模型组按自优化权重做概率平均。"""
        # 先复制一份 (net, 权重) 列表：后台自优化可能同时改 self.weights，
        # 取快照可以保证这一次推理用的权重始终是一套。
        pairs = [(net, w) for net, w in zip(self.models, self.weights) if w > 0]
        if not pairs:
            pairs = [(self.model, 1.0)]
        probs = None
        for net, weight in pairs:
            p = predict_probs_batch(net, tensors, tta=tta) * weight
            probs = p if probs is None else probs + p
        return probs / sum(w for _, w in pairs)

    def _forward_routed(self, tensors: torch.Tensor,
                        tta: bool = True) -> torch.Tensor:
        """
        书写介质自适应推理：按每张图的墨迹占比选模型。

        输入张量是「白字黑底」，所以逐像素均值就是墨迹占比：
            扫描件/数据集图   中位数 5.5%（P90 7.7%）
            鼠标手写          中位数 13.0%（P10 9.6%）
        两者几乎不重叠，用 9% 做阈值即可切换。

        实测收益（真实笔宽条件、40 行中文）：字准确率 83.2% → 92.8%，
        同时扫描件条件下仍保持 98.4%（不牺牲原有能力）。
        """
        n = tensors.size(0)
        if not self.route_models or n == 0:
            return self._weighted(tensors, tta)

        ink = tensors.flatten(1).mean(dim=1)
        thick = ink > ROUTE_INK_THRESHOLD
        out = torch.zeros(n, len(self.classes), device=tensors.device)
        if (~thick).any():
            out[~thick] = self._weighted(tensors[~thick], tta)
        if thick.any():
            sub = tensors[thick]
            p = None
            for net in self.route_models:
                q = predict_probs_batch(net, sub, tta=tta)
                p = q if p is None else p + q
            out[thick] = p / len(self.route_models)
        return out

    def predict(self, img: Image.Image, k: int = 5, tta: bool = True) -> list:
        """
        对一张图推理，返回 [[类别, 概率], ...] 前 k 个。

        参数:
            img: PIL 图片
            k:   取前几个候选
            tta: 是否开启测试时增强
        """
        result = self.predict_many([img], k=k, tta=tta)
        return result[0] if result else []


def img_to_data_url(img: Image.Image) -> str:
    """把 PIL 图片转成前端能直接当 <img src> 用的 dataURL。"""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# dataURL 解码的安全上限。前端画板导出的 PNG 通常几十 KB，
# 但从别处粘贴一张 4K 截图就能到好几 MB；不加限制会把整块 base64
# 一次解进内存，PIL 还可能抛 DecompressionBombError 或直接把界面卡死。
MAX_DATA_URL_BYTES = 8 * 1024 * 1024      # 8 MB 的 base64 文本
MAX_IMAGE_SIDE = 4000                     # 单边像素上限
# 让 PIL 对超大图直接报错，而不是只发个警告然后硬算
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_SIDE * MAX_IMAGE_SIDE


def data_url_to_image(data_url: str) -> Image.Image:
    """
    把前端传回来的 dataURL 解码成 PIL 图片。

    会做三件事：长度检查、解码异常兜底、尺寸上限检查。
    任何一步不通过都抛 ValueError（调用方统一捕获后转成中文提示）。
    """
    if not data_url:
        raise ValueError("图片数据为空")
    if len(data_url) > MAX_DATA_URL_BYTES:
        raise ValueError(
            f"图片太大（约 {len(data_url)/1024/1024:.1f} MB），"
            f"上限 {MAX_DATA_URL_BYTES/1024/1024:.0f} MB。"
            f"请用画板重新写，或用「打开图片」选一张小一点的")
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]

    try:
        raw = base64.b64decode(data_url, validate=False)
    except Exception as exc:
        raise ValueError(f"图片数据不是合法的 base64：{exc}") from exc

    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) > MAX_IMAGE_SIDE:
            raise ValueError(
                f"图片尺寸 {w}×{h} 超过上限 {MAX_IMAGE_SIDE}，请先缩小再识别")
        img.load()                        # 触发真正解码，坏文件在这里就会抛
        return img.convert("L")
    except ValueError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValueError(f"图片像素数过大，已拒绝解码：{exc}") from exc
    except Exception as exc:
        raise ValueError(f"图片解码失败：{exc}") from exc


def open_image_file(path: str) -> Image.Image:
    """
    打开磁盘上的图片，并按 EXIF 方向摆正。

    为什么需要 exif_transpose：
        手机拍的 JPEG 往往是横向存储 + 一个 EXIF 旋转标记，浏览器/看图软件
        会自动转正，但 PIL 读出来还是横的。不处理就等于是把字转了 90° 送进模型，
        识别率会断崖式下跌。
    """
    img = Image.open(path)
    try:
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass                              # 没有 EXIF 或读失败都不影响主流程
    w, h = img.size
    if max(w, h) > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                         Image.LANCZOS)
    img.load()
    return img.convert("L")


def image_to_array(img: Image.Image, size: int, body: int) -> np.ndarray:
    """把图片按模型的预处理规则变成 (size, size) uint8 数组，用于增量学习。"""
    tensor = prepare_image(img, size=size, body=body)
    return (tensor[0, 0].numpy() * 255).round().astype(np.uint8)


class Api:
    """
    暴露给前端 JS 的接口类。

    pywebview 会把这里的公开方法挂到 window.pywebview.api 上，
    JS 调用时会自动把参数/返回值在 JSON 与 Python 对象之间转换。
    """

    def __init__(self):
        """启动时加载两个模型，并准备好“学习”用的状态。"""
        self.latin = Model("latin")
        self.chinese = Model("chinese")

        # 预热：第一次推理要初始化显卡上下文，实测要 1 秒左右。
        # 在这里先空跑一张空白图，用户第一次点“识别”时就不会莫名其妙等 1 秒。
        blank = Image.new("L", (48, 48), 255)
        for model in (self.latin, self.chinese):
            if model.ready:
                model.predict(blank, k=1)

        self._learn_lock = threading.Lock()
        self._learn_state = {"running": False, "done": False, "message": "", "task": ""}
        # 每个任务上次学到的样本数；correct() 用它判断是不是又攒够了新样本
        self._learned_baseline = load_learn_baseline()

        # 自优化状态：软件启动后先在后台跑一次，界面通过 selfopt_status 轮询。
        # 模型文件没变时会直接复用上次结果，不会每次启动都重新扫验证集。
        self._selfopt_lock = threading.Lock()
        self._selfopt_state = {"running": False, "done": False, "task": "",
                               "message": "", "ok": None, "weights": None,
                               "val_acc": None}
        self._start_selfopt("latin", force=False)

    # ------------------------------------------------------------
    # 基础信息
    # ------------------------------------------------------------

    def info(self) -> dict:
        """返回模型是否就绪、类别数、准确率、已收集的改字样本数。"""
        return {
            "latin": self.latin.ready,
            "chinese": self.chinese.ready,
            "latin_classes": len(self.latin.classes),
            "chinese_classes": len(self.chinese.classes),
            "latin_acc": round(self.latin.test_acc, 4),
            "chinese_acc": round(self.chinese.test_acc, 4),
            "latin_corrections": count_corrections("latin"),
            "chinese_corrections": count_corrections("chinese"),
            "selfopt": self.selfopt_status(),
        }

    # ------------------------------------------------------------
    # 自优化
    # ------------------------------------------------------------

    def selfopt(self, task: str = "latin") -> dict:
        """
        手动触发一次自优化（界面上的“自优化”按钮）。

        参数:
            task: latin / chinese
        返回:
            {"started": bool, "message": ...}
        """
        return self._start_selfopt(task, force=True)

    def selfopt_status(self) -> dict:
        """返回自优化的进度和结果，供前端轮询。"""
        return dict(self._selfopt_state)

    def _model_of(self, task: str) -> "Model":
        """按任务名取模型对象。"""
        return self.chinese if task == "chinese" else self.latin

    def _start_selfopt(self, task: str, force: bool = False) -> dict:
        """
        启动自优化（后台线程），或者直接复用上次的结果。

        参数:
            task:  latin / chinese
            force: True 表示忽略缓存，重新用验证集扫描一遍
        返回:
            {"started": bool, "message": ...}
        """
        if not self._selfopt_lock.acquire(blocking=False):
            return {"started": False, "message": "自优化已经在运行"}
        try:
            if self._selfopt_state.get("running"):
                return {"started": False, "message": "自优化已经在运行"}

            model = self._model_of(task)
            if not model.ready:
                return {"started": False, "message": "模型还没加载"}

            # 已经进入个人学习模式：以用户改字微调出来的模型为准，
            # 不再用通用验证集去调权重，否则会把个人写法稀释掉。
            if count_corrections(task) > 0:
                message = "已经进入个人学习模式，以你改过的模型为准，不需要再调权重"
                self._selfopt_state = {"running": False, "done": True, "task": task,
                                       "message": message, "ok": True,
                                       "weights": list(model.weights),
                                       "val_acc": None}
                return {"started": False, "message": message}

            if len(model.models) < 2:
                message = "只有一个模型，没有可以比较的融合组合"
                self._selfopt_state = {"running": False, "done": True, "task": task,
                                       "message": message, "ok": True,
                                       "weights": list(model.weights),
                                       "val_acc": None}
                return {"started": False, "message": message}

            cfg_path = selfopt_mod.config_path(MODELS, task)
            # 模型文件没变：直接沿用上次的权重，省掉一次验证集扫描
            if not force and selfopt_mod.is_fresh(
                    cfg_path, model.model_names, model.model_paths):
                weights = selfopt_mod.load_weights(cfg_path, model.model_names)
                if weights:
                    model.set_weights(weights)
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    val_acc = cfg.get("val_acc")
                except Exception:
                    val_acc = None
                shown = " / ".join(f"{w:.1f}" for w in model.weights)
                message = f"沿用上次自优化结果：权重 {shown}"
                if val_acc is not None:
                    message += f"，验证准确率 {val_acc:.2%}"
                self._selfopt_state = {"running": False, "done": True, "task": task,
                                       "message": message, "ok": True,
                                       "weights": list(model.weights),
                                       "val_acc": val_acc}
                return {"started": False, "message": message}

            self._selfopt_state = {"running": True, "done": False, "task": task,
                                   "message": "正在用验证集比较模型组合…",
                                   "ok": None, "weights": None, "val_acc": None}
            threading.Thread(target=self._selfopt_worker, args=(task,),
                             daemon=True).start()
            return {"started": True, "message": "已开始自优化"}
        finally:
            self._selfopt_lock.release()

    def _selfopt_worker(self, task: str) -> None:
        """后台真正跑验证集扫描，算完把权重应用到模型并写盘。"""
        model = self._model_of(task)
        try:
            base_weights = list(model.weights)
            result = selfopt_mod.tune(model, ROOT / "dataset" / task, task)

            # 扫描期间如果增量学习换了模型，这次结果就作废，不能套到新模型上
            if self._model_of(task) is not model:
                self._selfopt_state = {
                    "running": False, "done": True, "task": task, "ok": False,
                    "message": "自优化期间模型已更新，本次结果作废",
                    "weights": list(model.weights), "val_acc": result.get("val_acc")}
                return

            model.set_weights(result["weights"])
            selfopt_mod.save_result(
                selfopt_mod.config_path(MODELS, task), task,
                model.model_names, model.model_paths, base_weights, result)

            shown = " / ".join(f"{w:.1f}" for w in result["weights"])
            message = f"自优化完成：权重 {shown}，验证准确率 {result['val_acc']:.2%}"
            if not result.get("changed"):
                message += "（默认方案已是最优）"
            self._selfopt_state = {
                "running": False, "done": True, "task": task, "ok": True,
                "message": message, "weights": result["weights"],
                "val_acc": result["val_acc"], "base_acc": result.get("base_acc"),
                "singles": result.get("singles"), "val_n": result.get("val_n"),
                "seconds": result.get("seconds")}
        except Exception as exc:
            self._selfopt_state = {"running": False, "done": True, "task": task,
                                   "ok": False, "message": f"自优化失败：{exc}",
                                   "weights": list(model.weights), "val_acc": None}

    # ------------------------------------------------------------
    # 单字识别
    # ------------------------------------------------------------

    def predict(self, data_url: str) -> dict:
        """
        单字识别：同时用两个模型分别猜。

        参数:
            data_url: 前端 canvas.toDataURL() 得到的 "data:image/png;base64,..."
        返回:
            {"latin": [[字符, 概率], ...], "chinese": [[汉字, 概率], ...], "elapsed": 毫秒}
        """
        started = time.perf_counter()
        try:
            img = data_url_to_image(data_url)
        except ValueError as exc:
            return {"error": str(exc), "latin": [], "chinese": [], "elapsed": 0}
        return {
            "latin": self.latin.predict(img),
            "chinese": self.chinese.predict(img),
            "elapsed": round((time.perf_counter() - started) * 1000, 1),
        }

    # ------------------------------------------------------------
    # 整句识别
    # ------------------------------------------------------------

    def _choose(self, task: str, tops: dict) -> str:
        """
        决定每个字用哪个模型的答案（通用识别的核心）。

        规则：哪个模型对这张图更有把握（Top-1 概率更高），就用哪个。

        为什么原始概率可以比？
            两个模型的类别数（3755 vs 62）差 60 倍，理论上 softmax 分布不一样宽。
            但实测两边都训得足够“尖锐”：汉字正确时置信度中位数 0.89，
            字母正确时 0.96，而且“两个都错”的概率本来就低。
            在 800 个中英混写单字上，直接比概率的整字正确率是 94.1%，
            比加门槛的旧规则（84.9%）高 9 个点。

        那它什么时候会错？
            极少数情况下字母模型会给出虚高的 Top-1（例如写「刚」时
            latin 模型给 M=0.953，汉字模型给 刚=0.899 且答对）。
            这类错误交给整行语境兜底处理（见 _apply_context），
            单字层面不做特殊判断——试过按 Top1/Top2 比值比，
            反而更容易被「第二名极小」的虚高置信度骗到。
        参数:
            task: 用户指定了语言就用指定的，只有 auto 才需要判断
            tops: {"chinese": [[字, 概率], ...], "latin": [...]}
        """
        if task in ("chinese", "latin"):
            return task if tops.get(task) else ("latin" if tops.get("latin") else "chinese")

        p_cn = tops["chinese"][0][1] if tops.get("chinese") else -1.0
        p_en = tops["latin"][0][1] if tops.get("latin") else -1.0
        return "chinese" if p_cn >= p_en else "latin"

    # 整行语境兜底的两级门槛，做成类属性方便离线评测（tools/eval_line.py）扫阈值
    CTX_CONF_SURE = 0.85      # 异类字自己有把握到这个程度以上就不动
    CTX_ALT_SURE = 0.25       # 常规档：主体模型至少要有这个置信度才改
    CTX_CONF_UNSURE = 0.50    # 兜底档：异类字自己含糊到这个程度以下
    CTX_ALT_UNSURE = 0.10     # 兜底档：主体模型只要到这个置信度就改

    @classmethod
    def _apply_context(cls, picks: list, all_tops: list, task: str) -> list:
        """
        整行语境兜底：整行明显偏向一种语言时，把“没把握的异类字”拉回来。

        为什么要这一步？
            纯看单字置信度偶尔会翻车：写「柯跨喇烙励谅凌炉抡满」时，
            「抡」被字母模型猜成 K（0.77），而汉字模型只有 0.42，
            单字规则就会选 K。但整行 9 个字都是汉字，第 10 个大概率也是。
        规则（只在 auto 模式下生效）：
            1. 整行里同一个模型占 ≥75% 才算“明显偏向”，中英各半时不干预；
            2. 异类字的置信度 <0.85 才改（很笃定的 ABC 不会被拉走）；
            3. 主体模型对它的置信度 ≥0.25 才改（避免硬塞一个瞎猜的字）。
        实测（合成整行）：纯汉字 +2.1 个点、纯字母 +0.6 个点，
        中英各半基本不掉（-0.2 个点，在噪声范围内）。
        """
        if task != "auto" or len(picks) < 3:
            return picks

        n_cn = picks.count("chinese")
        majority = "chinese" if n_cn >= len(picks) - n_cn else "latin"
        share = max(n_cn, len(picks) - n_cn) / len(picks)
        n_odd = len(picks) - int(round(share * len(picks)))

        # 原规则只覆盖长行（≥75%）。但短行 3 个字时 2 个汉字只有 66.7%，
        # 整行兜底不触发——实测写「赖骏壕」时中间的「骏」被认成 M 就是这么漏的。
        # 短行放宽：只有 1 个异类字、且主体占 ≥2/3，同样按整行语境处理。
        long_line = share >= 0.75
        short_line = n_odd == 1 and share >= 0.6
        if not (long_line or short_line):
            return picks

        out = list(picks)
        for idx, chosen in enumerate(out):
            if chosen == majority:
                continue
            tops = all_tops[idx]
            conf = tops[chosen][0][1] if tops.get(chosen) else 0.0
            alt = tops.get(majority)
            alt_conf = alt[0][1] if alt else 0.0
            # 两级门槛，而不是单一门槛：
            #   常规：异类字有一定把握（<0.85）且主体模型也认得（≥0.25）才改；
            #   兜底：异类字自己也很含糊（<0.5）时，把主体模型的门槛降到 0.10。
            # 为什么要兜底这一档？实测写「轴玲F」时，「轴」被字母模型以 0.32 认成 M，
            # 汉字模型只有 0.17——两个模型都没把握，0.25 这道门把它挡在外面，
            # 结果就是明明整行两个汉字，中间那个还是留在字母上。
            sure = conf < cls.CTX_CONF_SURE and alt_conf >= cls.CTX_ALT_SURE
            unsure = conf < cls.CTX_CONF_UNSURE and alt_conf >= cls.CTX_ALT_UNSURE
            if sure or unsure:
                out[idx] = majority
        return out

    # 数字串里最容易和数字混的字母（0↔O/Q/D、1↔I/l、2↔Z、4↔A、5↔S/E、6↔G、7↔T、8↔B、9↔g/q）
    DIGIT_LOOKALIKES = frozenset("OoQDIilZzSsBbGgqTtAaEe")

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        """判断一个字符是不是汉字（含扩展 A 区与兼容区）。"""
        if not ch:
            return False
        o = ord(ch[0])
        return (0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
                or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F)

    @classmethod
    def _prefer_cjk(cls, picks: list, all_tops: list) -> list:
        """
        汉字行里的「ASCII 抢位」兜底：把汉字模型误判成字母/数字的字拉回汉字。

        为什么需要它？
            汉字模型虽然叫「汉字」，但它的类别表有 3755 个类，
            其中 171 个是 CASIA 原始数据里带进来的 ASCII 字母、数字和符号
            （实测 eval_chinese_main_tta.json：3584 个汉字 + 171 个非汉字）。
            所以一个写乱了的汉字会被它认成 M、3、| 这类字符——
            实测写「赖骏壕」时，中间的「骏」就变成了 M，
            而且因为汉字模型自己的 Top-1 就是 M，光靠 _apply_context 换模型也没用。

        规则（保守，只在整行明显是汉字时动）：
            1. 整行至少 2 个字，且汉字模型占比 ≥60%（中英混写不干预）；
            2. 只处理当前用的是「汉字模型」的字——也就是说，抢位的是汉字模型自己
               类别表里的 ASCII 类。如果这个字是字母模型赢下来的，不在本函数职责内
               （那种情况交给 _apply_context，按整行语境处理），
               否则会把「第3章」「A4纸」里的真字母数字强行换成汉字；
            3. 该字当前置信度 < 0.85（写得很笃定的 ABC、123 不动）；
            4. 汉字模型 Top-5 里要有真汉字，且置信度 ≥ 0.25（避免硬塞瞎猜的字）。

        只调整候选顺序，不改概率、不改模型、不影响训练样本。
        """
        if len(picks) < 2:
            return picks

        n_cn = picks.count("chinese")
        if n_cn / len(picks) < 0.6:
            return picks

        out = list(picks)
        for i, chosen in enumerate(out):
            if chosen != "chinese":
                continue
            tops_cn = all_tops[i].get("chinese") or []
            if not tops_cn:
                continue
            # 汉字模型的 Top-1 已经是汉字，说明没抢位，不动
            if cls._is_cjk(tops_cn[0][0]):
                continue
            # 当前采用的那个模型有多确信？很确信就不改（保护真实混写）
            cur_top = all_tops[i].get(chosen) or []
            cur_conf = cur_top[0][1] if cur_top else 0.0
            if cur_conf >= 0.85:
                continue
            # 在汉字模型的候选里找最好的真汉字
            best_j, best_p = None, 0.0
            for j, (ch, p) in enumerate(tops_cn):
                if cls._is_cjk(ch) and p >= 0.25 and p > best_p:
                    best_j, best_p = j, p
            if best_j is None:
                continue
            tops_cn.insert(0, tops_cn.pop(best_j))
            out[i] = "chinese"
        return out

    @classmethod
    def _prefer_digits(cls, picks: list, all_tops: list) -> None:
        """
        整行明显是数字时，把“长得像数字的字母”挪回数字。

        典型场景：写「2024」时 0 被认成 O、2 被认成 Z；整行都是数字，
        说明这一行大概率就是数字串，语境比单字概率更可靠。

        为什么只改显示顺序、不改概率？
            这是语境先验，不是模型算出来的置信度。只把已经在 Top-5 里的
            数字挪到第一位，既不改模型、也不影响训练样本。

        规则：
            1. 选字母数字模型（latin）的字至少占 3/4；
            2. 其中至少 3/4 的字，Top-5 里的数字概率加起来 ≥0.08
               （不能只看 Top-1：写「2024」时可能只有一半的 Top-1 是数字，
               剩下被认成 O/Z/A。纯字母行的数字概率通常只有 0.02~0.05）；
            3. Top-1 是易混字母（O/I/Z/S/B/g/q/D 等），且 Top-5 里的数字
               概率不低于 Top-1 的 1/4（数字串里 O 和 0 本来就五五开，
               门槛定太高就永远改不回来）。

        参数:
            picks:    每个字最终采用的模型名，函数会就地参考
            all_tops: 每个字的候选表；需要时直接调整 "latin" 那一项的先后顺序
        返回:
            None（就地修改 all_tops）
        """
        if len(picks) < 2:
            return
        latin_pos = [i for i, name in enumerate(picks) if name == "latin"]
        if len(latin_pos) < max(2, int(len(picks) * 0.75)):
            return

        # 每个字的“数字概率总量”：纯字母行里这一项很小
        digit_mass = {}
        for i in latin_pos:
            tops = all_tops[i].get("latin") or []
            digit_mass[i] = sum(p for ch, p in tops if ch.isdigit())
        if sum(1 for m in digit_mass.values() if m >= 0.08) < len(latin_pos) * 0.75:
            return

        for i in latin_pos:
            tops = all_tops[i].get("latin") or []
            if not tops or tops[0][0].isdigit():
                continue
            best, pbest = tops[0]
            if best not in cls.DIGIT_LOOKALIKES:
                continue
            digit_idx = next((j for j, (ch, _) in enumerate(tops) if ch.isdigit()), None)
            if digit_idx is None:
                continue
            if tops[digit_idx][1] >= pbest * 0.25:
                tops.insert(0, tops.pop(digit_idx))

    # ------------------------------------------------------------
    # 整行：切分 + 逐字推理
    # ------------------------------------------------------------

    # 自动字距要试的档位。界面滑块是 4%~30%，这里铺满并往两端多探一点
    GAP_GRID = (0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.28,
                0.32, 0.36, 0.40)
    # 换切分要有多大的收益才值得换（均值 log 置信度差），防止在噪声上抖来抖去
    RESEGMENT_MIN_GAIN = 0.06
    # 碎块判定：宽/高 小于这个比值，基本就是被切开的一半（实测汉字中位 0.78）
    NARROW_RATIO = 0.45

    def _infer_crops(self, crops: list, task: str) -> tuple:
        """
        对一组已经切好的字做双模型推理，再套一遍整行语境规则。

        参数:
            crops: PIL 图列表（一行里的各个字）
            task:  auto / chinese / latin
        返回:
            (all_tops, picks)——每个字两个模型的候选表、每个字最终采用哪个模型
        """
        batch = {}
        for name, model in (("chinese", self.chinese), ("latin", self.latin)):
            batch[name] = model.predict_many(crops, k=5) if model.ready else [None] * len(crops)

        # 每个字的两个模型候选，先都存下来（后面可能因“整行语境”改主意）
        all_tops = []
        for idx in range(len(crops)):
            tops = {}
            for name in ("chinese", "latin"):
                predicted = batch[name][idx]
                if predicted:
                    tops[name] = predicted
            all_tops.append(tops)

        picks = [self._choose(task, tops) for tops in all_tops]
        picks = self._apply_context(picks, all_tops, task)
        # 汉字行里被 ASCII 抢位的字拉回汉字（汉字模型的类别表混了 ASCII 类）
        picks = self._prefer_cjk(picks, all_tops)
        # 数字串的语境：整行都是数字时，把 0/O、1/I/l、2/Z、5/S、8/B、9/g 里的数字拉回第一位
        self._prefer_digits(picks, all_tops)
        return all_tops, picks

    def _segment_candidates(self, img: Image.Image, gap_ratio: float) -> dict:
        """
        按多个字距档位各切一次，按「块数」去重。

        为什么要去重？
            相邻几档字距切出来的块数往往一样（结果也基本一样），
            每种块数只要算一次分数就够，能省掉一大半推理。
            同一块数保留最接近用户滑块的那一档，保证手动调节优先。

        参数:
            img:       整行图
            gap_ratio: 界面滑块给定的字距
        返回:
            {块数: (实际用的字距, 切出来的字图列表), ...}
        """
        ratios = {round(float(gap_ratio), 3)} | set(self.GAP_GRID)
        out = {}
        for r in sorted(ratios):
            r = max(0.04, min(0.42, r))
            crops = segment_line(img, gap_ratio=r)
            if not crops:
                continue
            n = len(crops)
            old = out.get(n)
            if old is None or abs(r - gap_ratio) < abs(old[0] - gap_ratio):
                out[n] = (r, crops)
        return out

    def _segment_score(self, crops: list) -> float:
        """
        给一档切分打分：汉字模型 Top-1 置信度的均值（log 尺度），再扣掉碎块惩罚。

        为什么用 log 尺度？
            过切分时常常是「一半字 + 一半字」，模型对半截字往往也没把握，
            log 尺度会放大「个别字完全没把握」这件事，比算术平均更敏感。

        为什么要扣碎块？
            实测「较」被切成「车交」时，两块都还能认得挺像样，
            光看置信度不一定扣得下来；而它们的宽高比明显偏窄（0.4 左右），
            汉字正常是 0.78 左右，这一项能把这种切法压下去。

        参数:
            crops: 一档切分切出来的字图列表
        返回:
            分数，越大越好
        """
        if not crops or not self.chinese.ready:
            return -1e9
        tops = self.chinese.predict_many(crops, k=1, tta=False)
        confs = [t[0][1] if t else 0.0 for t in tops]
        score = float(np.mean(np.log(np.maximum(confs, 1e-6))))

        narrow = 0
        for crop in crops:
            ink = np.asarray(crop.convert("L")) < 128
            if not ink.any():
                continue
            ys, xs = np.nonzero(ink)
            w = int(xs.max() - xs.min() + 1)
            h = int(ys.max() - ys.min() + 1)
            if w / max(1, h) < self.NARROW_RATIO:
                narrow += 1
        return score - 0.5 * narrow / max(1, len(crops))

    def _auto_resegment(self, img: Image.Image, gap_ratio: float, crops: list,
                        all_tops: list, picks: list, task: str) -> tuple:
        """
        自动字距：整行偏汉字时，多试几档字距，选汉字模型更确信的那一档。

        为什么要这么做？
            实测纯汉字整行有 4.7% 被切错（「侣」→「个吕」、「较」→「车交」、
            「演」把 氵 切出去），而固定一档字距不可能对所有书写都合适。
            扫一圈字距发现：**每一行都至少有一档能切对**，
            而且切对那一档的置信度明显更高（实测 30/30 都能用置信度挑对）。

        只在「整行偏汉字」时才动：
            字母数字行的切分失败率实测是 0%，没必要为它们多花推理；
            而且英文/数字字宽本来就窄，碎块惩罚会误伤。

        参数:
            img:       整行图
            gap_ratio: 界面滑块的字距
            crops:     当前这档切分的结果
            all_tops:  当前这档的候选表
            picks:     当前这档的模型选择
            task:      auto / chinese / latin
        返回:
            (crops, all_tops, picks)，换过切分就是新的，没换就是原来的
        """
        if task == "latin" or len(picks) < 2:
            return crops, all_tops, picks
        n_cn = picks.count("chinese")
        if n_cn / len(picks) < 0.6:
            return crops, all_tops, picks

        candidates = self._segment_candidates(img, gap_ratio)
        if len(candidates) < 2:
            return crops, all_tops, picks

        best_n, best_ratio, best_crops = len(crops), gap_ratio, crops
        best_score = self._segment_score(crops)
        for n, (ratio, cand) in candidates.items():
            if n == len(crops):
                continue
            score = self._segment_score(cand)
            if score > best_score + self.RESEGMENT_MIN_GAIN:
                best_n, best_ratio, best_crops, best_score = n, ratio, cand, score

        if best_n == len(crops):
            return crops, all_tops, picks

        all_tops2, picks2 = self._infer_crops(best_crops, task)
        return best_crops, all_tops2, picks2

    def predict_line(self, data_url: str, task: str = "auto",
                     gap_ratio: float = 0.18) -> dict:
        """
        整句识别：切字 -> 逐字识别 -> 拼成一句话。

        单字、整行都走这一条路，不需要用户先选模式：
        只写一个字时切出来就是 1 块，结果自然就是一个字。

        参数:
            data_url:  画板的 dataURL
            task:      auto（中英文自动）/ chinese / latin
            gap_ratio: 字间距阈值，界面上的滑块，切分不对时用户自己调
        返回:
            {"chars": [{"crop": dataURL, "top": [[字, 概率], ...], "best": 字,
                        "model": "chinese"/"latin", "alt": 另一个模型的猜测}, ...],
             "text": "拼好的句子", "count": 字数, "elapsed": 毫秒}
        """
        try:
            img = data_url_to_image(data_url)
        except ValueError as exc:
            return {"chars": [], "text": "", "count": 0, "error": str(exc)}
        return self.recognize_line_image(img, task, gap_ratio)

    def recognize_line_image(self, img: Image.Image, task: str = "auto",
                            gap_ratio: float = 0.18,
                            embed_crops: bool = True) -> dict:
        """
        整句识别的核心实现：直接吃一张 PIL 图，不经过 dataURL。

        为什么单独拆出来？
            离线评测（tools/eval_line.py）要拿测试集拼出整行图片来跑同一条链路，
            如果只能从 dataURL 进来，就得给每张图做一次 base64 编码/解码，既慢又绕。
            embed_crops=False 时不再把每个字编码成 dataURL，离线评测能快好几倍，
            识别逻辑和界面走的完全是同一份代码。

        参数:
            img:         整行手写图（白底黑字）
            task:        auto / chinese / latin
            gap_ratio:   字间距阈值
            embed_crops: 是否把切出来的字编码成 dataURL（界面上要用，离线评测不需要）
        """
        started = time.perf_counter()
        if not (self.chinese.ready or self.latin.ready):
            return {"chars": [], "text": "", "error": "模型还没训练"}

        crops = segment_line(img, gap_ratio=gap_ratio)
        if not crops:
            return {"chars": [], "text": "", "count": 0,
                    "elapsed": round((time.perf_counter() - started) * 1000, 1)}

        all_tops, picks = self._infer_crops(crops, task)
        crops, all_tops, picks = self._auto_resegment(
            img, gap_ratio, crops, all_tops, picks, task)

        chars = []
        for idx, crop in enumerate(crops):
            tops = all_tops[idx]
            chosen = picks[idx]
            top = tops.get(chosen, [[]])
            other = "latin" if chosen == "chinese" else "chinese"
            alt_top = tops.get(other, [])

            chars.append({
                "crop": img_to_data_url(crop) if embed_crops else "",
                "top": top,
                "best": top[0][0] if top else "",
                "conf": top[0][1] if top else 0.0,
                "model": chosen,
                "alt": {"best": alt_top[0][0], "conf": alt_top[0][1]} if alt_top else None,
            })

        return {
            "chars": chars,
            "text": "".join(c["best"] for c in chars),
            "count": len(chars),
            "elapsed": round((time.perf_counter() - started) * 1000, 1),
        }

    # ------------------------------------------------------------
    # 改正 + 学习
    # ------------------------------------------------------------

    def correct(self, crop_url: str, task: str, label: str) -> dict:
        """
        用户把一个认错的字改正过来，并在攒够样本时自动开始学习。

        注意：label 不要求在模型的类别表里。
        模型没见过的字会在下次学习时被追加成一个新类别（通用识别）。

        参数:
            crop_url: 这个字的图片（前端从 predict_line 的 chars[i].crop 拿）
            task:     chinese / latin
            label:    正确的字
        返回:
            {"ok": True, "count": 累计样本数, "learn_started": 是否已自动开始学习}
        """
        model = self.chinese if task == "chinese" else self.latin
        if not model.ready:
            return {"ok": False, "message": "模型还没加载"}
        if not label:
            return {"ok": False, "message": "没填要改成的字"}

        # 防污染闸：汉字标签不能存进数字字母任务。
        # 否则增量学习会给 latin 模型追加新类别（62 → 63/64），
        # 集成成员类别表就对不上了，89.57% 的集成会直接失效。
        allowed, why = label_allowed(task, label)
        if not allowed:
            return {"ok": False, "message": why}

        try:
            img = data_url_to_image(crop_url)
        except ValueError as exc:
            return {"ok": False, "message": str(exc)}
        arr = image_to_array(img, model.size, model.body)
        save_correction(task, label, arr)

        total = count_corrections(task)
        started = False
        # 自动学习：攒够 AUTO_EVERY 个改动就后台开训，不需要用户点按钮
        if not self._learn_state.get("running"):
            pending = total - self._learned_baseline.get(task, 0)
            if pending >= AUTO_EVERY:
                started = self.learn(task, epochs=AUTO_EPOCHS).get("started", False)

        return {"ok": True, "count": total, "learn_started": started}

    def learn(self, task: str = "chinese", epochs: int = 3) -> dict:
        """
        开始增量学习（后台线程，不卡界面）。

        参数:
            task:   chinese / latin
            epochs: 微调轮数
        返回:
            {"started": bool, "message": ...}
        """
        if not self._learn_lock.acquire(blocking=False):
            return {"started": False, "message": "已经在学习了，请稍等"}
        try:
            # 双重检查：锁是给「改状态 + 起线程」这段临界区用的，
            # 线程一起来就该放锁（否则整个微调期间 UI 线程会被挡住）。
            # 但放开锁之后，前后两次调用都可能进来，所以这里必须再看一次
            # _learn_state["running"]——实测快速点两次「学习」，或者 correct()
            # 的自动触发和手动按钮撞在一起，会同时跑两个 fine_tune 写同一个
            # chinese_cnn.pt，模型可能损坏。
            if self._learn_state.get("running"):
                return {"started": False,
                        "message": f"正在学习「{self._learn_state.get('task', '')}」，请等它结束"}

            if count_corrections(task) == 0:
                self._learn_state = {"running": False, "done": False,
                                     "message": "还没有改过的字，先识别一句话并改正几个字",
                                     "task": task}
                return {"started": False, "message": self._learn_state["message"]}

            self._learn_state = {"running": True, "done": False,
                                 "message": "正在学习…", "task": task}
            threading.Thread(target=self._learn_worker, args=(task, epochs),
                             daemon=True).start()
            return {"started": True, "message": "已开始学习"}
        finally:
            self._learn_lock.release()

    def _learn_worker(self, task: str, epochs: int) -> None:
        """后台真正执行微调，结束后重新加载模型。"""
        try:
            result = fine_tune(task, epochs=epochs)
            if result["ok"]:
                fresh = Model(task)
                if task == "chinese":
                    self.chinese = fresh
                else:
                    self.latin = fresh
                # 记下“这一批已经学过了”，否则下一次改字又会把同一个门槛触发一遍
                self._learned_baseline[task] = count_corrections(task)
                save_learn_baseline(self._learned_baseline)
                # 学习后模型只保留被微调过的主模型，自优化状态也同步改口，
                # 免得界面上还显示“正在用两个模型融合”
                self._selfopt_state = {
                    "running": False, "done": True, "task": task, "ok": True,
                    "message": "已进入个人学习模式：以你改过的字微调后的模型为准",
                    "weights": list(self._model_of(task).weights),
                    "val_acc": result.get("test_acc")}
            self._learn_state = {"running": False, "done": True, "task": task,
                                 "message": result["message"],
                                 "ok": result["ok"]}
        except Exception as exc:                       # 出错也要让界面知道
            self._learn_state = {"running": False, "done": True, "task": task,
                                 "message": f"学习失败：{exc}", "ok": False}

    def learn_status(self) -> dict:
        """前端轮询用：查询学习是否结束、结果如何。"""
        return dict(self._learn_state)

    # ------------------------------------------------------------
    # 训练模块（人工校验后收集样本 + 显式训练）
    # ------------------------------------------------------------

    def train_stats(self, task: str = "latin") -> dict:
        """
        返回训练模块的样本统计。

        参数:
            task: latin / chinese
        返回:
            {"ok": True, "count": 总张数, "labels": [{"label": ..., "count": ...}]}
        """
        labels = correction_label_counts(task)
        return {"ok": True, "count": sum(item["count"] for item in labels),
                "labels": labels}

    def _training_crop(self, data_url: str):
        """
        训练样本只接受“一个完整字符”：切出来必须恰好一个字。

        参数:
            data_url: 画板导出的 dataURL
        返回:
            (PIL 图片, 空字符串) 或 (None, 错误信息)
        """
        try:
            img = data_url_to_image(data_url)
        except ValueError as exc:
            return None, str(exc)
        crops = segment_line(img)
        if not crops:
            return None, "画板是空的，先写一个字"
        if len(crops) > 1:
            return None, f"切出了 {len(crops)} 个字；训练样本请一次只写一个"
        return crops[0], ""

    def train_guess(self, data_url: str, task: str = "latin") -> dict:
        """
        让当前模型给画板上的字一个初判，供人工核对。

        注意：这里只返回候选，不写盘。必须由用户确认标签后调 train_save。

        参数:
            data_url: 画板导出的 dataURL
            task:     latin / chinese
        返回:
            {"ok": True, "tops": [[字符, 概率], ...]} 或 {"ok": False, "message": ...}
        """
        model = self._model_of(task)
        if not model.ready:
            return {"ok": False, "message": "模型还没加载"}
        crop, err = self._training_crop(data_url)
        if crop is None:
            return {"ok": False, "message": err}
        return {"ok": True, "tops": model.predict(crop, k=5)}

    def train_save(self, data_url: str, task: str = "latin", label: str = "") -> dict:
        """
        保存一个“人工核对过”的训练样本。

        与识别页的自动改正不同，这里不会攒够就自动开训：
        用户先核对标签，再自己点「开始训练」。

        参数:
            data_url: 画板导出的 dataURL
            task:     latin / chinese
            label:    用户确认过的正确结果
        返回:
            {"ok": True, "count": ..., "labels": ...} 或 {"ok": False, "message": ...}
        """
        label = (label or "").strip()
        if not label:
            return {"ok": False,
                    "message": "先填上这个字正确的结果（可以点“让模型猜”再核对）"}
        if len(label) > 1:
            return {"ok": False, "message": "一次只保存一个字符"}
        # 防污染闸：同 correct()，避免汉字标签进拉丁模型
        allowed, why = label_allowed(task, label)
        if not allowed:
            return {"ok": False, "message": why}
        model = self._model_of(task)
        if not model.ready:
            return {"ok": False, "message": "模型还没加载"}
        crop, err = self._training_crop(data_url)
        if crop is None:
            return {"ok": False, "message": err}

        arr = image_to_array(crop, model.size, model.body)
        save_correction(task, label, arr)
        stats = self.train_stats(task)
        return {"ok": True, "count": stats["count"], "labels": stats["labels"],
                "message": f"已保存「{label}」，当前共 {stats['count']} 张"}

    def train_start(self, task: str = "latin", epochs: int = 3) -> dict:
        """
        显式开始训练：复用增量学习（老样本回放 + 测试集验收）。

        参数:
            task:   latin / chinese
            epochs: 微调轮数，限制在 1~10，防止界面传入离谱的值
        返回:
            {"started": bool, "message": ...}
        """
        return self.learn(task, epochs=max(1, min(10, int(epochs))))

    # ------------------------------------------------------------
    # 打开图片
    # ------------------------------------------------------------

    def open_image(self, task: str = "chinese") -> dict:
        """
        弹系统文件对话框，打开一张手写图片并识别（单字）。

        参数:
            task: 用哪个模型做主结果
        返回:
            {"ok": True, "filename": ..., "latin": ..., "chinese": ...}
            或 {"error": "原因"}
        """
        window = webview.windows[0]
        paths = window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=("图片 (*.png;*.jpg;*.jpeg;*.bmp;*.gif)", "所有文件 (*.*)"),
        )
        if not paths:
            return {"error": ""}             # 用户取消了

        path = paths[0]
        try:
            img = open_image_file(path)
        except Exception as exc:
            return {"error": f"打不开图片：{exc}"}

        return {
            "ok": True,
            "filename": Path(path).name,
            "latin": self.latin.predict(img),
            "chinese": self.chinese.predict(img),
            "elapsed": 0,
        }


def main() -> None:
    """创建窗口并启动事件循环。"""
    if not UI.exists():
        raise SystemExit(f"找不到界面文件：{UI}")

    api = Api()
    webview.create_window(
        "手写识别 · 单字 / 整句",
        str(UI),
        js_api=api,
        width=1180,
        height=820,
        min_size=(980, 700),
        background_color="#f2f4f8",
    )
    # gui="edgechromium"：用 Windows 自带的 WebView2，无需额外安装浏览器内核
    webview.start(gui="edgechromium")


if __name__ == "__main__":
    main()
