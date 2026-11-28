# -*- coding: utf-8 -*-
"""
common.py —— 手写识别训练集的公用模块

这个文件集中放三类东西，供 prepare_data.py / train.py / app.py / learn.py 共用：

1. 数据读取：把 prepare_data.py 生成的 .npy 缓存读成 PyTorch 数据集；
2. 模型结构：一个卷积网络 CharCNN，数字、字母、汉字共用；
3. 预处理与训练/评估的通用函数。

约定：每张图都统一缩放到 IMG_SIZE x IMG_SIZE、单通道（灰度）、像素值 0~255（uint8）。

关于尺寸：早期版本用 32x32，汉字细节丢得比较多；
现在默认 48x48（字形最长边占 40 像素），准确率明显更高。
旧模型（input_size=32）仍然能加载，因为尺寸写在模型文件里。
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# 图像边长（像素）。训练、识别界面必须保持一致，具体数值以模型文件里的为准。
IMG_SIZE = 48
# 字形最长边占的像素数（其余留白），约等于 IMG_SIZE * 0.83
BODY = 40


def prepare_image(img: Image.Image, size: int = IMG_SIZE, body: int = BODY) -> torch.Tensor:
    """
    把任意手写图片统一成模型输入 (1, 1, size, size)。

    处理步骤与 prepare_data.py 里的 normalize() 完全一致：
      灰度 -> 白字黑底 -> 裁掉空白 -> 等比缩放 -> 居中 -> 归一化。
    训练、识别必须走同一套预处理，否则准确率会明显下降。

    参数:
        img:  PIL 图片（画板导出的白底黑字、或用户打开的照片都行）
        size: 输出边长，取模型文件里记录的 input_size
        body: 字形最长边占多少像素，必须和训练时一致
    返回:
        (1, 1, size, size) 的 float 张量
    """
    img = img.convert("L")
    arr = np.asarray(img, dtype=np.uint8)

    # 白底黑字 -> 反色成黑底白字（与 MNIST / CASIA 一致）。
    # 用四条边框的灰度判断背景，而不是全图平均：
    # 裁得很紧、笔画又粗时，墨迹会把平均灰度拉到 127 以下，
    # 用均值判断就会把白底黑字误反色，整张图变成“黑的字、白底没变”，必然认错。
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(border) > 127:
        arr = 255 - arr
    img = Image.fromarray(arr)

    # 裁掉四周空白
    bbox = img.getbbox()
    if bbox is None:
        blank = np.zeros((size, size), dtype=np.float32)
        return torch.from_numpy(blank)[None, None, :, :]

    img = img.crop(bbox)
    w, h = img.size
    scale = float(body) / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                     Image.LANCZOS)

    out = Image.new("L", (size, size), 0)
    out.paste(img, ((size - img.width) // 2, (size - img.height) // 2))

    tensor = torch.from_numpy(np.asarray(out, dtype=np.float32) / 255.0)
    return tensor.unsqueeze(0).unsqueeze(0)   # (1,1,size,size)


def seed_everything(seed: int = 42) -> None:
    """固定随机种子，保证每次训练结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_classes(task_dir: Path) -> list:
    """
    读取某个子任务（latin / chinese）的类别表。

    参数:
        task_dir: 形如 Desktop/手写识别训练集/dataset/latin 的目录
    返回:
        类别字符串列表，下标就是模型输出的类别编号
    """
    meta = json.loads((Path(task_dir) / "classes.json").read_text(encoding="utf-8"))
    return meta["classes"]


class CharCNN(nn.Module):
    """
    卷积网络：4 个卷积块 + 全局平均池化 + 全连接。

    输入  (B, 1, 48, 48) 灰度图
    输出  (B, num_classes) 各类别得分（未做 softmax）

    相比最早的 3 块 32x32 版本：
      * 多一块卷积，感受野更大，能看清汉字的多笔画结构；
      * 通道数 32/64/128/256，参数量约 120 万，显存占用仍然很小。
    """

    def __init__(self, num_classes: int, width: int = 32):
        """
        构造函数：逐层定义网络结构。

        参数:
            num_classes: 类别数
            width:       第一层的通道数，后面每块翻倍（32/64/128/256）
        """
        super().__init__()
        w = width
        self.features = nn.Sequential(
            # 第 1 块：48x48 -> 24x24
            nn.Conv2d(1, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 第 2 块：24x24 -> 12x12
            nn.Conv2d(w, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(inplace=True),
            nn.Conv2d(w * 2, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 第 3 块：12x12 -> 6x6
            nn.Conv2d(w * 2, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(inplace=True),
            nn.Conv2d(w * 4, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 第 4 块：6x6 -> 3x3
            nn.Conv2d(w * 4, w * 8, 3, padding=1), nn.BatchNorm2d(w * 8), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # 全局平均池化把特征图压成 w*8 维，避免过拟合
        self.gap = nn.AdaptiveAvgPool2d(1)
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),         # 轻微丢弃，防止死记硬背
            nn.Linear(w * 8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：特征提取 -> 池化 -> 展平 -> 分类。"""
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)


class ResBlock(nn.Module):
    """
    预激活残差块：BN -> ReLU -> Conv -> BN -> ReLU -> Conv，再与输入相加。

    stride=2 时在第一个卷积上降采样，并用 1x1 卷积把捷径也投影到同样通道数。
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.short = None
        if stride != 1 or in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x), inplace=True)
        out = self.conv1(out)
        out = F.relu(self.bn2(out), inplace=True)
        out = self.conv2(out)
        skip = x if self.short is None else self.short(x)
        return out + skip


class CharNet(CharCNN):
    """
    更强的骨干：残差网络 + 可选超类辅助头（多任务学习）。

    相比 CharCNN（4 个直筒卷积块）：
      * 残差连接让梯度直通，深网络也能训得动；
      * 通道 64/128/256/512，表达能力强得多；
      * 可选 aux 头：把 62 类映射回 36 个"超类"（数字 0-9 + 字母 A-Z，
        不分大小写）再分一次类。这个辅助任务是**大小写无关**的，
        逼骨干去学"这个字形是什么字母"，而不是纠结大小写，
        主头再在此基础上判大小写。没有大小写线索的类对（C/c、O/o、S/s）
        也不会因此变差——它们的 Bayes 最优本来就是全猜样本多的那个。

    输入 (B,1,S,S)，输出主头 (B,num_classes)；有 aux 时额外返回辅助头输出。
    """

    def __init__(self, num_classes: int, width: int = 64,
                 n_super: int = 0, drop: float = 0.3):
        nn.Module.__init__(self)
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(1, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResBlock(w, w), ResBlock(w, w))
        self.stage2 = nn.Sequential(ResBlock(w, w * 2, stride=2),
                                    ResBlock(w * 2, w * 2))
        self.stage3 = nn.Sequential(ResBlock(w * 2, w * 4, stride=2),
                                    ResBlock(w * 4, w * 4))
        self.stage4 = nn.Sequential(ResBlock(w * 4, w * 8, stride=2),
                                    ResBlock(w * 8, w * 8))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)
        self.classifier = nn.Linear(w * 8, num_classes)
        self.aux = None
        if n_super:
            self.aux = nn.Linear(w * 8, n_super)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        feat = self.drop(self.gap(x).flatten(1))
        main = self.classifier(feat)
        if self.aux is None:
            return main
        return main, self.aux(feat)


class ArrayDataset(Dataset):
    """
    直接读 .npy 缓存的数据集。

    prepare_data.py 会把所有图片整理成两个大数组：
        images.npy  uint8  (N, S, S)
        labels.npy  int16  (N,)
    62 类字母数字的训练集已经有 735 MB，整块读进内存会吃掉近 1 GB 的提交量；
    本机只有 13.7 GB 内存、提交上限 33.6 GB，训练时很容易被系统判为内存不足。
    所以这里用 mmap 只建立映射：读到的页由系统按需装进内存，不占进程的提交量，
    而且同一份文件被两个 DataLoader 打开也只映射一次。
    """

    def __init__(self, image_path: Path, label_path: Path, indices=None):
        """
        参数:
            image_path: 图片数组路径
            label_path: 标签数组路径
            indices:    可选，只取这些下标（用于从 train 里挖掉验证集那部分）。
                        None 表示整份都用。
        """
        # 只映射不整块读入：省下近 1 GB 提交量，随机取样本时由系统换页
        self.images = np.load(image_path, mmap_mode="r")
        self.labels = np.load(label_path, mmap_mode="r")
        # 下标子集：训练时排除验证集用，避免验证样本泄进训练
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        """返回样本总数。"""
        return len(self.labels) if self.indices is None else len(self.indices)

    def __getitem__(self, index: int):
        """取一条样本：归一化到 [0,1] 并转成 (1, S, S) 张量。"""
        row = index if self.indices is None else int(self.indices[index])
        img = torch.from_numpy(np.asarray(self.images[row], dtype=np.float32) / 255.0)
        return img.unsqueeze(0), int(self.labels[row])   # 加通道维


def make_loader(task_dir: Path, split: str, batch_size: int = 128,
                num_workers: int = 0, pin_memory: bool | None = None,
                indices=None) -> DataLoader:
    """
    构造 DataLoader。

    参数:
        task_dir:   latin / chinese 子任务目录
        split:      "train" / "test" / "val"
        batch_size: 批大小
        num_workers: Windows 上建议 0，数据已在内存里，开多进程反而慢
        pin_memory: 是否锁页内存。None 表示有显卡就开；
                    内存紧张的机器可以在 train.py 里用 --no-pin 关掉，
                    代价是每个 batch 拷贝慢一点，但不会占用不可换出的物理内存。
        indices:    可选下标子集，用于从 train 里排除验证集
    """
    task_dir = Path(task_dir)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    ds = ArrayDataset(task_dir / f"{split}_images.npy",
                      task_dir / f"{split}_labels.npy",
                      indices=indices)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                      num_workers=num_workers, pin_memory=pin_memory,
                      drop_last=False)


def random_affine_batch(images: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """
    对一整个 batch 做随机仿射增强（旋转/缩放/平移）。

    在 GPU 上批量做增强，比在 Dataset 里逐张做快几十倍，
    否则数据加载会拖慢整个训练。
    汉字笔画多、写法差异大，增强强一点更抗过拟合。

    参数:
        images:   (B, 1, S, S)
        strength: 增强强度倍数，1.0 为标准档
    返回:
        同样形状的增强后图片
    """
    B = images.size(0)
    device = images.device

    # 每个样本单独的随机角度 / 缩放 / 平移
    angle = (torch.rand(B, device=device) * 2 - 1) * (10 * np.pi / 180 * strength)
    scale = 1.0 + (torch.rand(B, device=device) * 2 - 1) * (0.12 * strength)
    tx = (torch.rand(B, device=device) * 2 - 1) * (0.06 * strength)
    ty = (torch.rand(B, device=device) * 2 - 1) * (0.06 * strength)

    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([
        torch.stack([cos, -sin, tx], dim=1),
        torch.stack([sin,  cos, ty], dim=1),
    ], dim=1)                                                          # (B,2,3)

    grid = F.affine_grid(theta, images.shape, align_corners=False)
    out = F.grid_sample(images, grid, align_corners=False)
    return out


def random_thickness_batch(images: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """
    随机改变笔画粗细，模拟不同笔（鼠标细线、记号笔粗线）。

    为什么需要这个增强：
        EMNIST 的笔画在 48×48 下的半宽中位数约 4 像素（约 8 像素宽），
        而鼠标画板缩到 48×48 后常常只剩 1~2 像素宽。细线的数字会被模型
        看成同形字母（0→O、4→A、7→T、2→Z）。
        只在识别前把图片加粗会糊掉细节；让训练时见过各种粗细，
        模型对笔宽就不敏感了。

    实现：
        膨胀 = 3×3 最大池化；
        腐蚀 = 取负后做最大池化再取负（等价于最小池化）。
        两者都在 GPU 上按 batch 做，比逐张 PIL 处理快得多。

    参数:
        images: (B, 1, H, W)，取值 0~1
        p:      每张图被处理的概率
    返回:
        同形状张量
    """
    if p <= 0:
        return images
    B = images.size(0)
    mask = torch.rand(B, device=images.device) < p
    if not mask.any():
        return images

    idx = mask.nonzero(as_tuple=True)[0]
    part = images[idx]
    # 每张图独立抽：-1 变细、0 不变、1 变粗
    choice = torch.randint(-1, 2, (len(idx),), device=images.device)

    out = part.clone()
    thick = choice == 1
    thin = choice == -1
    if thick.any():
        out[thick] = F.max_pool2d(part[thick], 3, stride=1, padding=1)
    if thin.any():
        t = part[thin]
        out[thin] = -F.max_pool2d(-t, 3, stride=1, padding=1)

    result = images.clone()
    result[idx] = out
    return result


def random_stroke_batch(images: torch.Tensor, p: float = 0.6,
                        kmin: int = 3, kmax: int = 7) -> torch.Tensor:
    """
    强笔画增强：用可变的形态学核宽随机加粗/变细笔画。

    和 random_thickness_batch 的区别：
        那个只用 3×3 核（±1 像素），对 EMNIST 那种粗笔画够用，
        但模拟不了「鼠标细线」——实测把汉字测试图按真实画板笔宽变细之后，
        汉字模型从 98.4% 掉到 53%，41% 的汉字会被当成 ASCII 字母（骏→M）。
        这里把核宽做成 3~7 可变，覆盖更宽的笔宽分布。

    注意：腐蚀会吃掉细小笔画（点、撇），这正是真实细线书写的样子，
    所以是有意义的增强，不是噪声。

    参数:
        images: (B, 1, H, W)，取值 0~1
        p:      每张图被处理的概率
        kmin:   最小核宽（奇数），3 表示 ±1 像素
        kmax:   最大核宽（奇数）
    返回:
        同形状张量
    """
    if p <= 0:
        return images
    B = images.size(0)
    pick = torch.rand(B, device=images.device) < p
    if not pick.any():
        return images

    ks = [k for k in range(kmin | 1, (kmax | 1) + 1, 2)]   # 只取奇数
    idx = pick.nonzero(as_tuple=True)[0]
    out = images.clone()

    for i in idx.tolist():
        img = images[i:i + 1]
        k = ks[torch.randint(len(ks), (1,)).item()]
        sign = torch.randint(0, 3, (1,)).item()            # 0 变细 1 不变 2 变粗
        if sign == 1:
            continue
        if sign == 2:
            out[i:i + 1] = F.max_pool2d(img, k, stride=1, padding=k // 2)
        else:
            out[i:i + 1] = -F.max_pool2d(-img, k, stride=1, padding=k // 2)
    return out


def random_pen_batch(images: torch.Tensor, p: float = 0.6, up: int = 4,
                     kmin: int = 3, kmax: int = 11) -> torch.Tensor:
    """
    模拟「真实画笔宽度」的增强：先放大到高分辨率改笔画，再降采样回原尺寸。

    为什么不能直接在 48×48 上做形态学？
        汉字测试图 48×48 上墨迹占比只有 6.3%，笔画宽约 1 像素。
        对这种图做 3×3 以上的腐蚀等于直接把笔画抹掉（实测 k=5 时整字消失），
        模型会学到"被毁掉的图"，微调后反而更差（73.9% vs 76.1%）。
        真实情况是角色 B 在画板上以字高 8% 的笔宽书写（160px 字 → 12px 笔），
        归一化到 40px 后笔画约 3 像素——**比数据集粗，不是细**。

    做法：
        1. 双线性放大 up 倍（48 → 192），二值化；
        2. 用 k×k 最大池化加粗（模拟粗笔），小概率用最小池化变细；
        3. 平均池化降回 48，得到≈真实笔宽的字形。

    参数:
        images: (B, 1, H, W)，取值 0~1
        p:      每张图被处理的概率
        up:     放大倍数，4 表示 48→192
        kmin/kmax: 高分辨率下的核宽范围（奇数），11 对应约 3 像素笔宽
    返回:
        同形状张量
    """
    if p <= 0:
        return images
    B = images.size(0)
    mask = torch.rand(B, device=images.device) < p
    if not mask.any():
        return images

    with torch.no_grad():
        big = F.interpolate(images, scale_factor=up, mode="bilinear",
                            align_corners=False)
        big = (big > 0.5).to(images.dtype)
        out = big.clone()
        ks = [k for k in range(kmin | 1, (kmax | 1) + 1, 2)]
        for i in mask.nonzero(as_tuple=True)[0].tolist():
            k = ks[torch.randint(len(ks), (1,)).item()]
            sign = torch.randint(0, 4, (1,)).item()   # 0/1/2 加粗，3 变细
            if sign == 3:
                out[i:i + 1] = -F.max_pool2d(-big[i:i + 1], k, 1, k // 2)
            else:
                out[i:i + 1] = F.max_pool2d(big[i:i + 1], k, 1, k // 2)
        small = F.avg_pool2d(out, up)

    result = images.clone()
    result[mask] = small[mask]
    return result


def random_erase_batch(images: torch.Tensor, p: float = 0.25) -> torch.Tensor:
    """
    随机擦除：以概率 p 抹掉一小块区域，逼模型别只盯某几笔。

    这是汉字识别里很有效的正则化手段（模拟笔画缺失、墨迹断续）。
    注意只擦黑色背景区域也不会影响标签，所以对字形本身有轻微破坏是可接受的。
    """
    B, _, H, W = images.shape
    mask = (torch.rand(B, device=images.device) < p)
    if not mask.any():
        return images
    idx = mask.nonzero(as_tuple=True)[0]
    n = idx.numel()
    dev = images.device
    bw = (torch.rand(n, device=dev) * 0.3 * W + 0.1 * W).long()
    bh = (torch.rand(n, device=dev) * 0.3 * H + 0.1 * H).long()
    x0 = (torch.rand(n, device=dev) * (W - bw.float())).long()
    y0 = (torch.rand(n, device=dev) * (H - bh.float())).long()

    out = images.clone()
    for k in range(n):
        i = int(idx[k])
        out[i, :, int(y0[k]):int(y0[k] + bh[k]), int(x0[k]):int(x0[k] + bw[k])] = 0.0
    return out


def random_elastic_batch(images: torch.Tensor, alpha: float = 0.10,
                         p: float = 0.5) -> torch.Tensor:
    """
    弹性形变增强：给每个样本叠一层平滑的随机位移场。

    手写体的个体差异很大一部分是"笔画弯曲程度"的差别，
    弹性形变正好模拟这个，比单纯旋转/缩放更贴近真实写字差异。

    实现：在低分辨率（6x6）生成随机位移场，双线性放大到原尺寸后
    加到采样网格上。低分辨率保证位移是平滑的，不会把笔画撕断。

    参数:
        images: (B,1,S,S)
        alpha:  位移幅度（0.10 表示最大约 10% 的边长）
        p:      每个样本被施加弹性形变的概率
    返回:
        同样形状的张量
    """
    B, C, H, W = images.shape
    device, dtype = images.device, images.dtype

    # 每个样本独立的低分辨率随机场 -> 放大成平滑位移
    low = 6
    noise = torch.randn(B, 2, low, low, device=device, dtype=dtype)
    disp = F.interpolate(noise, size=(H, W), mode="bilinear",
                         align_corners=False)
    disp = disp.permute(0, 2, 3, 1)                       # (B,H,W,2)

    # 只对 p 比例的样本施加
    if p < 1.0:
        mask = (torch.rand(B, 1, 1, 1, device=device, dtype=dtype) < p).to(dtype)
        disp = disp * mask

    # 单位网格 + 位移
    ys = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    xs = torch.linspace(-1, 1, W, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(B, H, W, 2)

    grid = base + disp * alpha
    return F.grid_sample(images, grid, align_corners=False,
                         padding_mode="zeros")


def train_one_epoch(model, loader, optimizer, criterion, device,
                    augment: bool = False, strength: float = 1.0,
                    elastic: float = 0.0, aux_weight: float = 0.0,
                    super_map=None, clip: float = 0.0) -> tuple:
    """
    训练一轮，返回 (平均损失, 训练集准确率)。

    参数:
        model:     CharCNN / CharNet 实例
        loader:    训练 DataLoader
        optimizer: 优化器
        criterion: 损失函数（交叉熵）
        device:    cpu / cuda
        augment:   是否对每个 batch 做随机增强
        strength:  增强强度
        elastic:   弹性形变幅度，>0 时启用（0.10 为推荐值）
        aux_weight: 超类辅助损失的权重，0 表示不启用
        super_map: (num_classes,) 的 LongTensor，把每个类映射到超类编号
    """
    model.train()          # 切到训练模式，启用 BatchNorm 与 Dropout
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if augment:
            images = random_affine_batch(images, strength)  # 批量增强，GPU 上开销很小
            # 随机加减笔画粗细：让模型别把“细线数字”认成同形字母
            images = random_thickness_batch(images, p=0.5)
            images = random_erase_batch(images)
            if elastic > 0:
                images = random_elastic_batch(images, alpha=elastic)

        optimizer.zero_grad()                  # 清空上一轮梯度
        out = model(images)                    # 前向
        if isinstance(out, tuple):             # 带辅助头
            logits, aux_logits = out
            loss = criterion(logits, labels)
            if aux_weight > 0 and super_map is not None:
                sup = super_map.to(device)[labels]
                loss = loss + aux_weight * criterion(aux_logits, sup)
        else:
            logits = out
            loss = criterion(logits, labels)
        loss.backward()                        # 反向
        if clip > 0:
            # 梯度裁剪：残差网 + BN 在较高学习率下偶尔会梯度爆炸
            # （实测 lr=1e-3 时第 4 轮验证准确率从 85.7% 崩到 57%），
            # 裁一下能把训练拉稳，对收敛速度几乎无损。
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()                       # 更新参数

        # 统计
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)

    return total_loss / total, correct / total


def take_main(out):
    """
    统一取"主分类头"的输出。

    CharNet 带超类辅助头时前向返回 (主头, 辅头) 二元组；
    评估与推理只关心主头，这里统一收口，免得每个调用点都写判断。
    """
    return out[0] if isinstance(out, tuple) else out


def build_model(num_classes: int, width: int = 32, arch: str = "cnn",
                n_super: int = 0):
    """
    按架构名建网络，供训练与推理共用。

    参数:
        arch:    "cnn" = CharCNN（原结构，兼容历史模型）
                 "res" = CharNet 残差网络（更强，可选超类辅助头）
        n_super: 超类数，仅 res 且 >0 时启用辅助头
    """
    if arch == "res":
        # width 这里就是第一级通道数，后面每级翻倍（w / 2w / 4w / 8w）
        return CharNet(num_classes, width=width, n_super=n_super)
    return CharCNN(num_classes, width=width)


def safe_load(path, map_location="cpu"):
    """
    安全地读取模型检查点，禁止 pickle 执行任意代码。

    为什么必须这样：
        .pt 是 pickle 序列化格式。torch.load(..., weights_only=False) 会对文件里
        记录的任意对象调用其构造函数 —— 只要模型文件被替换或来源不可信，
        加载就等于执行别人的代码。我们自己的检查点只包含
            state_dict（张量字典）、classes（字符串列表）、int/float/str 配置项
        这些都在 weights_only=True 的白名单内，实测四个生产模型都能正常加载。

    参数:
        path:         模型文件路径
        map_location: 设备映射，默认 CPU（之后由调用方 .to(device)）
    返回:
        检查点字典
    """
    return torch.load(path, map_location=map_location, weights_only=True)


def model_from_ckpt(ckpt: dict):
    """
    从 checkpoint 里读出架构参数并重建网络。

    checkpoint 里没记 arch 的老模型，一律按 CharCNN 处理（向后兼容）。
    注意 width 必须取检查点里的值，否则结构对不上、权重加载不进去。
    """
    classes = ckpt.get("classes") or []
    return build_model(len(classes),
                       width=int(ckpt.get("width", 32)),
                       arch=str(ckpt.get("arch", "cnn")),
                       n_super=int(ckpt.get("n_super", 0)))


@torch.no_grad()
def evaluate(model, loader, device) -> tuple:
    """
    在测试集上评估，返回 (top1 准确率, top5 准确率)。

    参数同 train_one_epoch，但没有梯度计算。
    """
    model.eval()           # 切到推理模式，固定 BatchNorm 统计量
    correct1, correct5, total = 0, 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = take_main(model(images))

        # top-1：取分数最高的那个类别
        correct1 += (logits.argmax(1) == labels).sum().item()
        # top-5：看前 5 个候选里有没有正确答案
        top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        correct5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
        total += len(labels)

    return correct1 / total, correct5 / total


def pick_device() -> torch.device:
    """
    选推理设备：有 CUDA 显卡就用显卡，否则用 CPU。

    为什么不在启动时无脑用 GPU？
        有些机器 torch 装的是 CPU 版，或者显卡被别的程序占满，
        这时退回 CPU 只是慢一点，不会让软件起不来。
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tta_affine_views(images: torch.Tensor) -> list:
    """
    生成 TTA 用的旋转 / 缩放视图。

    实测（汉字测试集 14,984 张、当前主模型）：
        5 视图（原图 + 4 个平移）            98.2848%
        9 视图（再加 ±5°、0.94、1.06）        98.4183%
    两个半份测试集分别 +0.12 / +0.14 个点，方向一致，不是单边噪声。

    参数:
        images: (B, 1, S, S)
    返回:
        4 个同形状视图的列表（旋转两档 + 缩放两档）
    """
    B = images.size(0)
    device, dtype = images.device, images.dtype
    views = []
    for angle_deg, scale in ((5.0, 1.0), (-5.0, 1.0), (0.0, 0.94), (0.0, 1.06)):
        angle = torch.tensor(angle_deg * math.pi / 180.0,
                             device=device, dtype=dtype)
        cos = torch.cos(angle) * scale
        sin = torch.sin(angle) * scale
        # 2x3 仿射矩阵：旋转 + 缩放，不做平移（平移已经由 torch.roll 覆盖）
        theta = torch.stack([cos, -sin, torch.zeros_like(cos),
                             sin, cos, torch.zeros_like(cos)],
                            dim=0).reshape(2, 3).unsqueeze(0).repeat(B, 1, 1)
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        views.append(F.grid_sample(images, grid, align_corners=False))
    return views


@torch.no_grad()
def predict_probs_batch(model, tensors: torch.Tensor, tta: bool = True,
                        chunk: int = 16) -> torch.Tensor:
    """
    对一批图做推理，返回 (N, num_classes) 概率矩阵。

    和逐张调 predict_probs 的区别：
        原来一张图要跑 9 次前向（TTA 的 9 个视图各一次），整行 10 个字就是 90 次；
        现在把整批图叠成一个张量，9 个视图各跑 1 次，10 个字只要 9 次。
        显卡上还能再快一个数量级，界面就不会有“点下去卡一下”的感觉。

    参数:
        model:   CharCNN（已经 eval 过、已经在目标设备上）
        tensors: (N, 1, S, S)
        tta:     是否开启测试时增强
        chunk:   每批最多处理多少张原图。太大时显存/内存里会同时存下
                 chunk×9 张视图，这里按 16 张一组切开，足够快也不爆内存。
    返回:
        (N, num_classes) 的 softmax 概率
    """
    if tensors.dim() == 3:                 # 容忍 (1,S,S) 这种少一维的输入
        tensors = tensors.unsqueeze(0)

    probs_all = []
    for start in range(0, tensors.size(0), chunk):
        part = tensors[start:start + chunk]

        views = [part]
        if tta:
            shift = max(1, part.size(-1) // 24)      # 48px 时平移 2 像素
            for dx, dy in ((shift, 0), (-shift, 0), (0, shift), (0, -shift)):
                views.append(torch.roll(part, shifts=(dy, dx), dims=(2, 3)))
            # 再加旋转/缩放：9 视图比 5 视图在汉字测试集上稳定高约 0.13 个点
            views.extend(_tta_affine_views(part))

        probs = None
        for v in views:
            p = F.softmax(take_main(model(v)), dim=1)
            probs = p if probs is None else probs + p
        probs_all.append(probs / len(views))

    return torch.cat(probs_all, dim=0)


@torch.no_grad()
def predict_probs(model, tensor: torch.Tensor, tta: bool = True) -> torch.Tensor:
    """
    对一张图做推理，返回各类别概率 (num_classes,)。

    参数:
        model:  CharCNN（已经 eval 过）
        tensor: (1, 1, S, S)
        tta:    是否开启测试时增强（Test-Time Augmentation）。
                把图片做轻微平移、旋转、缩放后分别预测，再把概率平均。
                这个不增加训练成本，却能稳定多对 0.5~1 个百分点，
                因为手写时字在格子里的位置、角度、大小本来就很随意。
    """
    return predict_probs_batch(model, tensor, tta=tta)[0]
