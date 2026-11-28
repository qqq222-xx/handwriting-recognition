# 手写识别系统（单字 / 整句）

课程项目：手写数字、字母、汉字的离线识别桌面软件，附带完整的训练、评估与实验记录。

![python](https://img.shields.io/badge/Python-3.10-blue) ![pytorch](https://img.shields.io/badge/PyTorch-2.x-orange) ![platform](https://img.shields.io/badge/platform-Windows-lightgrey)

---

## 这是什么

一个能在**完全离线**状态下使用的桌面手写识别软件：

- 写在画板上 → 自动切字 → 逐字识别 → 拼成一句话
- 中英文 + 数字混写自动判断（62 类字母数字 + 3755 类汉字）
- 认错的字点一下就能改正，改过的字会攒起来自动微调模型（增量学习）
- 界面同时给 5 个候选，符合「用户从候选中选」的真实交互

当前指标（完整测试集，开 TTA，轮次由**独立验证集**挑选，未用测试集做过模型选择）：

| 任务 | 测试集 | top1 | top5 | 字符级（大小写无关） |
| --- | ---: | ---: | ---: | ---: |
| 拉丁字母数字（62 类）· 集成 | 68,405 | **89.66%** | 99.85% | 96.62% |
| 汉字（3755 类）· 扫描件口径 | 14,984 | **98.26%** | 99.93% | — |
| 汉字 · 真实鼠标书写口径 | 167 字 | **93.41%** | — | — |

> **口径说明（答辩常被追问，这里先写清）**
> 1. 拉丁 89.66% 是 `latin_cnn_v5.pt + latin_cnn_cap8000.pt` 的概率平均，开 9 视图 TTA；
> 2. 汉字 98.26% 用的是「细笔画（扫描件）专用模型」；另有「粗笔画（鼠标书写）专用模型」
>    按墨迹占比自动切换，详见 `文档/08_汉字书写介质鲁棒性实验记录.md`；
> 3. 汉字真实鼠标书写 93.41% 是在 160px 画布、笔宽约 3 像素条件下端到端测的，
>    与 98.26% 不是同一口径，不能直接比较；
> 4. 所有轮次选择都用 `dataset/<task>/val_*.npy`（`tools/make_val_split.py` 生成），
>    测试集只在最终评估时用一次。

整行（多字连写）识别，用测试集真实字图拼行端到端评测（150 行/类）：

| 行类型 | 逐字准确率 | 整行全对 | 切分失败 |
| --- | ---: | ---: | ---: |
| 纯汉字 | 98.22% | 92.00% | 0.0% |
| 字母数字 | 77.83% | 30.67% | 0% |
| 中英混写 | 86.80% | 56.00% | 0.7% |

---

## 快速开始

```bash
# 1. 安装依赖（Windows，Python 3.10 及以上）
pip install -r 手写识别训练集/requirements.txt
# 国内网络可加速：-i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 启动软件
cd 手写识别训练集
python app.py
```

Windows 用户可以直接双击 `启动手写识别.bat`。脚本会先自检 Python 与依赖，
缺什么会给出提示并停住，不会一闪而过。

> **需要 WebView2 运行时**：界面用 pywebview + Edge WebView2 渲染。
> Windows 11 自带；Windows 10 若打不开窗口，去
> https://developer.microsoft.com/microsoft-edge/webview2/ 装一次运行时。
> `启动手写识别.bat` 会检测并在缺失时提示。

> 仓库自带三个生产模型（`models/latin_cnn.pt`、`models/latin_cnn_cap8000.pt`、`models/chinese_cnn.pt`），
> 克隆下来就能直接跑，不需要训练。

---

## 目录结构

```
手写识别训练集/
  app.py              桌面软件入口（pywebview + torch）
  common.py           预处理、模型定义、TTA、训练/评估公共函数
  segment.py          整行切分（投影法 + 碎块合并 + 超宽块拆分）
  train.py            训练脚本（独立验证集选模型，测试集只报告）
  eval_latin.py       拉丁模型评估（top1/top5/字符级/逐类/分组）
  eval_chinese.py     汉字模型评估
  selfopt.py          集成权重自优化（验证集上挑权重 + 半集交叉校验）
  learn.py            增量学习（用户改正的样本微调）
  prepare_data.py     原始数据 -> 48×48 npy（需要自行下载原始数据集）
  ui/                 前端（原生 HTML/CSS/JS，无框架）
  models/             生产模型 + 评估 json + 训练历史
  文档/                00~09 全套文档（每份都有 .md 与 .docx）
tools/                评测与实验脚本
  评 估：eval_line.py（整行）、probe_segment.py（切分探针）
  验 证：check_line_case.py（单例回归）、smoke_app.py（无窗口冒烟）
  选 型：select_ensemble.py（验证集挑集成成员）
  工 具：make_val_split.py、md2docx.py、check_data.py
实验进度与明日计划_1120.md / _1121.md   开发日志（每天做了什么、数字怎么来的）
```

---

## 数据集说明（重要）

**仓库不包含数据集**，原因有两个：

1. `dataset/` 有 2.4 GB，其中汉字部分是 CASIA-HWDB 派生的，
   CASIA 使用条款**不允许再分发**；
2. MNIST / EMNIST 可以用脚本重新下载，不需要跟着仓库走。

仓库里保留了每个子任务的 `classes.json`（类别表，几 KB），
因为模型输出的第 i 个分数对应哪个字，必须靠它解释。

自己重建数据集的步骤见 `手写识别训练集/文档/05_数据集与模型说明.md`，
重建后的目录结构应是：

```
手写识别训练集/dataset/latin/{train,test,val}_images.npy
手写识别训练集/dataset/latin_cap8000/...
手写识别训练集/dataset/chinese/...
```

---

## 实验与文档

| 文档 | 内容 |
| --- | --- |
| `文档/05_数据集与模型说明.md` | 数据来源与合规、预处理、模型清单、评估口径 |
| `文档/06_实验口径修正记录.md` | 独立验证集、按验证集选模型（修掉两处数据泄露） |
| `文档/07_62类准确率上限说明.md` | 62 类 top1 的理论上限 92.9%、决定性实验、文献对照 |
| `文档/08_整行识别评测与自动字距.md` | 整行识别评测方法、三阶段结果、自动字距设计 |
| `文档/09_第三模型对比记录.md` | 宽度 40/种子 7 的第三模型：验证集选型、未采纳的理由 |

几条值得单独说的方法论：

- **不拿测试集选模型**。训练时用独立验证集（训练集切 3%）选最优轮次，
  集成成员和权重也只在验证集上选，测试集只报一次。
- **只接受统计显著的提升**。换模型要过完整测试集 + McNemar 配对检验，
  不显著就不换（第三模型就是这么被否掉的）。
- **报三个口径**：严格 62 类 top1（89.57%）、字符级大小写无关（96.56%）、
  Top-5（99.84%）。大小写同形的 C/c、O/o、S/s 在统一字高后没有视觉线索，
  严格 top1 有 92.9% 的硬上限，这件事在文档 07 里有实验证明。

---

## 复现

```bash
cd 手写识别训练集

# 训练（拉丁，8 轮基线）
python train.py --task latin --epochs 8 --width 32

# 评估（完整测试集 + TTA）
python eval_latin.py --model models/latin_cnn.pt models/latin_cnn_cap8000.pt --tta

# 整行识别评测（需要先重建 dataset）
python ../tools/eval_line.py --lines 150
```

---

## 许可

代码与文档仅用于课程学习交流。数据集（MNIST / EMNIST / CASIA-HWDB）
各自遵循其原始许可，不在本仓库内分发。