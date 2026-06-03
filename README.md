# Multimodal Retrieval & VQA

基于 **CLIP** 和 **BLIP** 系列模型的多模态检索与视觉问答系统，支持以图搜图、以文搜图、视觉问答三大核心能力。

## 功能概览

| 功能 | 说明 | 使用的模型 |
|------|------|------------|
| 以图搜图 | 输入一张查询图片，返回库中最相似的 Top-K 张图片 | OpenCLIP (ViT-B-32) + FAISS |
| 以文搜图 | 输入一段文本描述，返回最匹配的 Top-K 张图片 | OpenCLIP (ViT-B-32) + FAISS |
| 视觉问答 (VQA) | 对检索结果中的图片进行自然语言提问，获取答案 | BLIP-1 / BLIP-2 |

## 技术栈

- **OpenCLIP** — 开源 CLIP 实现，使用 `ViT-B-32` 架构（`openai` 预训练权重），将图片和文本映射到同一向量空间
- **FAISS** — Facebook 开源的高效向量相似度检索库，使用内积（IndexFlatIP）索引
- **Transformers (Hugging Face)** — 加载 BLIP 系列视觉问答模型
- **PyTorch** — 深度学习推理框架
- **Pillow** — 图像读取与预处理

## 项目结构

```
multimodal-retrieval-vqa/
├── CLIP.py                    # 基础版：以图搜图
├── VQA.py                     # 完整版：以图搜图 + 以文搜图 + VQA (BLIP-2)
├── VQA_blip-vqa-base.py       # 轻量版：以图搜图 + 以文搜图 + VQA (BLIP-1)
├── coco/                      # COCO 数据集（需自行下载，见下方说明）
│   ├── train2017/             # 训练集图片
│   └── annotations/           # 标注文件
│       └── captions_preview.json
├── README.md
└── .gitignore
```

## 数据来源与下载

### COCO 2017 数据集

本项目使用 [COCO (Common Objects in Context)](https://cocodataset.org/) 2017 训练集作为图片库和标注来源。

| 资源 | 文件 | 大小 | 下载地址 |
|------|------|------|----------|
| 训练集图片 | `train2017.zip` | ~19 GB | [下载](http://images.cocodataset.org/zips/train2017.zip) |
| 验证集图片 | `val2017.zip` | ~1 GB | [下载](http://images.cocodataset.org/zips/val2017.zip) |
| 训练集标注 | `annotations_trainval2017.zip` | ~241 MB | [下载](http://images.cocodataset.org/annotations/annotations_trainval2017.zip) |

> **国内镜像（推荐，速度更快）**：
> - https://cocodataset.cn/#download （官方中文社区）
> - 百度网盘等社区分享资源

### 数据准备步骤

1. 下载训练集图片并解压到 `coco/train2017/` 目录
2. 下载标注文件并解压到 `coco/annotations/` 目录
3. 本项目使用 `captions_preview.json` 作为标注文件。如果你下载的是完整的 `captions_train2017.json`，可以直接重命名或修改代码中的 `CAP_JSON` 路径：

```python
# 修改为完整标注文件路径
CAP_JSON = "coco/annotations/captions_train2017.json"
```

> **注意**：完整的 COCO 训练集约有 118,287 张图片，首次运行完整数据集的索引构建可能需要较长时间。建议先用少量图片进行测试。

### 模型权重下载

模型权重会在首次运行时自动从 Hugging Face 下载并缓存到本地。如需手动预下载：

| 模型 | 用途 | 模型大小 | HuggingFace 地址 |
|------|------|----------|------------------|
| OpenCLIP ViT-B-32 | 图文向量编码 | ~350 MB | 自动下载（open_clip 库） |
| BLIP-1 (`blip-vqa-base`) | 视觉问答 | ~1.5 GB | [Salesforce/blip-vqa-base](https://huggingface.co/Salesforce/blip-vqa-base) |
| BLIP-2 (`blip2-opt-2.7b`) | 视觉问答 | ~15 GB | [Salesforce/blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b) |

> **网络提示**：如果无法直接访问 HuggingFace，代码已内置 `hf-mirror.com` 镜像支持，会自动使用国内镜像源下载。

## 安装依赖

```bash
# 建议使用 Python 3.8+
pip install open-clip-torch pillow faiss-cpu torch numpy transformers
```

> 如果有 NVIDIA GPU 且已安装 CUDA，可将 `faiss-cpu` 替换为 `faiss-gpu` 以获得更快的检索速度。

## 使用方法

### 1. 以图搜图（CLIP.py）

使用 OpenCLIP 对图片进行向量化，通过 FAISS 内积检索返回最相似的 Top-K 张图片。

```bash
python CLIP.py <查询图片文件名> <TopK>

# 示例
python CLIP.py 000000003192.jpg 5
```

**工作流程**：
1. 加载 COCO 图片库，用 OpenCLIP 提取图片特征并归一化
2. 构建 FAISS 内积索引
3. 对查询图片提取特征，执行 Top-K 检索
4. 输出相似度排名及对应 caption

### 2. 以图搜图 + 以文搜图 + VQA（VQA.py）

在以图搜图基础上，新增文本检索和 BLIP-2 视觉问答能力。

```bash
# 以图搜图
python VQA.py <查询图片> <TopK>

# 以图搜图 + 以文搜图
python VQA.py <查询图片> <TopK> <文本查询>

# 以图搜图 + 以文搜图 + VQA
python VQA.py <查询图片> <TopK> <文本查询> --vqa "<你的问题>"

# 示例：先搜图，再用文本搜图，最后对文本检索的 Top-1 结果做问答
python VQA.py 000000003192.jpg 5 "a dog playing in the park" --vqa "What color is the dog?"
```

### 3. 轻量版 VQA（VQA_blip-vqa-base.py）

功能与 `VQA.py` 完全一致，但 VQA 部分使用 BLIP-1 (`blip-vqa-base`) 模型，体积更小（约 1.5 GB），适合显存有限的场景。

```bash
python VQA_blip-vqa-base.py <查询图片> <TopK> [文本查询] [--vqa "<问题>"]

# 示例
python VQA_blip-vqa-base.py 000000003192.jpg 5 "ice cream" --vqa "Is this a pizza?"
```

## 模型对比

| 维度 | CLIP.py | VQA.py (BLIP-2) | VQA_blip-vqa-base.py (BLIP-1) |
|------|---------|------------------|-------------------------------|
| 以图搜图 | ✅ | ✅ | ✅ |
| 以文搜图 | ❌ | ✅ | ✅ |
| 视觉问答 | ❌ | ✅ | ✅ |
| VQA 模型大小 | — | ~15 GB | ~1.5 GB |
| VQA 推理精度 | — | 高（基于 OPT-2.7B） | 中等 |
| 显存需求 | 低 | 高 | 中等 |
| 适用场景 | 纯检索 | 全功能 / GPU 充足 | 轻量部署 / 显存有限 |

## 运行效果示例

```
查询图片: coco/train2017/000000003192.jpg, TopK=5
[INFO] 样本图像数: 100

检索结果 TopK:
#1 | coco/train2017/000000003192.jpg | caption示例: A pizza sitting on top of a white plate. | 相似度=1.0000
#2 | coco/train2017/000000437432.jpg | caption示例: A table topped with a pizza and a drink. | 相似度=0.9234
...

【以文搜图】TopK（查询文本：ice cream）:
#1 | coco/train2017/000000391895.jpg | caption示例: A cone filled with ice cream on a table. | 相似度=0.2876
...

[VQA] Q: Is this a pizza?
      A: yes
```

## 常见问题

**Q: 首次运行很慢？**
A: 首次运行需要下载模型权重（从 HuggingFace 或镜像源），后续运行会使用本地缓存，速度会快很多。

**Q: 内存 / 显存不足？**
A: 建议使用 `VQA_blip-vqa-base.py`（BLIP-1 仅约 1.5 GB），或减少 COCO 图片库的规模进行测试。

**Q: 无法访问 HuggingFace？**
A: 代码已内置 `hf-mirror.com` 镜像支持，无需额外配置。如果镜像也不可用，可手动下载模型到 `~/.cache/huggingface/` 目录。

**Q: 如何使用完整 COCO 数据集？**
A: 修改代码中的 `CAP_JSON` 为 `coco/annotations/captions_train2017.json`，并确保 `coco/train2017/` 目录下有完整图片。

## License

本项目仅供学习和研究使用。COCO 数据集遵循 [COCO License](https://cocodataset.org/#termsofuse)。模型权重遵循各模型的原始许可协议。
