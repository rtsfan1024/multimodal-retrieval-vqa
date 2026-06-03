# -*- coding: utf-8 -*-
# 请先安装依赖包：open-clip-torch pillow faiss-cpu torch numpy transformers
# 以图搜图用法：python VQA.py 000000003192.jpg 5
# 附带VQA用法：python VQA.py 000000003192.jpg 5 It seems an ice cream --vqa "Is this a pizza?"

import os, sys, json
import torch
import numpy as np
from PIL import Image
import faiss
import open_clip
# 【核心修改1】导入适合 BLIP-1 的处理器和模型类
from transformers import BlipProcessor, BlipForQuestionAnswering

import warnings
# 顺手帮你把之前烦人的 UserWarning 警告给静音掉，让控制台输出更干净
warnings.filterwarnings("ignore", category=UserWarning)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_BASE_URL", "https://hf-mirror.com")

# 数据路径（image和caption）
IMG_DIR  = "coco/train2017"
CAP_JSON = "coco/annotations/captions_preview.json"

# 读取JSON，聚合相同image_id的captions
def load_pairs(caption_json_path, img_dir):
    with open(caption_json_path, "r") as f:
        data = json.load(f)

    if isinstance(data, dict) and "annotations" in data:
        anns = data["annotations"]
    elif isinstance(data, list):
        anns = data
    else:
        raise ValueError("JSON 格式不对")

    buckets = {}
    for a in anns:
        iid = a["image_id"]
        cap = a.get("caption", "").strip()
        if not cap:
            continue
        buckets.setdefault(iid, []).append(cap)

    pairs = []
    for iid, caps in buckets.items():
        fpath = os.path.join(img_dir, f"{iid:012d}.jpg")
        if os.path.exists(fpath):
            pairs.append({"image_id": iid, "path": fpath, "captions": caps})

    if not pairs:
        print("没有找到有效的‘图片-caption’对，请检查路径")
        sys.exit(1)

    return pairs

# 加在OpenCLIP模型与预处理，优先选择GPU
def load_model():
    device = pick_device()
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model = model.to(device).eval()
    return model, preprocess, tokenizer, device

# 对图像库中的所有图片提取、归一化
def encode_gallery(pairs, model, preprocess, device):
    img_feats, img_meta = [], []
    with torch.inference_mode():
        for p in pairs:
            img = Image.open(p["path"]).convert("RGB")
            img_t = preprocess(img).unsqueeze(0).to(device)
            img_feats.append(model.encode_image(img_t).cpu().numpy()[0])
            img_meta.append(p)
    img_feats = np.stack(img_feats).astype("float32")
    img_feats = img_feats / np.linalg.norm(img_feats, axis=-1, keepdims=True)
    return img_feats, img_meta

# 建立FAISS内积索引
def build_index(img_feats):
    d = img_feats.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(img_feats)
    return index

# 对要查询的图片提取归一化向量
def encode_query_image(query_path, model, preprocess, device):
    if not os.path.exists(query_path):
        print(f"错误: 查询图片 {os.path.basename(query_path)} 不存在于 {os.path.dirname(query_path)}")
        sys.exit(1)
    with torch.no_grad():
        qimg = Image.open(query_path).convert("RGB")
        qimg_t = preprocess(qimg).unsqueeze(0).to(device)
        qfeat = model.encode_image(qimg_t)
        qfeat = qfeat / qfeat.norm(dim=-1, keepdim=True)
        qfeat = qfeat.cpu().numpy().astype("float32")
    return qfeat

# 把一段文本编码成查询向量
def encode_query_text(query_text, model, tokenizer, device):
    with torch.no_grad():
        tok = tokenizer([query_text]).to(device)
        tfeat = model.encode_text(tok)
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
        tfeat = tfeat.cpu().numpy().astype("float32")
    return tfeat

# 检索并且打印结果
def search_and_print(index, qvec, img_meta, top_k, header="检索结果 TopK"):
    if top_k < 1:
        print("TopK 必须 >= 1")
        sys.exit(1)
    if top_k > len(img_meta):
        print(f"警告: TopK={top_k} 超过库大小({len(img_meta)}), 自动设置为 {len(img_meta)}")
        top_k = len(img_meta)

    D, I = index.search(qvec, k=top_k)
    print(f"\n{header}:")
    for rank, idx in enumerate(I[0]):
        meta = img_meta[idx]
        print(f"#{rank+1} | {meta['path']} | caption示例: {meta['captions'][0]} | 相似度={D[0][rank]:.4f}")

# 选设备（CUDA > MPS > CPU）
def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# 【核心修改2】彻底重写问答函数，无缝适配下好的 1.5G 模型的灵魂与骨架
def vqa_blip1(image_path, question, model_id="Salesforce/blip-vqa-base", max_new_tokens=30):
    device = pick_device()
    # BLIP-1 模型较小，在消费级显卡上用 float32 最稳妥，不易触发精度截断报错
    dtype = torch.float32 

    cache_dir = os.path.expanduser("~/.cache/huggingface")
    offline = os.getenv("HF_HUB_OFFLINE", "0") == "1"

    try:
        # 绝不重复下载！优先直接抓取你刚才已经 100% 下载好的本地模型缓存
        processor = BlipProcessor.from_pretrained(model_id, local_files_only=True, cache_dir=cache_dir)
        model = BlipForQuestionAnswering.from_pretrained(
            model_id, torch_dtype=dtype, local_files_only=True, cache_dir=cache_dir
        ).to(device)
    except Exception as e:
        if offline:
            raise RuntimeError("[VQA] 处于离线模式，但本地未找到模型缓存。") from e
        print("[VQA] 本地缓存未找到，尝试联网下载...")
        processor = BlipProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        model = BlipForQuestionAnswering.from_pretrained(model_id, torch_dtype=dtype, cache_dir=cache_dir).to(device)

    image = Image.open(image_path).convert("RGB")
    clean_q = question.strip()

    # BLIP-1 的 VQA 格式非常直接，不需要繁琐的 Prompt 拼接
    inputs = processor(images=image, text=clean_q, return_tensors="pt").to(device)

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens)

    # 完美解码出干净简练的答案
    answer = processor.decode(out[0], skip_special_tokens=True)

    print(f"\n[VQA] Q: {question}")
    print(f"      A: {answer}")
    return answer


def main():
    if len(sys.argv) < 3:
        print("用法: python VQA.py <图片文件名> <TopK>")
        print("用法2（以图+以文）: python VQA.py <图片文件名> <TopK> <文本查询...>")
        print("用法3（附带VQA）  : python VQA.py <图片文件名> <TopK> <文本查询...> --vqa <你的问题>")
        sys.exit(1)

    query_fname = sys.argv[1]
    top_k = int(sys.argv[2])

    # 解析可含文本检索与 --vqa 的动态参数
    tail = sys.argv[3:] if len(sys.argv) > 3 else []
    vqa_question = None
    if "--vqa" in tail:
        vqa_pos = tail.index("--vqa")
        text_query = " ".join(tail[:vqa_pos]).strip() if vqa_pos > 0 else None
        vqa_question = " ".join(tail[vqa_pos+1:]).strip() or None
    else:
        text_query = " ".join(tail).strip() if tail else None

    # 加载数据
    pairs = load_pairs(CAP_JSON, IMG_DIR)
    query_path = os.path.join(IMG_DIR, query_fname)
    print(f"查询图片: {query_path}, TopK={top_k}")
    print(f"[INFO] 样本图像数: {len(pairs)}")

    # 模型与索引
    model, preprocess, tokenizer, device = load_model()
    img_feats, img_meta = encode_gallery(pairs, model, preprocess, device)
    index = build_index(img_feats)

    # 查询与检索
    qvec = encode_query_image(query_path, model, preprocess, device)
    search_and_print(index, qvec, img_meta, top_k)

    # 以文搜图
    if text_query:
        qvec_txt = encode_query_text(text_query, model, tokenizer, device)
        search_and_print(index, qvec_txt, img_meta, top_k, header=f"【以文搜图】TopK（查询文本：{text_query}）")

    # 【核心修改3】VQA 问答入口无缝换绑为新函数 vqa_blip1
    if vqa_question:
        if text_query:
            Dtxt, Itxt = index.search(qvec_txt, k=1)
            vqa_path = img_meta[Itxt[0][0]]["path"]
        else:
            Dimg, Iimg = index.search(qvec, k=1)
            vqa_path = img_meta[Iimg[0][0]]["path"]

        vqa_blip1(vqa_path, vqa_question)

if __name__ == "__main__":
    main()