import os
import io
import csv
import sys
import glob
import time
import json
import math
import torch
import numpy as np
from typing import List, Tuple
from PIL import Image
from tqdm import tqdm
from Models.llm2clip import LLM2CLIP
# ============ cấu hình đường dẫn ============
FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Feature/LLM2CLIPS"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot"
os.makedirs(FEATURES_PATH, exist_ok=True)

# ======= nhập class LLM2CLIP của bạn (dán class vào cùng file hoặc import) =======
# from your_llm2clip_file import LLM2CLIP
# --- DÁN CLASS LLM2CLIP CỦA BẠN Ở ĐÂY (rút gọn vì đã có ở tin nhắn trước) ---

# ----------------------- tiện ích -----------------------
def _is_image(p: str) -> bool:
    ext = os.path.splitext(p)[-1].lower()
    return ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

def _save_npz(index_fp: str, feats: np.ndarray, paths: List[str]):
    np.savez_compressed(index_fp, feats=feats, paths=np.array(paths, dtype=object))

def _load_npz(index_fp: str) -> Tuple[np.ndarray, List[str]]:
    data = np.load(index_fp, allow_pickle=True)
    feats = data["feats"]
    paths = data["paths"].tolist()
    return feats, paths

def _cosine_topk(query: np.ndarray, feats: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    # feats & query đã L2-normalize → cosine = dot
    scores = feats @ query.T  # [N,1]
    scores = scores.squeeze(1)  # [N]
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return idx, scores[idx]

def _maybe_import_faiss():
    try:
        import faiss
        return faiss
    except Exception:
        return None

# ----------------------- build index -----------------------
def build_or_load_index(
    embedder: "LLM2CLIP",
    frames_dir: str,
    index_fp: str,
    batch_size: int = 32
) -> Tuple[np.ndarray, List[str]]:
    """
    Tạo (hoặc nạp lại) index .npz gồm:
      - feats: [N, D] (đã L2-normalize, float32)
      - paths: list[str]
    """
    if os.path.isfile(index_fp):
        print(f"[INFO] Loading index from: {index_fp}")
        feats, paths = _load_npz(index_fp)
        return feats.astype(np.float32, copy=False), paths

    print(f"[INFO] Scanning frames in: {frames_dir}")
    img_paths = sorted([p for p in glob.glob(os.path.join(frames_dir, "**", "*"), recursive=True) if _is_image(p)])
    if not img_paths:
        raise FileNotFoundError(f"No images found under: {frames_dir}")

    all_feats = []
    paths = []

    print(f"[INFO] Extracting features for {len(img_paths)} images ...")
    for i in tqdm(range(0, len(img_paths), batch_size)):
        batch = img_paths[i:i+batch_size]
        batch_feats = []
        for pth in batch:
            try:
                feat = embedder.get_image_features(pth)  # [1, D], L2-norm, numpy
                batch_feats.append(feat.astype(np.float32))
                paths.append(pth)
            except Exception as e:
                print(f"[WARN] skip {pth}: {e}")
        if batch_feats:
            all_feats.append(np.concatenate(batch_feats, axis=0))

    feats = np.concatenate(all_feats, axis=0)  # [N, D]
    print(f"[INFO] Saving index to: {index_fp} (N={feats.shape[0]}, D={feats.shape[1]})")
    _save_npz(index_fp, feats, paths)
    return feats, paths

# ----------------------- FAISS wrapper -----------------------
class FaissSearcher:
    def __init__(self, feats: np.ndarray):
        faiss = _maybe_import_faiss()
        if faiss is None:
            self.faiss = None
            self.feats = feats  # numpy fallback
            return
        self.faiss = faiss
        dim = feats.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # cosine ~ inner-product (đã L2-norm)
        self.index.add(feats.astype(np.float32))

    def search(self, query: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        query: [D] or [1, D], đã L2-norm
        return: (idx[k], scores[k])
        """
        if query.ndim == 1:
            query = query[None, :]
        if self.faiss is None:
            idx, scores = _cosine_topk(query.astype(np.float32), self.feats, k)
            return idx, scores
        # FAISS
        D, I = self.index.search(query.astype(np.float32), k)
        return I[0], D[0]

# ----------------------- truy vấn -----------------------
def search_text(
    embedder: "LLM2CLIP",
    text: str,
    searcher: FaissSearcher,
    paths: List[str],
    topk: int = 10
):
    txt_feat = embedder.get_text_features(text)  # [1, D], numpy, L2
    idx, scores = searcher.search(txt_feat.squeeze(0), k=topk)
    return [(paths[i], float(scores[j])) for j, i in enumerate(idx)]

def search_image(
    embedder: "LLM2CLIP",
    image_path: str,
    searcher: FaissSearcher,
    paths: List[str],
    topk: int = 10
):
    img_feat = embedder.get_image_features(image_path)  # [1, D], numpy, L2
    idx, scores = searcher.search(img_feat.squeeze(0), k=topk)
    return [(paths[i], float(scores[j])) for j, i in enumerate(idx)]

# ----------------------- main demo -----------------------
def main():
    # 1) Khởi tạo embedder (dùng cache cho model/tokenizer/processor)
    embedder = LLM2CLIP(cache_dir=FEATURES_PATH)

    # 2) Build/nạp index
    index_fp = os.path.join(FEATURES_PATH, "llm2clip_index.npz")
    feats, paths = build_or_load_index(embedder, KEYFRAME_FOLDER_PATH, index_fp)

    # 3) Tạo searcher (FAISS nếu có, fallback numpy)
    searcher = FaissSearcher(feats)

    # 4) Demo: text → image
    demo_texts = [
        "Một người đi xe máy đội mũ bảo hiểm màu đen chạy qua giao lộ đông đúc, đèn giao thông màu xanh, có biển quảng cáo lớn với tông màu xanh dương bên phải khung hình.",
    ]
    for q in demo_texts:
        print("\n=== TEXT QUERY:", q)
        results = search_text(embedder, q, searcher, paths, topk=10)
        for rank, (p, s) in enumerate(results, 1):
            print(f"{rank:2d}. {s:.4f}  {p}")

    # 5) Demo: image → image (đổi bằng 1 ảnh có thật trong frames)
    #   Lấy đại 1 ảnh trong index làm query
    if paths:
        qimg = paths[min(0, len(paths)-1)]
        print("\n=== IMAGE QUERY:", qimg)
        results = search_image(embedder, qimg, searcher, paths, topk=10)
        for rank, (p, s) in enumerate(results, 1):
            print(f"{rank:2d}. {s:.4f}  {p}")

    # 6) Lưu kết quả ví dụ vào CSV
    out_csv = os.path.join(FEATURES_PATH, "retrieval_sample.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_type", "query", "rank", "score", "path"])
        # text
        for q in demo_texts:
            res = search_text(embedder, q, searcher, paths, topk=10)
            for i, (p, s) in enumerate(res, 1):
                writer.writerow(["text", q, i, f"{s:.6f}", p])
        # image
        if paths:
            qimg = paths[min(0, len(paths)-1)]
            res = search_image(embedder, qimg, searcher, paths, topk=10)
            for i, (p, s) in enumerate(res, 1):
                writer.writerow(["image", qimg, i, f"{s:.6f}", p])
    print(f"\n[INFO] Saved sample retrieval to: {out_csv}")

if __name__ == "__main__":
    main()
