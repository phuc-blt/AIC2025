import os
import numpy as np
from tqdm import tqdm
from Models.beit_encoder import BEiTBertEncoder

class BEITRetrieval:
    def __init__(self, keyframe_embeddings: dict[str, np.ndarray]):
        self.keyframe_embeddings = keyframe_embeddings

    def cosine_similarity(self, a, b):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return np.dot(a, b)

    def search(self, query_emb, top_k=10):
        results = []
        for fname, emb in self.keyframe_embeddings.items():
            if emb.ndim > 1:
                emb = emb.mean(axis=0)
            sim = self.cosine_similarity(query_emb, emb)
            results.append((fname, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

if __name__ == "__main__":
    # === Đường dẫn file .npy đã nén toàn bộ dict ===
    npy_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddingss/BEiTBERT/L01_V002.npy"

    # Load dict embedding
    print(f"📂 Loading embedding từ file: {npy_path}")
    keyframe_embeddings = np.load(npy_path, allow_pickle=True).item()

    # Init encoder và encode truy vấn
    encoder = BEiTBertEncoder()
    query = "A photo of Ben Thanh Market in Ho Chi Minh City"
    query_emb = encoder.get_text_features(query)

    # Tìm ảnh giống nhất
    retriever = BEITRetrieval(keyframe_embeddings)
    results = retriever.search(query_emb, top_k=20)

    print(f"\n🔍 Query: \"{query}\" — vector shape: {query_emb.shape}")
    print("🎯 Top retrieval results:")
    for i, (fname, score) in enumerate(results, 1):
        print(f"{i:02d}. {fname:<40} | Similarity: {score:.4f}")
