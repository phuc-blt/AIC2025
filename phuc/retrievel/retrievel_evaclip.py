import os
import numpy as np
from tqdm import tqdm
import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc')
from Models.evaclip_encoder import EvaCLIPEncoder


class EvaCLIPRetrieval:
    def __init__(self, keyframe_embeddings):
        self.keyframe_embeddings = keyframe_embeddings

    def cosine_similarity(self, a, b):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return np.dot(a, b)

    def search(self, query_emb, top_k=10):
        results = []
        for fname, emb in self.keyframe_embeddings.items():
            if emb.ndim > 1:
                emb = emb.mean(axis=0)  # nếu là [N, D] thì average toàn bộ frames
            sim = self.cosine_similarity(query_emb, emb)
            results.append((fname, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


if __name__ == "__main__":
    # Thư mục chứa các .npy embedding (mỗi file có shape [D] hoặc [N, D])
    embedding_folder = "/dataset/AIC_2025/SIU_ChillOut/Embedding/EvaCLIPv2"
    keyframe_embeddings = {}

    for file in tqdm(sorted(os.listdir(embedding_folder)), desc="Loading embeddings"):
        if file.endswith(".npy"):
            emb = np.load(os.path.join(embedding_folder, file))
            keyframe_embeddings[file] = emb

    # Khởi tạo encoder EvaCLIP
    encoder = EvaCLIPEncoder()

    # Encode câu truy vấn
    query = "A photo of Ben Thanh Market in Ho Chi Minh City"
    query_emb = encoder.get_text_features(query)

    # Tìm ảnh giống nhất
    retriever = EvaCLIPRetrieval(keyframe_embeddings)
    results = retriever.search(query_emb, top_k=10)

    # In kết quả
    print("\n🎯 Top retrieval results:")
    for fname, score in results:
        print(f"Frame/File: {fname} | Similarity: {score:.4f}")
