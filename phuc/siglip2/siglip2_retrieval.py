import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SigLIP2Retrieval:
    def __init__(self, keyframe_embeddings):
        self.keyframe_embeddings = keyframe_embeddings

        # Chuyển dict -> numpy matrix để tính nhanh hơn
        self.filenames = list(keyframe_embeddings.keys())
        self.embeddings = np.array(list(keyframe_embeddings.values()))
        
        # Normalize tất cả keyframes ngay khi init
        self.embeddings = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)

    def search(self, query_emb, top_k=5):
        # Normalize query
        query_emb = query_emb / np.linalg.norm(query_emb)

        # Tính cosine similarity toàn bộ 1 lượt (rất nhanh)
        sims = np.dot(self.embeddings, query_emb)

        # Lấy top K
        top_indices = np.argsort(-sims)[:top_k]
        results = [(self.filenames[idx], sims[idx]) for idx in top_indices]
        return results
