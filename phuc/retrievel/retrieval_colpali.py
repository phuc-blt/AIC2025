import os
import numpy as np
from tqdm import tqdm
from colpali.colpali_encoder import ColPaliEncoder

class ColPaliRetrieval:
    def __init__(self, keyframe_embeddings):
        self.keyframe_embeddings = keyframe_embeddings

    def late_interaction_score(self, query_emb, keyframe_emb):
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        if keyframe_emb.ndim == 1:
            keyframe_emb = keyframe_emb.reshape(1, -1)

        query_norm = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
        keyframe_norm = keyframe_emb / np.linalg.norm(keyframe_emb, axis=1, keepdims=True)

        sim_matrix = np.einsum('id,jd->ij', query_norm, keyframe_norm)
        max_sim_per_query_token = np.max(sim_matrix, axis=1)
        score = np.mean(max_sim_per_query_token)
        return score

    def search(self, query_emb, top_k=10):
        results = []
        for fname, emb in self.keyframe_embeddings.items():
            score = self.late_interaction_score(query_emb, emb)
            results.append((fname, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

# Load embeddings
embedding_folder = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/ColPali"
keyframe_embeddings = {}

for file in tqdm(sorted(os.listdir(embedding_folder))):
    if file.endswith(".npy"):
        emb = np.load(os.path.join(embedding_folder, file), allow_pickle=False)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        keyframe_embeddings[file] = emb

# Encode query text
encoder = ColPaliEncoder()
query = "a man riding a bike on a street in the city"
query_emb = encoder.encode_text(query)

retriever = ColPaliRetrieval(keyframe_embeddings)
results = retriever.search(query_emb, top_k=10)

for fname, score in results:
    print(f"Frame: {fname} | Score: {score:.4f}")
