import os
import numpy as np
from tqdm import tqdm
from MetaCLIP.encoder_metaclip import MetaCLIP_Encoder


class MetaCLIPRetrieval:
    def __init__(self, keyframe_embeddings: dict):
        self.keyframe_embeddings = keyframe_embeddings

    def cosine_similarity(self, query_emb: np.ndarray, keyframe_emb: np.ndarray) -> float:
        # Flatten if necessary
        if query_emb.ndim > 1:
            query_emb = query_emb.squeeze(0)
        if keyframe_emb.ndim > 1:
            keyframe_emb = keyframe_emb.squeeze(0)

        # Normalize
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        keyframe_norm = keyframe_emb / (np.linalg.norm(keyframe_emb) + 1e-8)

        # Dot product = cosine similarity
        score = np.dot(query_norm, keyframe_norm)
        return float(score)

    def search(self, query_emb: np.ndarray, top_k: int = 10) -> list:
        results = []
        for fname, emb in self.keyframe_embeddings.items():
            score = self.cosine_similarity(query_emb, emb)
            results.append((fname, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


def load_keyframe_embeddings(embedding_folder: str) -> dict:
    keyframe_embeddings = {}
    for file in tqdm(sorted(os.listdir(embedding_folder))):
        if file.endswith(".npy"):
            emb = np.load(os.path.join(embedding_folder, file))
            if emb.ndim > 1:
                emb = emb.squeeze(0)
            keyframe_embeddings[file] = emb
    return keyframe_embeddings


if __name__ == "__main__":
    # Update your path
    embedding_folder = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/MetaCLIP"
    keyframe_embeddings = load_keyframe_embeddings(embedding_folder)

    encoder = MetaCLIP_Encoder()
    query = "a man riding a bike on a street in the city"
    query_emb = encoder.encode_text(query)

    retriever = MetaCLIPRetrieval(keyframe_embeddings)
    results = retriever.search(query_emb, top_k=10)

    for fname, score in results:
        print(f"Frame: {fname} | Similarity: {score:.4f}")
