import os
import numpy as np
from tqdm import tqdm
from Laion.openclip_encoder import OpenCLIPG14Encoder

class OpenCLIPRetrieval:
    def __init__(self, keyframe_embeddings):
        self.keyframe_embeddings = keyframe_embeddings

    def cosine_similarity(self, a, b):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return np.dot(a, b)

    def search(self, query_emb, top_k=10):
        results = []
        for fname, emb in self.keyframe_embeddings.items():
            sim = self.cosine_similarity(query_emb, emb)
            results.append((fname, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


# Load keyframe embeddings
embedding_folder = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/OpenCLIP"
keyframe_embeddings = {}

for file in tqdm(sorted(os.listdir(embedding_folder))):
    if file.endswith(".npy"):
        emb = np.load(os.path.join(embedding_folder, file))
        keyframe_embeddings[file] = emb

# Encode query
encoder = OpenCLIPG14Encoder()
query = "a man riding a bike on a street in the city"
query_emb = encoder.get_text_features(query)

# Retrieve
retriever = OpenCLIPRetrieval(keyframe_embeddings)
results = retriever.search(query_emb, top_k=10)

for fname, score in results:
    print(f"Frame: {fname} | Similarity: {score:.4f}")
