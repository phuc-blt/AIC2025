import os
import numpy as np
from tqdm import tqdm
from BEIT.beit_encoder import BEiTBertEncoder

class BEiTBertRetrieval:
    def __init__(self, emb_folder):
        # Load all precomputed image embeddings (*.npy)
        self.emb = {
            fn: np.load(os.path.join(emb_folder, fn))
            for fn in os.listdir(emb_folder) if fn.endswith(".npy")
        }

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return float(np.dot(a, b))

    def search(self, q_emb: np.ndarray, top_k=10):
        scores = [(fn, self.cosine(q_emb, emb)) for fn, emb in self.emb.items()]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

if __name__ == "__main__":
    # Đường dẫn tới thư mục chứa các embedding ảnh
    emb_folder = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/BEiTBERT"
    retriever = BEiTBertRetrieval(emb_folder)
    encoder = BEiTBertEncoder()

    # Câu truy vấn (natural language)
    query = "a man riding a bike on a street in the city"
    q_emb = encoder.encode_text(query)

    print(f"\nTop matches for query: \"{query}\"\n")
    for fname, score in retriever.search(q_emb, top_k=10):
        print(f"{fname} | similarity: {score:.4f}")
