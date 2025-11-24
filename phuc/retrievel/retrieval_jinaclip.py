import os
import numpy as np
from tqdm import tqdm
from JinnaClip.jinnaclip_encoder import JinaCLIPv2Encoder

class JinaCLIPv2Retrieval:
    def __init__(self, emb_folder):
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
    emb_folder = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/JINNACLIP"
    retriever = JinaCLIPv2Retrieval(emb_folder)
    encoder = JinaCLIPv2Encoder()

    query = "a man riding a bike on a street in the city"
    q_emb = encoder.encode_text(query)

    for fname, score in retriever.search(q_emb, top_k=10):
        print(f"{fname} | {score:.4f}")
