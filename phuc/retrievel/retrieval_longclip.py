import os, numpy as np
from tqdm import tqdm
from LongClip.longclip_encoder import LongCLIPEncoder

class LongCLIPRetrieval:
    def __init__(self, emb_folder:str):
        self.kv = {}
        for fn in tqdm(sorted(os.listdir(emb_folder))):
            if fn.endswith(".npy"):
                self.kv[fn] = np.load(os.path.join(emb_folder, fn))

    def cosine(self, a, b):
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        return float(np.dot(a, b))

    def search(self, q_emb, top_k=10):
        res = [(fn, self.cosine(q_emb, emb)) for fn, emb in self.kv.items()]
        return sorted(res, key=lambda x: x[1], reverse=True)[:top_k]

if __name__=="__main__":
    encoder = LongCLIPEncoder()
    retriever = LongCLIPRetrieval("/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/LongCLIP")
    query = "a man riding a bike on a street in the city"
    q_emb = encoder.encode_text(query)
    for fn, sc in retriever.search(q_emb, 10):
        print(f"{fn} | {sc:.4f}")
