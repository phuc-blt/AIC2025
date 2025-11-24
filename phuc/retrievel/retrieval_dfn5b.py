import os
import numpy as np
from tqdm import tqdm
from DFN5B.dfn5b_encoder import DFN5BEncoder
from DFN5B.dfn5b_retrieval import DFN5BRetrieval

embedding_folder = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embeddings/DFN5B"
keyframe_embeddings = {}

for file in tqdm(os.listdir(embedding_folder)):
    if file.endswith(".npy"):
        emb = np.load(os.path.join(embedding_folder, file))
        emb = emb.reshape(-1)
        keyframe_embeddings[file] = emb

encoder = DFN5BEncoder()
retriever = DFN5BRetrieval(keyframe_embeddings)

query = "a man riding a bike on a street in the city"
query_emb = encoder.encode_text(query)
results = retriever.search(query_emb, top_k=10)

for fname, score in results:
    print(f"Frame: {fname} | Similarity: {score:.4f}")
