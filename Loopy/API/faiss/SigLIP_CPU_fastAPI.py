import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
from fastapi import FastAPI, Request, Form
from fastapi.middleware.cors import CORSMiddleware
import os 
import numpy as np
from tqdm import tqdm
import faiss
from Class.SigLIP import SigLIP
import time
from Class.Utils import Utils
import pickle
from typing import Union

def indexing_methods_faiss(model_features_path, subset_folders=None,
                           index_type="HNSW", nlist=100, m=8, hnsw_m=32, training_sample_size=100000,
                           index_save_path=None, N_THREADS=20):
    """
    Index features using FAISS with optimizations to reduce load time.
    Dynamically determines the embedding size from the feature files.
    """
    # Set the number of threads for FAISS operations
    faiss.omp_set_num_threads(N_THREADS)
    
    # Check if the index already exists
    if index_save_path and os.path.exists(index_save_path):
        print("Loading index from disk with multiple threads...")
        # Use memory-mapped index
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        with open(index_save_path + '_db.pkl', 'rb') as f:
            db = pickle.load(f)
        return db, faiss_db

    # Build the index if it doesn't exist
    print("Building the FAISS index...")
    
    # Filter only .npy files
    file_list = sorted([f for f in os.listdir(model_features_path) if f.endswith('.npy')])
    if not file_list:
        raise ValueError(f"No .npy files found in {model_features_path}")
    
    # Determine embedding size dynamically from the first feature file
    first_feat_file = os.path.join(model_features_path, file_list[0])
    feats_arr = np.load(first_feat_file)
    
    # Ensure 2D array and extract embedding size
    if feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
        feats_arr = feats_arr.squeeze(axis=1)
    elif feats_arr.ndim == 1:
        feats_arr = feats_arr.reshape(1, -1)
    elif feats_arr.ndim != 2:
        raise ValueError(f"Invalid shape for features in file {file_list[0]}: {feats_arr.shape}")
    
    size_of_embedding = feats_arr.shape[1]  # Dynamically set the embedding size
    print(f"Detected embedding size: {size_of_embedding}")

    # Initialize the FAISS index based on the detected embedding size
    if index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    elif index_type == "HNSWPQ":
        M = 64  # Number of subquantizers
        nbits = 8  # Bits per code
        pq_quantizer = faiss.IndexPQ(size_of_embedding, M, nbits)
        faiss_db = faiss.IndexHNSWPQ(size_of_embedding, hnsw_m)
        faiss_db.pq = pq_quantizer
    elif index_type == "FlatIP":
        # Flat index with Inner Product
        faiss_db = faiss.IndexFlatIP(size_of_embedding)
    elif index_type == "L2":
        # Flat index with L2 distance (Euclidean)
        faiss_db = faiss.IndexFlatL2(size_of_embedding)
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    # Load and add features
    db = []
    for feat_npy in tqdm(file_list, desc='Adding features to index'):
        video_name = feat_npy.split('.')[0]
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue

        feats_arr = np.load(os.path.join(model_features_path, feat_npy))

        # Ensure 2D array
        if feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
            feats_arr = feats_arr.squeeze(axis=1)
        elif feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)
        elif feats_arr.ndim != 2:
            raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")

        # Verify that the embedding size matches
        if feats_arr.shape[1] != size_of_embedding:
            raise ValueError(f"Embedding size mismatch in file {feat_npy}: expected {size_of_embedding}, got {feats_arr.shape[1]}")
        
        num_vectors = feats_arr.shape[0]

        # Build db mapping
        for idx in range(num_vectors):
            instance = (video_name, idx)
            db.append(instance)

        # Add to index
        faiss_db.add(feats_arr.astype('float32'))

    db = dict(enumerate(db))  # Index mapping

    # Save the index and db to disk
    if index_save_path:
        print("Saving index to disk...")
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + '_db.pkl', 'wb') as f:
            pickle.dump(db, f)

    return db, faiss_db

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path for clip features
CLIP_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/SigLIP"
KEYFRAME_FOLDER_PATH = "/dataset/KLTN/0/frames/autoshot"
db, faiss_db = indexing_methods_faiss(CLIP_FEATURES_PATH, subset_folders=None, index_type="FlatIP")
SigLIP = SigLIP()
Utils = Utils(SigLIP, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATH)

@app.get("/predict")
async def predict_get(text: str):
    start = time.time()
    if "/L" in text:
        search_results = Utils.search_image(text)
    else:
        search_results = Utils.search_text(text)
    end = time.time()
    print(f"Time taken: {end - start:.4f} seconds")
    return {"success": True,"request_type": "SigLIP", "results": search_results}

@app.post("/predict")
async def predict_post(text: str = Form(...)):
    start = time.time()
    if "/L" in text:
        search_results = Utils.search_image(text)
    else:
        search_results = Utils.search_text(text)
    end = time.time()
    print(f"Time taken: {end - start:.4f} seconds")
    return {"success": True,"request_type": "SigLIP", "results": search_results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8393)