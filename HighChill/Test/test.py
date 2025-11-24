import sys
import os
import numpy as np
import faiss
import pickle
from tqdm import tqdm
import logging

# Thêm path
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss')

from encoder_metaclip import MetaCLIP_Encoder
from Class.Utils import Utils

# === Logging setup ===
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FAISS_Test")

# === Paths ===
FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot"

# === FAISS indexing function ===
def indexing_methods_faiss(
    model_features_path: str,
    size_of_embedding: int,
    subset_folders: list = None,
    index_type: str = "FlatIP",
    hnsw_m: int = 32,
    index_save_path: str = None,
    N_THREADS: int = 20
):
    faiss.omp_set_num_threads(N_THREADS)

    if index_save_path and os.path.exists(index_save_path):
        logger.info("Loading FAISS index from disk...")
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        with open(index_save_path + '_db.pkl', 'rb') as f:
            db = pickle.load(f)
        return db, faiss_db

    logger.info("Building FAISS index...")
    
    if index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    elif index_type == "FlatIP":
        faiss_db = faiss.IndexFlatIP(size_of_embedding)
    elif index_type == "L2":
        faiss_db = faiss.IndexFlatL2(size_of_embedding)
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    db = []
    paths = [os.path.join(model_features_path, f) for f in os.listdir(model_features_path) if f.endswith('.npy')]

    for feat_npy in tqdm(paths, desc='Adding features to index'):
        video_name = os.path.splitext(os.path.basename(feat_npy))[0]
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue
        if "K" in video_name:
            continue
        feats_arr = np.load(feat_npy)

        if feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)
        elif feats_arr.ndim != 2:
            raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")

        for idx in range(feats_arr.shape[0]):
            db.append((video_name, idx))

        faiss_db.add(feats_arr.astype('float32'))

    db = dict(enumerate(db))
    logger.info(f"FAISS index built with {len(db)} vectors")
    return db, faiss_db

# === Load FAISS và MetaCLIP ===
db, faiss_db = indexing_methods_faiss(FEATURES_PATH, 1024, subset_folders=None, index_type="FlatIP")
metaclip = MetaCLIP_Encoder()
utils = Utils(metaclip, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATH)

# === Kiểm tra 10 frame đầu tiên của video L21_V022 ===
video_name_to_check = "L21_V022"
frames_found = []

for idx, (video_name, frame_idx) in db.items():
    if video_name == video_name_to_check:
        frames_found.append((idx, frame_idx))
        if len(frames_found) >= 10:
            break  # chỉ lấy 10 frame đầu

if not frames_found:
    logger.info(f"No frames found for video {video_name_to_check} in db")
else:
    logger.info(f"First 10 frames for video {video_name_to_check}:")
    for idx, frame_idx in frames_found:
        logger.info(f"Index in db: {idx}, Frame ID: {frame_idx}")
