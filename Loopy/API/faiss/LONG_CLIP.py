import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os 
import numpy as np
from tqdm import tqdm
import faiss
from longclip_encoder import LongCLIPEncoder
import time
from starlette.responses import Response, StreamingResponse
from Class.Utils import Utils
import pickle
import logging
from typing import Union
from datetime import datetime
import subprocess

# === Logging setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# === FAISS Indexing ===
def indexing_methods_faiss(model_features_path, subset_folders=None,
                           index_type="HNSW", nlist=100, m=8, hnsw_m=32, training_sample_size=100000,
                           index_save_path=None, N_THREADS=20):
    """
    Index features using FAISS with optimizations to reduce load time.
    Dynamically determines the embedding size from the feature files.
    """
    faiss.omp_set_num_threads(N_THREADS)
    
    # Check if the index already exists
    if index_save_path and os.path.exists(index_save_path):
        logger.info("Loading FAISS index from disk...")
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        with open(index_save_path + '_db.pkl', 'rb') as f:
            db = pickle.load(f)
        return db, faiss_db
    
    # Build the index if it doesn't exist
    logger.info("Building the FAISS index...")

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
    logger.info(f"Detected embedding size: {size_of_embedding}")

    if index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    elif index_type == "HNSWPQ":
        M = 64  # Number of subquantizers
        nbits = 8  # Bits per code
        pq_quantizer = faiss.IndexPQ(size_of_embedding, M, nbits)
        faiss_db = faiss.IndexHNSWPQ(size_of_embedding, hnsw_m)
        faiss_db.pq = pq_quantizer
    elif index_type == "FlatIP":
        faiss_db = faiss.IndexFlatIP(size_of_embedding)
    elif index_type == "L2":
        faiss_db = faiss.IndexFlatL2(size_of_embedding)
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    db = []
    for feat_npy in tqdm(file_list, desc='Adding features to index'):
        video_name = os.path.splitext(feat_npy)[0]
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
        logger.info("Saving FAISS index to disk...")
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + '_db.pkl', 'wb') as f:
            pickle.dump(db, f)

    return db, faiss_db

# === FastAPI App ===
app = FastAPI(title="LongCLIP Search API")

# === CORS Middleware ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Middleware: Log Response Time ===
@app.middleware("http")
async def log_response_time(request: Request, call_next):
    start_time = time.time()
    response: Response = await call_next(request)
    duration = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} took {duration:.4f}s")
    response.headers["X-Process-Time"] = f"{duration:.4f}"
    return response

# === Middleware: Log Request + Response + Save Response Time ===
@app.middleware("http")
async def log_request_response(request: Request, call_next):
    '''Log full request & response details and update response time tracking'''
    import os, time, subprocess, shutil
    from datetime import datetime, timedelta
    from starlette.responses import StreamingResponse
    import json

    start_time = time.time()
    now = datetime.now()
    date_folder = now.strftime("%d%m%Y")     # Ngày: ddMMyyyy (VD: 29072025)
    time_folder = now.strftime("%H%M%S")     # Giờ: HHMMSS (VD: 103025)

    model_name = "LongCLIP"
    BASE_DIR = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Response_Logs"
    curl_response_root = os.path.join(BASE_DIR, model_name, "curl_response")

    # === XÓA CÁC THƯ MỤC > 7 NGÀY TRONG curl_response ===
    if os.path.exists(curl_response_root):
        for folder in os.listdir(curl_response_root):
            folder_path = os.path.join(curl_response_root, folder)
            if os.path.isdir(folder_path) and len(folder) == 8:
                try:
                    folder_date = datetime.strptime(folder, "%d%m%Y")
                    if (now - folder_date).days > 7:
                        shutil.rmtree(folder_path)
                        print(f"[INFO] Deleted old folder: {folder_path}")
                except Exception as e:
                    print(f"[WARNING] Skipping invalid folder {folder}: {e}")

    # === Tạo thư mục mới cho log lần này ===
    model_dir = os.path.join(curl_response_root, date_folder, time_folder)
    os.makedirs(model_dir, exist_ok=True)

    response_file = os.path.join(model_dir, "response.json")
    log_file = os.path.join(model_dir, "curl.log")
    time_json_file = os.path.join(BASE_DIR, model_name, "response_time.json")

    # Trích nội dung text từ request
    try:
        if request.method == "GET":
            text_param = request.query_params.get("text", "")
        else:
            data = await request.json()
            text_param = data.get("text", "")
    except Exception:
        text_param = ""

    # Gọi API thực tế
    response: Response = await call_next(request)

    # Đọc toàn bộ body của response
    body = b"".join([chunk async for chunk in response.body_iterator])

    # Ghi response ra file
    with open(response_file, "wb") as f:
        f.write(body)

    # Ghi thông tin header và thời gian
    duration = time.time() - start_time
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"HTTP/1.1 {response.status_code}\n")
        for k, v in response.headers.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n# Response time: {duration:.4f} s\n")
        f.write(f"Request text: {text_param}\n")

    # Gọi script cập nhật JSON tổng hợp thời gian
    update_script = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/time_response.py"
    date_time_iso = now.strftime("%Y-%m-%dT%H:%M:%S")

    subprocess.call([
        "python3", update_script, time_json_file, model_name, text_param, str(duration), date_time_iso
    ])

    return StreamingResponse(iter([body]), status_code=response.status_code, headers=dict(response.headers))

# === Load FAISS & Model ===
CLIP_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Embeddings/LongCLIP"
KEYFRAME_FOLDER_PATH = "/dataset/KLTN/0/frames/autoshot"

db, faiss_db = indexing_methods_faiss(CLIP_FEATURES_PATH, subset_folders=None, index_type="FlatIP")
LONG = LongCLIPEncoder()
Utils = Utils(LONG, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATH)

# === API GET /predict ===
class SearchRequest(BaseModel):
    text: str
@app.get("/predict")
async def predict_get(text: str):
    logger.info(f"Received GET query: {text}")
    try:
        if "/L" in text:
            search_results = Utils.search_image(text)
        else:
            search_results = Utils.search_text(text)
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    return {"success": True,"request_type": "LONGClip", "results": search_results}

# === API POST /predict ===
@app.post("/predict")
async def predict_post(text: str = Form(...)):
    logger.info(f"Received POST query: {text}")
    try:
        if "/L" in text:
            search_results = Utils.search_image(text)
        else:
            search_results = Utils.search_text(text)
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    return {"success": True,"request_type": "LONGClip", "results": search_results}

# === Run App ===
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8595)
