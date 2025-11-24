# Import necessary packages
import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
import os
import uvicorn
import numpy as np
from tqdm import tqdm
import faiss
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response
from PIL import Image
from io import BytesIO
import time
import pickle
import logging
from Class.Laion import Laion
from Class.Utils import Utils

# === Logging setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# FAISS indexing function
def indexing_methods_faiss(
    model_features_path: str,
    size_of_embedding: int,
    subset_folders: list = None,
    index_type: str = "HNSW",
    nlist: int = 100,
    m: int = 8,
    hnsw_m: int = 32,
    training_sample_size: int = 100000,
    index_save_path: str = None,
    N_THREADS: int = 20
):
    faiss.omp_set_num_threads(N_THREADS)
    
    """
    Index features using FAISS with optimizations to reduce load time.
    """
    
    if index_save_path and os.path.exists(index_save_path):
        logger.info("Loading FAISS index from disk...")
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        with open(index_save_path + '_db.pkl', 'rb') as f:
            db = pickle.load(f)
        return db, faiss_db

    logger.info("Building FAISS index...")
    
    if index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    elif index_type == "HNSWPQ":
        M = 64
        nbits = 8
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
    paths = [os.path.join(model_features_path, model_file) for model_file in os.listdir(model_features_path)]

    for feat_npy in tqdm(paths, desc='Adding features to index'):
        video_name = os.path.splitext(feat_npy)[0]
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue
        feats_arr = np.load(feat_npy)

        if feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
            feats_arr = feats_arr.squeeze(axis=1)
        elif feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)
        elif feats_arr.ndim != 2:
            raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")

        for idx in range(feats_arr.shape[0]):
            db.append((video_name, idx))

        faiss_db.add(feats_arr.astype('float32'))

    db = dict(enumerate(db))

    if index_save_path:
        logger.info("Saving index to disk...")
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + '_db.pkl', 'wb') as f:
            pickle.dump(db, f)

    return db, faiss_db

# Initialize FastAPI app
app = FastAPI(title="AIC 2025 Search API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware to log response time
@app.middleware("http")
async def log_response_time(request: Request, call_next):
    start_time = time.time()
    response: Response = await call_next(request)
    duration = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} took {duration:.4f}s")
    response.headers["X-Process-Time"] = f"{duration:.4f}"
    return response

# Define request model
class SearchRequest(BaseModel):
    text: str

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

    model_name = "LaionCLIP"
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

# Paths for features and keyframes
CLIP_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Features/LAION"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_ChillOut/Frames"

# Load FAISS and utils
db, faiss_db = indexing_methods_faiss(CLIP_FEATURES_PATH, 1024, subset_folders=None, index_type="FlatIP")
laion = Laion()
utils = Utils(laion, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATH)

# POST /predict
@app.post("/predict")
async def predict(request: SearchRequest):
    text = request.text
    logger.info(f"Received POST query: {text}")
    try:
        if "/L" in text:
            search_results = utils.search_image(text)
        else:
            search_results = utils.search_text(text)
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    return {"success": True, "results": search_results}

# GET /predict
@app.get("/predict")
async def predict_get(text: str):
    logger.info(f"Received GET query: {text}")
    try:
        if "/L" in text:
            search_results = utils.search_image(text)
        else:
            search_results = utils.search_text(text)
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    return {"success": True, "results": search_results}

# Run
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8596)