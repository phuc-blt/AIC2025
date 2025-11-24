import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss')

import os
import uvicorn
import numpy as np
from tqdm import tqdm
import faiss
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response, StreamingResponse
import time
import pickle
import logging
import threading
from datetime import datetime
from encoder_metaclip import MetaCLIP_Encoder
from Class.Utils import Utils
from time_response import update_response_log

# === Logging setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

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

    if index_save_path:
        logger.info("Saving index to disk...")
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + '_db.pkl', 'wb') as f:
            pickle.dump(db, f)

    return db, faiss_db

# === Initialize FastAPI app ===
app = FastAPI(title="MetaCLIP Search API", root_path='/siu_chillout_4')

# === Add CORS middleware ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Middleware log thời gian + ghi log nền ===
@app.middleware("http")
async def log_request_response(request: Request, call_next):
    start_time = time.time()
    response: Response = await call_next(request)
    duration = time.time() - start_time

    now = datetime.now()
    date_time_str = now.strftime("%Y-%m-%dT%H:%M:%S")
    text_param = request.query_params.get("text", "") if request.method == "GET" else ""

    # Log thời gian xử lý cho /predict
    if request.url.path.startswith("/predict"):
        logger.info(f"{request.method} {request.url.path} took {duration:.4f}s | text: {text_param}")

    # Trả response ngay
    resp_body = b"".join([chunk async for chunk in response.body_iterator])
    fast_response = StreamingResponse(iter([resp_body]), status_code=response.status_code, headers=dict(response.headers))

    # Ghi log nền & cleanup
    if request.url.path.startswith("/predict"):
        time_json_file = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Response_Logs/MetaCLIP_response_time.json"

        threading.Thread(
            target=update_response_log,
            args=(time_json_file, "MetaCLIP", text_param, duration, date_time_str),
            daemon=True
        ).start()

    return fast_response

# === Request model ===
class SearchRequest(BaseModel):
    text: str
    
class RelatedRequest(BaseModel):
    video_name: str
    frame_id: int
    topk: int = 200
# === Load FAISS và MetaCLIP ===
FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot"
db, faiss_db = indexing_methods_faiss(FEATURES_PATH, 1024, subset_folders=None, index_type="FlatIP")
metaclip = MetaCLIP_Encoder()
utils = Utils(metaclip, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATH)

# === API predict ===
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
    return {"success": True, "request_type": "MetaCLIP", "results": search_results}

@app.get("/predict")
async def predict_get(text: str):
    logger.info(f"Received GET query: {text}")
    try:
        if "/L" or "/K" in text:
            search_results = utils.search_image(text)
        else:
            search_results = utils.search_text(text)
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    return {"success": True, "request_type": "MetaCLIP", "results": search_results}

# === Run ===
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8594)
