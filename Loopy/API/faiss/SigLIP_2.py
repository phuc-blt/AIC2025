import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss')

import os
import time
import pickle
import logging
import threading
import numpy as np
from tqdm import tqdm
from datetime import datetime

import faiss
from pydantic import BaseModel
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response, StreamingResponse

from siglip2_encoder import SigLIP2Encoder
from Class.Utils import Utils
from time_response import update_response_log


# === Logging setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# === FAISS indexing ===
def indexing_methods_faiss(model_features_path, subset_folders=None,
                           index_type="FlatIP", hnsw_m=32,
                           index_save_path=None, N_THREADS=20):
    faiss.omp_set_num_threads(N_THREADS)

    if index_save_path and os.path.exists(index_save_path):
        logger.info("Loading FAISS index from disk...")
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        with open(index_save_path + '_db.pkl', 'rb') as f:
            db = pickle.load(f)
        return db, faiss_db

    logger.info("Building FAISS index...")

    file_list = sorted([f for f in os.listdir(model_features_path) if f.endswith('.npy')])
    if not file_list:
        raise ValueError(f"No .npy files found in {model_features_path}")

    # xác định embedding size
    first_feat_file = os.path.join(model_features_path, file_list[0])
    feats_arr = np.load(first_feat_file)
    if feats_arr.ndim == 1:
        feats_arr = feats_arr.reshape(1, -1)
    elif feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
        feats_arr = feats_arr.squeeze(axis=1)
    elif feats_arr.ndim != 2:
        raise ValueError(f"Invalid shape for {first_feat_file}: {feats_arr.shape}")

    size_of_embedding = feats_arr.shape[1]
    logger.info(f"Detected embedding size: {size_of_embedding}")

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
        logger.info("Saving FAISS index...")
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + '_db.pkl', 'wb') as f:
            pickle.dump(db, f)

    return db, faiss_db


# === FastAPI App ===
app = FastAPI(title="SigLIP2 Search API", root_path="/siu_chillout_siglip2")

# === CORS ===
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

    if request.url.path.startswith("/predict"):
        logger.info(f"{request.method} {request.url.path} took {duration:.4f}s | text: {text_param}")

    resp_body = b"".join([chunk async for chunk in response.body_iterator])
    fast_response = StreamingResponse(iter([resp_body]),
                                      status_code=response.status_code,
                                      headers=dict(response.headers))

    if request.url.path.startswith("/predict"):
        time_json_file = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Response_Logs/SigLIP2_response_time.json"

        threading.Thread(
            target=update_response_log,
            args=(time_json_file, "SigLIP2", text_param, duration, date_time_str),
            daemon=True
        ).start()

    return fast_response


# === Load FAISS & Model ===
CLIP_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Feature/SIGLIP2"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot"

db, faiss_db = indexing_methods_faiss(CLIP_FEATURES_PATH, index_type="FlatIP")
sigLIP2 = SigLIP2Encoder()
utils = Utils(sigLIP2, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATH)


# === API ===
class SearchRequest(BaseModel):
    text: str


@app.post("/predict")
async def predict_post(request: SearchRequest):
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
    return {"success": True, "request_type": "SigLIP2", "results": search_results}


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
    return {"success": True, "request_type": "SigLIP2", "results": search_results}


# === Run App ===
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8596)
