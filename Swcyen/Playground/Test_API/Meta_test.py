# import sys
# sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source')
# sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')

# import os
# import uvicorn
# import numpy as np
# from tqdm import tqdm
# import faiss
# from pydantic import BaseModel
# from fastapi import FastAPI, HTTPException, Request
# from fastapi.middleware.cors import CORSMiddleware
# from starlette.responses import Response, StreamingResponse
# import time
# import pickle
# import logging
# import threading
# from datetime import datetime
# from encoder_metaclip import MetaCLIP_Encoder
# from Utils.Class.Utils import Utils
# from API.time_response import update_response_log

# # === Logging setup ===
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(message)s",
#     handlers=[logging.StreamHandler()]
# )
# logger = logging.getLogger(__name__)

# # === FAISS indexing function ===
# def indexing_methods_faiss(
#     model_features_path: str,
#     size_of_embedding: int,
#     subset_folders: list = None,
#     index_type: str = "FlatIP",
#     hnsw_m: int = 32,
#     index_save_path: str = None,
#     N_THREADS: int = 20
# ):
#     faiss.omp_set_num_threads(N_THREADS)
    
#     if index_save_path and os.path.exists(index_save_path):
#         logger.info("Loading FAISS index from disk...")
#         faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
#         with open(index_save_path + '_db.pkl', 'rb') as f:
#             db = pickle.load(f)
#         return db, faiss_db

#     logger.info("Building FAISS index...")
    
#     if index_type == "HNSW":
#         faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
#     elif index_type == "FlatIP":
#         faiss_db = faiss.IndexFlatIP(size_of_embedding)
#     elif index_type == "L2":
#         faiss_db = faiss.IndexFlatL2(size_of_embedding)
#     else:
#         raise ValueError(f"Unknown index type: {index_type}")

#     # Detect embedding size from first .npy file if not provided
#     paths = [os.path.join(model_features_path, f) for f in os.listdir(model_features_path) if f.endswith('.npy')]
#     if not paths:
#         raise ValueError(f"No .npy files found in {model_features_path}")
    
#     db = []
#     for feat_npy in tqdm(paths, desc='Adding features to index'):
#         video_name = os.path.splitext(os.path.basename(feat_npy))[0]
#         if subset_folders and not any(folder in video_name for folder in subset_folders):
#             continue
#         feats_arr = np.load(feat_npy)
#         if feats_arr.ndim == 1:
#             feats_arr = feats_arr.reshape(1, -1)
#         elif feats_arr.ndim != 2:
#             raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")
#         for idx in range(feats_arr.shape[0]):
#             db.append((video_name, idx))
#         faiss_db.add(feats_arr.astype('float32'))

#     db = dict(enumerate(db))

#     if index_save_path:
#         logger.info("Saving index to disk...")
#         faiss.write_index(faiss_db, index_save_path)
#         with open(index_save_path + '_db.pkl', 'wb') as f:
#             pickle.dump(db, f)

#     return db, faiss_db

# # === Initialize FastAPI app ===
# app = FastAPI(title="MetaCLIP Search API", root_path='/siu_chillout_4')

# # === Add CORS middleware ===
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # === Middleware log thời gian + ghi log nền ===
# @app.middleware("http")
# async def log_request_response(request: Request, call_next):
#     start_time = time.time()
#     response: Response = await call_next(request)
#     duration = time.time() - start_time

#     now = datetime.now()
#     date_time_str = now.strftime("%Y-%m-%dT%H:%M:%S")
#     text_param = request.query_params.get("text", "") if request.method == "GET" else ""

#     # Log thời gian xử lý cho /predict
#     if request.url.path.startswith("/predict"):
#         logger.info(f"{request.method} {request.url.path} took {duration:.4f}s | text: {text_param}")

#     # Trả response ngay
#     resp_body = b"".join([chunk async for chunk in response.body_iterator])
#     fast_response = StreamingResponse(iter([resp_body]), status_code=response.status_code, headers=dict(response.headers))

#     # Ghi log nền & cleanup
#     if request.url.path.startswith("/predict"):
#         time_json_file = "/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/API/API_Response_Logs/MetaCLIP_response_time.json"

#         threading.Thread(
#             target=update_response_log,
#             args=(time_json_file, "MetaCLIP", text_param, duration, date_time_str),
#             daemon=True
#         ).start()

#     return fast_response

# # === Request model ===
# class SearchRequest(BaseModel):
#     text: str
#     del_keyframes: bool = False

# class RelatedRequest(BaseModel):
#     video_name: str
#     frame_id: int
#     topk: int = 200
# # === Load FAISS và MetaCLIP ===
# FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP"
# KEYFRAME_FOLDER_PATHS = [
#     "/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot",
#     "/dataset/AIC_2025/SIU_Pumpking/1/frames/autoshot"
# ]
# db, faiss_db = indexing_methods_faiss(FEATURES_PATH, 1024, subset_folders=None, index_type="FlatIP")
# metaclip = MetaCLIP_Encoder()
# utils = Utils(metaclip, faiss_db=faiss_db, db=db, keyframe_folder_paths=KEYFRAME_FOLDER_PATHS)

# # === API check ===
# @app.get("/health")
# async def health():
#     return {"status": "ok"}

# @app.get("/ready")
# async def ready():
#     # trả ready true khi index/FAISS đã load xong và utils != None
#     ready_flag = True if 'utils' in globals() and utils is not None else False
#     return {"ready": ready_flag}

# import os
# import uuid
# import requests

# SAVE_DIR = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/img_from_img_search"
# os.makedirs(SAVE_DIR, exist_ok=True)

# # === API predict ===
# @app.post("/predict")
# async def predict(request: SearchRequest):
#     text = request.text
#     del_keyframes = request.del_keyframes
#     logger.info(f"Received POST query: {text}")

#     try:
#         # Case 1: API link containing /dataset
#         if "siu_chillout_10/img" in text and "/dataset" in text:
#             text = text[text.index("/dataset"):]
            
#         # Case 2: External image URL (download and save locally)
#         elif text.lower().startswith("http") and text.lower().endswith((".jpg", ".png", ".jpeg", ".gif", ".webp")):
#             response = requests.get(text, timeout=10)
#             response.raise_for_status()
#             ext = os.path.splitext(text)[-1].lower()
#             if ext not in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
#                 ext = ".jpg"
#             local_path = os.path.join(SAVE_DIR, f"{uuid.uuid4().hex}{ext}")
#             with open(local_path, "wb") as f:
#                 f.write(response.content)
#             text = local_path  # replace query with local path

#         # Decide search type
#         if text.endswith((".jpg", ".png", ".jpeg", ".gif", ".webp")) or "/dataset" in text:
#             search_results = utils.search_image(text, del_keyframes=del_keyframes)
#         else:
#             search_results = utils.search_text(text, del_keyframes=del_keyframes)

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

#     return {"success": True, "request_type": "MetaCLIP", "results": search_results}


# @app.get("/predict")
# async def predict_get(text: str):

#     try:
#         if "siu_chillout_10/img" in text and "/dataset" in text:
#             text = text[text.index("/dataset"):]

#         elif text.lower().startswith("http") and text.lower().endswith((".jpg", ".png", ".jpeg", ".gif", ".webp")):

#             response = requests.get(text, timeout=10)
#             response.raise_for_status()
#             ext = os.path.splitext(text)[-1].lower()
#             if ext not in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
#                 ext = ".jpg"
#             local_path = os.path.join(SAVE_DIR, f"{uuid.uuid4().hex}{ext}")
#             with open(local_path, "wb") as f:
#                 f.write(response.content)
#             text = local_path

#         if text.endswith((".jpg", ".png", ".jpeg", ".gif", ".webp")) or "/dataset" in text:
#             search_results = utils.search_image(text)
#         else:
#             search_results = utils.search_text(text)

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

#     return {"success": True, "request_type": "MetaCLIP", "results": search_results}


# # === Run ===
# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8594)
import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')

import os
import uvicorn
import numpy as np
from tqdm import tqdm
import faiss
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import time
import pickle
import logging
import uuid
import httpx
from encoder_metaclip import MetaCLIP_Encoder
from Utils.Class.Utils import Utils
import json
# === Logging setup ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# === FAISS indexing with timing ===
def parse_excludes(exclude_input):
    """
    Normalize exclude input into a dict: { video_name: set([int_idx, ...]), ... }
    Accepts:
      - None -> {}
      - dict -> convert lists to sets
      - list of strings like "L25_V001/00000" or "L25_V001/0"
      - path to a JSON file which contains either of the above
    """
    if exclude_input is None:
        return {}
    # if path to file
    if isinstance(exclude_input, str) and os.path.exists(exclude_input):
        with open(exclude_input, "r") as f:
            exclude_input = json.load(f)

    excludes = {}
    if isinstance(exclude_input, dict):
        for v, lst in exclude_input.items():
            excludes[v] = set(int(i) for i in lst)
        return excludes

    if isinstance(exclude_input, list):
        for item in exclude_input:
            # expect "video_name/frame" or "video_name/frame.ext"
            if isinstance(item, str) and "/" in item:
                v, frame = item.split("/", 1)
                frame = os.path.splitext(frame)[0]
                try:
                    idx = int(frame)
                except ValueError:
                    # if non-numeric, ignore
                    continue
                excludes.setdefault(v, set()).add(idx)
        return excludes

    # unknown type
    raise ValueError("exclude_input must be None, dict, list, or path to JSON file")


def indexing_methods_faiss(
    model_features_path: str,
    size_of_embedding: int,
    subset_folders: list = None,
    index_type: str = "FlatIP",
    hnsw_m: int = 32,
    index_save_path: str = None,
    N_THREADS: int = 8,
    keyframe_folder_paths: list = None,
    mapping_dir: str = None,
    exclude_list=None,   # NEW param: list/dict/path of frames to exclude
):
    t0 = time.time()
    faiss.omp_set_num_threads(N_THREADS)

    # load existing index if present
    if index_save_path and os.path.exists(index_save_path):
        logger.info("⏳ Loading FAISS index from disk...")
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        with open(index_save_path + "_db.pkl", "rb") as f:
            db = pickle.load(f)
        logger.info(f"✅ Loaded FAISS index in {time.time()-t0:.3f}s")
        return db, faiss_db

    # choose index type
    if index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    elif index_type == "FlatIP":
        faiss_db = faiss.IndexFlatIP(size_of_embedding)
    elif index_type == "L2":
        faiss_db = faiss.IndexFlatL2(size_of_embedding)
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    # normalize exclude input
    exclude_map = parse_excludes(exclude_list)  # { video_name: set([idx...]) }

    db_entries = []
    per_video_mapping = {}
    global_idx = 0

    # collect .npy files
    paths = [os.path.join(model_features_path, f) for f in os.listdir(model_features_path) if f.endswith(".npy")]
    if not paths:
        raise ValueError(f"No .npy files found in {model_features_path}")

    for feat_npy in tqdm(sorted(paths), desc="Adding features to index"):
        video_name = os.path.splitext(os.path.basename(feat_npy))[0]
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue

        feats_arr = np.load(feat_npy, mmap_mode="r")
        if feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)
        elif feats_arr.ndim != 2:
            raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")

        total_frames = feats_arr.shape[0]
        all_indices = set(range(total_frames))

        # find keyframe folder indices (if available) to filter (same logic as before)
        keyframe_indices = None
        if keyframe_folder_paths:
            candidate_dir = None
            for root in keyframe_folder_paths:
                possible = os.path.join(root, video_name)
                if os.path.isdir(possible):
                    candidate_dir = possible
                    break
            if candidate_dir:
                image_files = sorted([
                    f for f in os.listdir(candidate_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])
                parsed = set()
                for fname in image_files:
                    stem = os.path.splitext(fname)[0]
                    try:
                        idx = int(stem)
                        if 0 <= idx < total_frames:
                            parsed.add(idx)
                    except ValueError:
                        continue
                if parsed:
                    keyframe_indices = parsed

        if keyframe_indices is None:
            keyframe_indices = all_indices

        # exclude indices from exclude_map
        video_excludes = exclude_map.get(video_name, set())

        # keep indices = keyframe_indices minus excludes
        keep_indices = sorted(list(keyframe_indices - video_excludes))

        excluded_count = len(keyframe_indices & video_excludes)
        kept_count = len(keep_indices)
        total_count = len(keyframe_indices)

        logger.info(
            f"[{video_name}] total={total_count:,} | excluded={excluded_count:,} | kept={kept_count:,}"
        )

        if kept_count == 0:
            logger.warning(f"No indices to keep for {video_name} after excluding; skipping.")
            continue

        # take rows and add
        feats_to_add = np.take(feats_arr, indices=keep_indices, axis=0).astype("float32")
        faiss_db.add(feats_to_add)


        per_video_mapping.setdefault(video_name, {})
        for idx in keep_indices:
            db_entries.append((video_name, idx))
            frame_id_str = str(idx).zfill(5)
            per_video_mapping[video_name][frame_id_str] = global_idx
            global_idx += 1

    # build db and save
    db = dict(enumerate(db_entries))
    if index_save_path:
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + "_db.pkl", "wb") as f:
            pickle.dump(db, f)

    # write per-video mapping jsons
    if mapping_dir:
        os.makedirs(mapping_dir, exist_ok=True)
        for video_name, mapping in per_video_mapping.items():
            out = {video_name: mapping}
            out_path = os.path.join(mapping_dir, f"{video_name}.json")
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

    logger.info(f"Built FAISS with {len(db)} vectors (excluded frames applied).")
    return db, faiss_db



# === Initialize FastAPI app ===
app = FastAPI(title="MetaCLIP Search API", root_path="/siu_chillout_4")

# === Enable CORS ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Request models ===
class SearchRequest(BaseModel):
    text: str
    del_keyframes: bool = False


# === Setup paths ===
FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP"
KEYFRAME_FOLDER_PATHS = [
    "/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot",
    "/dataset/AIC_2025/SIU_Pumpking/1/frames/autoshot",
]
SAVE_DIR = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/img_from_img_search"
os.makedirs(SAVE_DIR, exist_ok=True)

# === Load FAISS + MetaCLIP ===
t0_total = time.time()
logger.info("🚀 Initializing system...")
EXCLUDE_LIST_PATH = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/exclude_dict.json"
t0 = time.time()
db, faiss_db = indexing_methods_faiss(FEATURES_PATH, 1024, subset_folders=None, index_type="FlatIP", exclude_list=EXCLUDE_LIST_PATH)
logger.info(f"FAISS init time: {time.time()-t0:.3f}s")

t0 = time.time()
metaclip = MetaCLIP_Encoder()
logger.info(f"MetaCLIP model load time: {time.time()-t0:.3f}s")

t0 = time.time()
# main.py (or wherever you create utils)
MAPPING_DIR = "/dataset/AIC_2025/SIU_ChillOut/Index/MetaCLIP_JSON"  # folder containing many .json files

utils = Utils(
    metaclip,
    faiss_db=faiss_db,
    db=db,
    keyframe_folder_paths=KEYFRAME_FOLDER_PATHS,
    mapping_dir_path=MAPPING_DIR,   # <-- pass folder instead of single file
)

logger.info(f"Utils init time: {time.time()-t0:.3f}s")

logger.info(f"✅ Total startup time: {time.time()-t0_total:.3f}s")

# === Health check ===
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    return {"ready": utils is not None}


# === Helper: Async image download ===
async def download_image_async(url):
    t0 = time.time()
    ext = os.path.splitext(url)[-1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
        ext = ".jpg"
    local_path = os.path.join(SAVE_DIR, f"{uuid.uuid4().hex}{ext}")
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(url)
        r.raise_for_status()
        with open(local_path, "wb") as f:
            f.write(r.content)
    logger.info(f"Downloaded image from URL in {time.time()-t0:.3f}s")
    return local_path


# === POST /predict ===
@app.post("/predict")
async def predict(request: SearchRequest):
    t_total = time.time()
    text = request.text
    del_keyframes = request.del_keyframes
    logger.info(f"📩 Received query: {text}")

    try:
        t0 = time.time()
        # --- Handle URLs or paths ---
        if "siu_chillout_10/img" in text and "/dataset" in text:
            text = text[text.index("/dataset") :]
            logger.info(f"Text adjusted to local path in {time.time()-t0:.3f}s")
        elif text.lower().startswith("http") and text.lower().endswith(
            (".jpg", ".png", ".jpeg", ".gif", ".webp")
        ):
            text = await download_image_async(text)
            logger.info(f"Image downloaded for search in {time.time()-t0:.3f}s")

        # --- Perform search ---
        t1 = time.time()
        if text.endswith((".jpg", ".png", ".jpeg", ".gif", ".webp")) or "/dataset" in text:
            results = utils.search_image(text, del_keyframes=del_keyframes)
            logger.info(f"🖼 Image search time: {time.time()-t1:.3f}s")
        else:
            results = utils.search_text(text, del_keyframes=del_keyframes)
            logger.info(f"💬 Text search time: {time.time()-t1:.3f}s")

        total = time.time() - t_total
        logger.info(f"✅ Request finished in {total:.3f}s")

    except Exception as e:
        logger.exception("❌ Search failed")
        raise HTTPException(status_code=500, detail=str(e))

    return {"success": True, "request_type": "MetaCLIP", "results": results}


# === GET /predict ===
@app.get("/predict")
async def predict_get(text: str):
    t_total = time.time()
    logger.info(f"📩 Received GET query: {text}")
    try:
        t0 = time.time()
        if "siu_chillout_10/img" in text and "/dataset" in text:
            text = text[text.index("/dataset") :]
            logger.info(f"Text adjusted to local path in {time.time()-t0:.3f}s")
        elif text.lower().startswith("http") and text.lower().endswith(
            (".jpg", ".png", ".jpeg", ".gif", ".webp")
        ):
            text = await download_image_async(text)
            logger.info(f"Image downloaded in {time.time()-t0:.3f}s")

        t1 = time.time()
        if text.endswith((".jpg", ".png", ".jpeg", ".gif", ".webp")) or "/dataset" in text:
            results = utils.search_image(text)
            logger.info(f"🖼 Image search time: {time.time()-t1:.3f}s")
        else:
            results = utils.search_text(text)
            logger.info(f"💬 Text search time: {time.time()-t1:.3f}s")

        logger.info(f"✅ Request finished in {time.time()-t_total:.3f}s")

    except Exception as e:
        logger.exception("❌ Search failed")
        raise HTTPException(status_code=500, detail=str(e))

    return {"success": True, "request_type": "MetaCLIP", "results": results}


# === Run server ===
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8594)
