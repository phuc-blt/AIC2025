import sys
import os
import uvicorn
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import time
import logging
from pydantic import BaseModel
from PIL import Image
import torch

# Thêm path chứa QDRANT và bipali_encoder
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')

from QdrantDB import QDRANT
from bipali_encoder import BiPaliEncoder
from transformers import AutoModelForMaskedLM, AutoTokenizer, AutoProcessor, SiglipImageProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

model_id = "vidore/colpaligemma-3b-mix-448-base"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Khởi tạo encoder chính xác với model mới
encoder = BiPaliEncoder.__new__(BiPaliEncoder)
encoder.device = device
encoder.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
encoder.image_processor = SiglipImageProcessor.from_pretrained(model_id, trust_remote_code=True)
encoder.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
encoder.model = AutoModelForMaskedLM.from_pretrained(model_id, torch_dtype=torch.float16, trust_remote_code=True).to(device)
encoder.model.eval()
encoder.image_size = 448
encoder.patch_size = 14
encoder.num_image_patches = (encoder.image_size // encoder.patch_size) ** 2

# Qdrant init
qdrant_db = QDRANT(collection_name="bipali")

app = FastAPI(title="Bipali Qdrant Search API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_time(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(f"{request.method} {request.url.path} took {duration:.4f}s")
    response.headers["X-Process-Time"] = f"{duration:.4f}"
    return response

class SearchRequest(BaseModel):
    text: str

def get_text_embedding(text: str) -> list:
    emb = encoder.encode_text(text)  # (seq_len, dim)
    emb_mean = emb.mean(axis=0)
    return emb_mean.tolist()

def get_image_embedding(image_path: str) -> list:
    emb = encoder.encode_image(image_path)
    emb_mean = emb.mean(axis=0)
    return emb_mean.tolist()

def search_by_embedding(embedding: list):
    results = qdrant_db.search(embedding, k=200)
    return results

def search_text(text: str):
    emb = get_text_embedding(text)
    return search_by_embedding(emb)

def search_image(image_path: str):
    emb = get_image_embedding(image_path)
    return search_by_embedding(emb)

@app.post("/predict")
async def predict(request: SearchRequest):
    text = request.text
    try:
        if "/L" in text:
            results = search_image(text)
        else:
            results = search_text(text)
    except Exception as e:
        logger.exception("Search error")
        raise HTTPException(status_code=500, detail=str(e))
    return {"success": True, "results": results}

@app.get("/predict")
async def predict_get(text: str):
    try:
        if "/L" in text:
            results = search_image(text)
        else:
            results = search_text(text)
    except Exception as e:
        logger.exception("Search error")
        raise HTTPException(status_code=500, detail=str(e))
    return {"success": True, "results": results}

@app.post("/create_collection")
async def create_collection():
    try:
        info = qdrant_db.addDatabase(
            collection_name="bipali",
            feature_size=512,
            KEYFRAME_FOLDER_PATH="/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video",
            FEATURES_PATH=["/dataset/AIC_2025/SIU_ChillOut/Embedding/BiPali"]
        )
        return {"success": True, "info": str(info)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8386)
