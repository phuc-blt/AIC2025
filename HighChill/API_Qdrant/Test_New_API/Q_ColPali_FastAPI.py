import sys
import os
import uvicorn
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response
import time
import logging
from pydantic import BaseModel

# Đường dẫn tới QdrantDB và Wrapper
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')

from QdrantDB import QDRANT
from colpali_encoder import ColPaliEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

colpali = ColPaliEncoder()
qdrant_colpali = QDRANT(collection_name="colpali")

app = FastAPI(title="ColPali Qdrant Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_response_time(request: Request, call_next):
    start_time = time.time()
    response: Response = await call_next(request)
    duration = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} took {duration:.4f}s")
    response.headers["X-Process-Time"] = f"{duration:.4f}"
    return response

class SearchRequest(BaseModel):
    text: str

def get_text_embedding(text: str) -> list:
    emb = colpali.get_text_features(text)
    return emb[0].tolist()

def get_image_embedding(image_path: str) -> list:
    emb = colpali.get_image_features(image_path)
    return emb[0].tolist()

def search_by_embedding(embedding: list):
    return qdrant_colpali.search(embedding, k=200)

@app.post("/create_collection")
async def create_collection():
    try:
        op_info = qdrant_colpali.addDatabase(
            collection_name="colpali",
            feature_size=emb_dim(),  # tự động lấy dim từ model
            KEYFRAME_FOLDER_PATH="/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video",
            FEATURES_PATH=["/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embedding/ColPali"]
        )
        return {"success": True, "info": str(op_info)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict(request: SearchRequest):
    text = request.text
    logger.info(f"POST query: {text}")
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
    logger.info(f"GET query: {text}")
    try:
        if "/L" in text:
            results = search_image(text)
        else:
            results = search_text(text)
    except Exception as e:
        logger.exception("Search error")
        raise HTTPException(status_code=500, detail=str(e))
    return {"success": True, "results": results}

def search_text(text: str):
    embedding = get_text_embedding(text)
    return search_by_embedding(embedding)

def search_image(image_path: str):
    embedding = get_image_embedding(image_path)
    return search_by_embedding(embedding)

def emb_dim():
    """Hàm lấy dim của vector embedding"""
    emb = colpali.get_text_features("test")
    return emb.shape[1]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8387)
