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

# Đường dẫn tới QDRANT và MetaCLIP
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')

from QdrantDB import QDRANT
from encoder_metaclip import MetaCLIP_Encoder

# Cấu hình logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Khởi tạo Encoder và Qdrant
metaclip = MetaCLIP_Encoder()
qdrant_metaclip = QDRANT(collection_name="metaclip")

# Khởi tạo FastAPI
app = FastAPI(title="MetaCLIP Qdrant Search API")

# Cấu hình CORS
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

# Schema cho API predict
class SearchRequest(BaseModel):
    text: str

# Các hàm tiện ích
def get_text_embedding(text: str) -> list:
    emb = metaclip.encode_text(text)
    return emb.tolist()

def get_image_embedding(image_path: str) -> list:
    emb = metaclip.encode_image(image_path)
    return emb.tolist()

def search_by_embedding(embedding: list):
    return qdrant_metaclip.search(embedding, k=200)

# API tạo collection
@app.post("/create_collection")
async def create_collection():
    try:
        op_info = qdrant_metaclip.addDatabase(
            collection_name="metaclip",
            feature_size=emb_dim(),
            KEYFRAME_FOLDER_PATH="/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video",
            FEATURES_PATH=["/dataset/AIC_2025/SIU_ChillOut/Embedding/MetaCLIP"]
        )
        return {"success": True, "info": str(op_info)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# API tìm kiếm qua POST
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

# API tìm kiếm qua GET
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

# Tìm kiếm văn bản
def search_text(text: str):
    embedding = get_text_embedding(text)
    return search_by_embedding(embedding)

# Tìm kiếm ảnh
def search_image(image_path: str):
    embedding = get_image_embedding(image_path)
    return search_by_embedding(embedding)

# Lấy dim embedding tự động
def emb_dim():
    emb = metaclip.encode_text("test")
    return emb.shape[0]

# Chạy API
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8388)
