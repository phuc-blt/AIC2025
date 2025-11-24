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

# Thêm đường dẫn chứa class QDRANT và BEiTBertEncoder (chỉnh lại path phù hợp)
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Models')

from QdrantDB import QDRANT
from beit_encoder import BEiTBertEncoder  # Đảm bảo file beit_encoder.py đúng tên và có class BEiTBertEncoder

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Khởi tạo encoder và Qdrant client
encoder = BEiTBertEncoder()
qdrant_client = QDRANT(collection_name="beit_collection")

app = FastAPI(title="BEiTBert + Qdrant Search API")

# CORS middleware cho phép truy cập từ mọi nguồn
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
    """
    Mã hóa text thành embedding vector dạng list
    """
    embedding = encoder.encode_text(text)  # numpy array (dim,)
    logger.debug(f"[DEBUG] Text embedding shape: {embedding.shape}")
    logger.debug(f"[DEBUG] First 5 values: {embedding[:5]}")
    return embedding.tolist()

def get_image_embedding(image_path: str) -> list:
    """
    Mã hóa ảnh từ đường dẫn thành embedding vector dạng list
    """
    embedding = encoder.encode_image(image_path)  # numpy array (dim,)
    logger.debug(f"[DEBUG] Image embedding shape: {embedding.shape}")
    logger.debug(f"[DEBUG] First 5 values: {embedding[:5]}")
    return embedding.tolist()

def search_by_embedding(embedding: list, top_k: int = 100):
    """
    Tìm kiếm vector tương tự nhất trong Qdrant, trả về kết quả
    """
    logger.debug(f"[DEBUG] Embedding length: {len(embedding)} | First 5 values: {embedding[:5]}")
    results = qdrant_client.search(embedding, k=top_k)
    logger.debug(f"[DEBUG] Search results count: {len(results)}")
    return results

def search_text(text: str):
    """
    Mã hóa text rồi tìm kiếm
    """
    embedding = get_text_embedding(text)
    return search_by_embedding(embedding)

def search_image(image_path: str):
    """
    Mã hóa ảnh rồi tìm kiếm
    """
    embedding = get_image_embedding(image_path)
    return search_by_embedding(embedding)

@app.post("/create_collection")
async def create_collection():
    """
    Tạo bộ sưu tập (collection) trong Qdrant
    """
    try:
        op_info = qdrant_client.addDatabase(
            collection_name="beit_collection",
            feature_size=encoder.dimension,
            KEYFRAME_FOLDER_PATH="/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video",
            FEATURES_PATH=["/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/Embedding/BEiTBERT"]
        )
        return {"success": True, "info": str(op_info)}
    except Exception as e:
        logger.exception("Create collection failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict(request: SearchRequest):
    """
    API POST nhận dữ liệu JSON: {"text": "..."}
    Nếu text chứa '/L' sẽ được coi là đường dẫn ảnh, ngược lại là text thuần
    """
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
    """
    API GET truyền query parameter ?text=...
    """
    logger.info(f"GET query: {text}")

    # Kiểm tra bộ sưu tập có tồn tại
    exists = qdrant_client.client.collection_exists(qdrant_client.collection_name)
    count = None
    try:
        count = qdrant_client.client.count(collection_name=qdrant_client.collection_name)
        logger.info(f"Collection exists: {exists}, number of vectors: {count.count}")
    except Exception as e:
        logger.warning(f"Count query failed: {e}")

    try:
        if "/L" in text:
            results = search_image(text)
        else:
            results = search_text(text)
    except Exception as e:
        logger.exception("Search error")
        raise HTTPException(status_code=500, detail=str(e))
    return {"success": True, "results": results}

if __name__ == "__main__":
    # Chạy server FastAPI
    uvicorn.run(app, host="0.0.0.0", port=8385)
