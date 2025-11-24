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

# Paths of class QDRANT and Laion 
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill')
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')

# Import Qdrant database handler and Laion encoder
from QdrantDB import QDRANT
from Class.Laion import Laion

# Configure logging to show information on the console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Init Laion encoder vs Qdrant DB
laion = Laion()
qdrant_laion = QDRANT(collection_name="laion")

# Initialize FastAPI application
app = FastAPI(title="Laion Qdrant Search API")

# Configure CORS to allow all domains to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_response_time(request: Request, call_next):
    '''Middleware to log the response time of each request'''
    start_time = time.time()
    response: Response = await call_next(request)
    duration = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} took {duration:.4f}s")
    response.headers["X-Process-Time"] = f"{duration:.4f}"
    return response

# Define the request model for search queries
class SearchRequest(BaseModel):
    text: str

def get_text_embedding(text: str) -> list:
    '''Get text embedding from Laion encoder'''
    embedding = laion.get_text_features(text)  # numpy array shape (1, dim)
    print(f"[DEBUG] Embedding shape: {embedding.shape}")
    print(f"[DEBUG] First 5 values: {embedding[0][:5]}")
    return embedding[0].tolist()


def get_image_embedding(image_path: str) -> list:
    '''Get image embedding from Laion encoder'''
    embedding = laion.get_image_features(image_path)
    return embedding[0].tolist()

def search_by_embedding(embedding: list):
    '''Search for similar items in Qdrant using the provided embedding'''
    print(f"[DEBUG] Embedding length: {len(embedding)} | First 5 values: {embedding[:5]}")
    results = qdrant_laion.search(embedding, k=200)
    print(f"[DEBUG] Search results: {results}")
    return results


def search_text(text: str):
    '''Search using text query'''
    embedding = get_text_embedding(text)
    return search_by_embedding(embedding)

def search_image(image_path: str):
    '''Search using image path'''
    embedding = get_image_embedding(image_path)
    return search_by_embedding(embedding)

@app.post("/create_collection")
async def create_collection():
    '''API endpoint to create a new Qdrant collection'''
    try:
        op_info = qdrant_laion.addDatabase(
            collection_name="laion",
            # feature_size=512,
            feature_size=1024,            
            KEYFRAME_FOLDER_PATH="/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video",
            FEATURES_PATH=["/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/Laion"]
        )
        return {"success": True, "info": str(op_info)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
async def predict(request: SearchRequest):
    '''API endpoint to search using POST (text or image path)'''
    text = request.text
    logger.info(f"POST query: {text}")
    try:
        # Quy ước: nếu text chứa "/L" coi như là image path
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
    '''API endpoint to search using GET (text or image path)'''
    logger.info(f"GET query: {text}")
    print("Collection exists:", qdrant_laion.client.collection_exists("laion"))
    count = qdrant_laion.client.count(collection_name="laion")
    print("Number of vectors in collection:", count.count)

    try:
        if "/L" in text:
            results = search_image(text)
        else:
            results = search_text(text)
    except Exception as e:
        logger.exception("Search error")
        raise HTTPException(status_code=500, detail=str(e))
    
    return {"success": True, "results": results}

# Run the FastAPI
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8881)


