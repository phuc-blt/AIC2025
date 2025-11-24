# Description: This file contains the code for the FastAPI endpoint that will be used to serve the model.
# Import the api shit
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
# Import nessisary package
import os
import numpy as np
from tqdm import tqdm
import faiss
import collections
import math
import time
import sys
import uvicorn
sys.path.append("/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Old_source/Feature_extraction")
# Import the model
from Class.DFN5B import DFN5B
from Class.SigLIP import SigLIP
from Class.Laion import Laion

# Initialize FastAPI app
app = FastAPI()

# path for features and keyframes
DFN5B_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/DFN5B"
SigLIP_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/SigLIP"
Laion_FEATURES_PATH = "/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/Laion"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/Autoshot"

def preprocessing_text(text, model):
    text_feat_arr = model.get_text_features(text)
    # tokenize then embed the text and convert to numpy array 
    text_feat_arr = text_feat_arr.reshape(1, -1).astype('float32') #=> float32
    return text_feat_arr

def preprocessing_image(image_path, model):
    image_feat_arr = model.get_image_features(image_path)
    # tokenize then embed the text and convert to numpy array 
    image_feat_arr = image_feat_arr.reshape(1, -1).astype('float32') #=> float32
    return image_feat_arr

def indexing_methods_faiss(model_features_path, size_of_embedding, subset_folders=None, 
                           index_type="FlatIP", nlist=100, m=8, hnsw_m=32):
    """
    Function to index features using FAISS.
    
    Parameters:
    - model_features_path: path to the .npy feature files.
    - size_of_embedding: dimension of the feature embeddings.
    - subset_folders: list of folder names to filter (e.g., ['L23', 'L24']), default None means no filtering.
    - index_type: type of FAISS index to use, options are 'FlatIP', 'IVFFlat', 'IVFPQ', or 'HNSW'.
    - nlist: number of clusters to use for IVF-based methods.
    - m: number of subquantizers for product quantization (PQ).
    - hnsw_m: number of neighbors per node in the HNSW graph (only used for HNSW).
    
    Returns:
    - db: dictionary mapping FAISS index to (video_name, keyframe_id)
    - faiss_db: FAISS index for the features
    """
    
    # Choose the FAISS index type
    if index_type == "FlatIP":
        faiss_db = faiss.IndexFlatIP(size_of_embedding)
    elif index_type == "IVFFlat":
        quantizer = faiss.IndexFlatL2(size_of_embedding)
        faiss_db = faiss.IndexIVFFlat(quantizer, size_of_embedding, nlist)
    elif index_type == "IVFPQ":
        quantizer = faiss.IndexFlatL2(size_of_embedding)
        faiss_db = faiss.IndexIVFPQ(quantizer, size_of_embedding, nlist, m, 8)
    elif index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    else:
        raise ValueError(f"Unknown index type: {index_type}")
    
    db = []
    
    # Step 1: Gather all vectors into a list to train the index if needed
    all_features = []
    
    for feat_npy in tqdm(sorted(os.listdir(model_features_path))):
        video_name = feat_npy.split('.')[0]
        
        # Check if we're filtering specific folders
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue  # Skip if video_name does not belong to the specified subset
        
        # Load the feature array
        feats_arr = np.load(os.path.join(model_features_path, feat_npy))
        
        # Ensure each feature array is 2D (n, d), where n is the number of vectors
        if feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
            feats_arr = np.squeeze(feats_arr, axis=1)  # Remove the middle dimension (reshape to (n, d))
        elif feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)  # Handle a single vector by reshaping to (1, d)
        elif feats_arr.ndim != 2:
            raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")
        
        # Collect all features for training
        all_features.append(feats_arr)

    # Stack all features into a single 2D array (n, d)
    all_features = np.vstack(all_features).astype('float32')
    
    # Step 2: Train the index if required
    if index_type in ["IVFFlat", "IVFPQ"] and not faiss_db.is_trained:
        print("Training the FAISS index...")
        faiss_db.train(all_features)
    
    # Step 3: Add the features to the FAISS index
    for feat_npy in tqdm(sorted(os.listdir(model_features_path))):
        video_name = feat_npy.split('.')[0]
        
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue  # Skip if video_name does not belong to the specified subset
        
        # Load the feature array again
        feats_arr = np.load(os.path.join(model_features_path, feat_npy))
        
        if feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
            feats_arr = np.squeeze(feats_arr, axis=1)  # Remove the middle dimension (reshape to (n, d))
        elif feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)
        
        for idx, feat in enumerate(feats_arr):
            instance = (video_name, idx)
            db.append(instance)
            faiss_db.add(feat.reshape(1, -1).astype('float32'))
    
    db = dict(enumerate(db))  # Create a dictionary with indexed mappings
    return db, faiss_db


def predict_func(feat_arr,faiss_db,db):
    k = 200
    D, I = faiss_db.search(feat_arr, k)  # Perform the FAISS search
    search_results = []
    for instance in zip(I[0], D[0]):
        ins_id, distance = instance
        video_name, idx = db[ins_id]
        frames_folder = KEYFRAME_FOLDER_PATH + '/' + video_name
        keyframe_id = sorted(os.listdir(frames_folder))[idx].split('.')[0]
        video_name = video_name + '.mp4'
        result = {
            "video_name": str(video_name),
            "keyframe_id": str(keyframe_id),
            "score": str(distance)
        }
        search_results.append(result)
    return search_results

def search_text(text,model,faiss_db,db):
    # Preprocess text
    feat_arr = preprocessing_text(text, model)
    # Perform search
    search_results = predict_func(feat_arr,faiss_db,db)
    return search_results

def search_image(image_path,model,faiss_db,db):
    # Preprocess image
    feat_arr = preprocessing_image(image_path, model)
    # Perform search
    search_results = predict_func(feat_arr,faiss_db,db)
    return search_results

# Load the models
DFN5B_model = DFN5B()
SigLIP_model = SigLIP()
Laion_model = Laion()

# Load the FAISS indexes for each model
db_dfn5b, faiss_db_dfn5b = indexing_methods_faiss(DFN5B_FEATURES_PATH, 1024, index_type="FlatIP")
db_siglip, faiss_db_siglip = indexing_methods_faiss(SigLIP_FEATURES_PATH, 1152, index_type="FlatIP")
db_laion, faiss_db_laion = indexing_methods_faiss(Laion_FEATURES_PATH, 1024, index_type="FlatIP")

@app.get('/predict')
async def predict_get(request: Request):
    start = time.time()
    text = request.query_params.get('transtext')
    model = request.query_params.get('model')
    if '/dataset' in text:
        if model == "DFN5B":
            search_results = search_image(text,DFN5B_model,faiss_db_dfn5b,db_dfn5b)
        elif model == "SigLIP":
            search_results = search_image(text,SigLIP_model,faiss_db_siglip,db_siglip)
        elif model == "Laion":
            search_results = search_image(text,Laion_model,faiss_db_laion,db_laion)
    else:
        if model == "DFN5B":
            search_results = search_text(text,DFN5B_model,faiss_db_dfn5b,db_dfn5b)
        elif model == "SigLIP":
            search_results = search_text(text,SigLIP_model,faiss_db_siglip,db_siglip)
        elif model == "Laion":
            search_results = search_text(text,Laion_model,faiss_db_laion,db_laion)
    end = time.time()
    print(f"Time taken: {end - start:.2f} seconds")
    return JSONResponse(content=search_results)

@app.post('/predict')
async def predict_post(request: Request):
    body = await request.json()
    start = time.time()
    text = body.get('transtext')
    model = body.get('model')
    if '/dataset' in text:
        if model == "DFN5B":
            search_results = search_image(text,DFN5B_model,faiss_db_dfn5b,db_dfn5b)
        elif model == "SigLIP":
            search_results = search_image(text,SigLIP_model,faiss_db_siglip,db_siglip)
        elif model == "Laion":
            search_results = search_image(text,Laion_model,faiss_db_laion,db_laion)
    else:
        if model == "DFN5B":
            search_results = search_text(text,DFN5B_model,faiss_db_dfn5b,db_dfn5b)
        elif model == "SigLIP":
            search_results = search_text(text,SigLIP_model,faiss_db_siglip,db_siglip)
        elif model == "Laion":
            search_results = search_text(text,Laion_model,faiss_db_laion,db_laion)
    end = time.time()
    print(f"Time taken: {end - start:.2f} seconds")
    return JSONResponse(content=search_results)
    
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8397)