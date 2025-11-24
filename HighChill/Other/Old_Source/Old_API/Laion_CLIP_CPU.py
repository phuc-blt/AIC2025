# import the necessary packages
import sys
sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut//Main_Source/Utils')
from flask import jsonify, request
import os 
import numpy as np
from tqdm import tqdm
import sys
import faiss
from Class.Laion import Laion
from PIL import Image
from io import BytesIO
import time
from Class.Utils import Utils
from flask import Flask, request, render_template, send_from_directory
import pickle
def indexing_methods_faiss(model_features_path, size_of_embedding, subset_folders=None,
                           index_type="HNSW", nlist=100, m=8, hnsw_m=32, training_sample_size=100000,
                           index_save_path=None, N_THREADS=20):
    """
    Index features using FAISS with optimizations to reduce load time.
    """
    # Set the number of threads for FAISS operations
    faiss.omp_set_num_threads(N_THREADS)
    
    # Check if the index already exists
    if index_save_path and os.path.exists(index_save_path):
        print("Loading index from disk with multiple threads...")
        # Use memory-mapped index
        faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP)
        # Optionally, for read-only access:
        # faiss_db = faiss.read_index(index_save_path, faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
        with open(index_save_path + '_db.pkl', 'rb') as f:
            db = pickle.load(f)
        return db, faiss_db

    # Build the index if it doesn't exist
    print("Building the FAISS index...")
    
    if index_type == "HNSW":
        faiss_db = faiss.IndexHNSWFlat(size_of_embedding, hnsw_m)
    elif index_type == "HNSWPQ":
        M = 64  # Number of subquantizers
        nbits = 8  # Bits per code
        pq_quantizer = faiss.IndexPQ(size_of_embedding, M, nbits)
        faiss_db = faiss.IndexHNSWPQ(size_of_embedding, hnsw_m)
        faiss_db.pq = pq_quantizer
    elif index_type == "FlatIP":
        # Flat index with Inner Product
        faiss_db = faiss.IndexFlatIP(size_of_embedding)
    elif index_type == "L2":
        # Flat index with L2 distance (Euclidean)
        faiss_db = faiss.IndexFlatL2(size_of_embedding)
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    # Load and add features
    db = []
    paths = []
    model_features_path_folder = os.listdir(model_features_path)
    for model_file in model_features_path_folder:
        paths.append(os.path.join(model_features_path, model_file))
    print(model_file)
    for feat_npy in tqdm(paths, desc='Adding features to index'):
        video_name = feat_npy.split('.')[0]
        if subset_folders and not any(folder in video_name for folder in subset_folders):
            continue
        print(feat_npy)
        feats_arr = np.load(feat_npy)

        # Ensure 2D array
        
        if feats_arr.ndim == 3 and feats_arr.shape[1] == 1:
            feats_arr = feats_arr.squeeze(axis=1)
        elif feats_arr.ndim == 1:
            feats_arr = feats_arr.reshape(1, -1)
        elif feats_arr.ndim != 2:
            raise ValueError(f"Invalid shape for features in file {feat_npy}: {feats_arr.shape}")
        print(feats_arr.shape)
        num_vectors = feats_arr.shape[0]

        # Build db mapping
        for idx in range(num_vectors):
            instance = (video_name, idx)
            db.append(instance)

        # Add to index
        faiss_db.add(feats_arr.astype('float32'))

    db = dict(enumerate(db))  # Index mapping

    # Save the index and db to disk
    if index_save_path:
        print("Saving index to disk...")
        faiss.write_index(faiss_db, index_save_path)
        with open(index_save_path + '_db.pkl', 'wb') as f:
            pickle.dump(db, f)

    return db, faiss_db


app = Flask(__name__)

#path for clip features
CLIP_FEATURES_PATH="/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/Laion"
KEYFRAME_FOLDER_PATH = "/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video"
db, faiss_db = indexing_methods_faiss(CLIP_FEATURES_PATH,1024, subset_folders=None, index_type="FlatIP")
Laion = Laion()
Utils = Utils(Laion, faiss_db=faiss_db, db=db,keyframe_folder_path=KEYFRAME_FOLDER_PATH)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    start = time.time()
    if request.method == 'POST':
        text = request.form['text']
    else:
        text = request.args.get('text')
    print(text)
    if "/L" in text:
        seach_results = Utils.search_image(text)
    else:
        seach_results = Utils.search_text(text)
    end = time.time()
    print(f"Time taken: {end - start:.4f} seconds")
    response = jsonify(seach_results)
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Credentials', 'true')
    response.success = True
    return response
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8391, debug=False)
