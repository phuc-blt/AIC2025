import logging
import time
import collections
import math
from fastapi.responses import JSONResponse
import requests
from fastapi import FastAPI, Query, HTTPException, Request
from starlette.responses import StreamingResponse, Response
import os
import subprocess
from datetime import datetime

# Logging config
LOG_FOLDER = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/Logs"
os.makedirs(LOG_FOLDER, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"{LOG_FOLDER}/combine.log"),
        logging.StreamHandler()
    ]
)

app = FastAPI(title="Combine")

class SearchResults:
    '''Data structure to store search result information'''
    def __init__(self, keyframe_id, score, video_name):
        self.keyframe_id = int(keyframe_id)
        self.score = float(score)
        self.video_name = video_name

    def to_dict(self):
        return {
            'keyframe_id': self.keyframe_id,
            'score': self.score,
            'video_name': self.video_name
        }

def get_video_hash_map(results, time_quantizer):
    '''Group results by video name and quantized time'''
    shmap = collections.defaultdict(dict)
    for result in results:
        quantized_time = result.keyframe_id // time_quantizer
        shmap[result.video_name][quantized_time] = result
    return shmap

def combine_results_temporal(results_list, top_k, time_quantizer, time_interval, min_num_lists=1):
    '''Fuse search results based on temporal alignment across multiple result lists'''
    n_lists_to_merge = len(results_list)
    qi = round(time_interval / time_quantizer)
    merged_results = []
    max_scores = [max((result.score for result in results), default=1) for results in results_list]
    shmap_list = [get_video_hash_map(results, time_quantizer) for results in results_list]
    video_id_counts = collections.Counter()
    for shmap in shmap_list:
        video_id_counts.update(shmap.keys())
    video_ids = {video_id for video_id, count in video_id_counts.items() if count >= min_num_lists}

    for video_name in video_ids:
        hm_list = [shmap.get(video_name, {}) for shmap in shmap_list]
        quantized_times = set()
        for hm in hm_list:
            quantized_times.update(hm.keys())
        for quantized_time in quantized_times:
            best_results = []
            for i in range(n_lists_to_merge):
                matching_result = None
                for offset in range(-qi, qi + 1):
                    matching_result = hm_list[i].get(quantized_time + offset)
                    if matching_result:
                        break
                best_results.append(matching_result)
            scores = [result.score / max_scores[i] for i, result in enumerate(best_results) if result]
            if scores:
                combined_score = math.prod(scores)
                if combined_score > 0:
                    keyframe_id = next((result.keyframe_id for result in best_results if result), None)
                    merged_results.append(SearchResults(
                        keyframe_id=keyframe_id,
                        score=combined_score,
                        video_name=video_name
                    ))
    merged_results.sort(key=lambda x: x.score, reverse=True)
    return merged_results[:top_k]

def convert_to_search_results(json_response):
    '''Convert raw JSON response into list of SearchResults objects'''
    return [SearchResults(d['keyframe_id'], d['score'], d['video_name']) for d in json_response]

def merge_results_rrf_with_boost(results_list, top_k, k_rrf=100, n=3):
    '''Fuse results using Reciprocal Rank Fusion (RRF) with boosted top-N ranks'''
    fused_scores = collections.defaultdict(lambda: {'score': 0.0, 'video_name': None})
    n_hits = len(results_list)

    def process_results(result_set):
        max_rank = min(top_k, len(result_set))
        for rank, result in enumerate(result_set[:max_rank]):
            keyframe_id = result['keyframe_id']
            score = float(result['score'])
            video_name = result['video_name']
            rrf_score = k_rrf / (rank + k_rrf)
            if rank < n:
                rrf_score *= n_hits
            fused_scores[keyframe_id]['score'] += rrf_score
            if fused_scores[keyframe_id]['video_name'] is None:
                fused_scores[keyframe_id]['video_name'] = video_name

    for result_set in results_list:
        process_results(result_set)

    sorted_results = sorted(fused_scores.items(), key=lambda x: -x[1]['score'])
    return [(keyframe_id, data['video_name'], data['score']) for keyframe_id, data in sorted_results[:top_k]]

@app.middleware("http")
async def log_response_time(request: Request, call_next):
    '''Middleware to log response time and save detailed request/response logs'''
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    BASE_DIR = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/api_test_logs"
    model_name = "Combine"
    time_json_file = os.path.join(BASE_DIR, model_name, "response_time.json")

    # Determine request type
    if request.url.path == "/search_temporal":
        req_type = "temporal"
    elif request.url.path == "/search_rrf":
        req_type = "rrf"
    else:
        response: Response = await call_next(request)
        duration = time.time() - start_time
        logging.info(f"{request.method} {request.url.path} took {duration:.4f}s")
        response.headers["X-Process-Time"] = f"{duration:.4f}"
        return response

    # Create folder to save response
    curl_folder = os.path.join(BASE_DIR, model_name, "curl_response", req_type, timestamp)
    os.makedirs(curl_folder, exist_ok=True)

    response_file = os.path.join(curl_folder, "response.json")
    log_file = os.path.join(curl_folder, "curl.log")

    text_param = request.query_params.get("text", "")
    model_param = request.query_params.get("model", "null") if req_type == "temporal" else "null"

    response: Response = await call_next(request)
    body = b"".join([chunk async for chunk in response.body_iterator])

    # Save response
    with open(response_file, "wb") as f:
        f.write(body)

    # Save log
    duration = time.time() - start_time
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"HTTP/1.1 {response.status_code}\n")
        for k, v in response.headers.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n# Response time: {duration:.4f} s\n")
        f.write(f"Request type: {req_type}\n")
        f.write(f"Model: {model_param}\n")
        f.write(f"Text: {text_param}\n")

    subprocess.call([
        "python3",
        "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/time_response_combine.py",
        time_json_file,
        model_param,
        text_param,
        str(duration),
        datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        req_type
    ])

    return StreamingResponse(iter([body]), status_code=response.status_code, headers=dict(response.headers))

@app.get("/search_temporal")
async def search_temporal(text: str = Query(...), model: str = Query(...)):
    '''Perform multi-part temporal search by sending queries to the selected model and combining results'''
    text_parts = [i.strip() for i in text.split('.') if i.strip()]
    if not text_parts:
        return JSONResponse(status_code=400, content={'error': 'No valid text parts provided'})

    temporal_queries = []
    for part in text_parts:
        if model == "Laion":
            url = f"http://192.168.1.252:8391/predict?text={part}"
        elif model == "DFN5B":
            url = f"http://192.168.1.252:8392/predict?text={part}"
        elif model == "SigLIP":
            url = f"http://192.168.1.252:8393/predict?text={part}"
        else:
            return JSONResponse(status_code=400, content={'error': 'Invalid model specified'})

        response = requests.get(url)
        if response.status_code == 200:
            json_data = response.json()
            results = json_data.get("results", None) if isinstance(json_data, dict) else json_data
            if results and isinstance(results, list):
                temporal_queries.append(convert_to_search_results(results))
            else:
                print(f"No valid results list for query '{part}', data: {json_data}")
        else:
            print(f"Request failed for query '{part}' with status {response.status_code}")

    if not temporal_queries:
        return JSONResponse(status_code=404, content={'error': 'No results from queries'})

    temporal_ans = combine_results_temporal(
        temporal_queries,
        top_k=200,
        time_quantizer=200.0,
        time_interval=300.0,
        min_num_lists=1
    )
    lst_video_name = [(res.video_name, res.keyframe_id) for res in temporal_ans]
    return lst_video_name

@app.get("/search_rrf")
async def search_rrf(text: str = Query(...)):
    '''Perform Reciprocal Rank Fusion (RRF) search by querying all models and merging results'''
    models = ["DFN5B", "SigLIP", "Laion"]
    results = []
    for model in models:
        if model == "Laion":
            url = f"http://192.168.1.252:8391/predict?text={text}"
        elif model == "DFN5B":
            url = f"http://192.168.1.252:8392/predict?text={text}"
        elif model == "SigLIP":
            url = f"http://192.168.1.252:8393/predict?text={text}"
        else:
            continue

        response = requests.get(url)
        if response.status_code == 200:
            json_data = response.json()
            if isinstance(json_data, dict) and "results" in json_data:
                results.append(json_data["results"])
            else:
                results.append(json_data)
        else:
            print(f"Request failed for model {model} with status {response.status_code}")

    if not results:
        return JSONResponse(status_code=404, content={'error': 'No results from models'})

    merged_results = merge_results_rrf_with_boost(results, top_k=200)
    lst_video_name = [(res[1], res[0]) for res in merged_results]
    return lst_video_name

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Combine_FastAPI:app", host="0.0.0.0", port=4000, reload=False)
