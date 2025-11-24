import logging
import time
import collections
import math
import requests
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import JSONResponse

# Configure logging to show information on the console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Combine Qdrant Search API")

class SearchResults:
    '''Class to represent a single search result'''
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
    '''Create a mapping from video names to quantized time -> SearchResults'''
    shmap = collections.defaultdict(dict)
    for result in results:
        quantized_time = result.keyframe_id // time_quantizer
        shmap[result.video_name][quantized_time] = result
    return shmap

def combine_results_temporal(results_list, top_k, time_quantizer, time_interval, min_num_lists=1):
    '''Temporal combination strategy to merge multiple result lists considering time proximity'''
    n_lists_to_merge = len(results_list)
    qi = round(time_interval / time_quantizer)
    merged_results = []
    max_scores = [max((r.score for r in results), default=1) for results in results_list]
    shmap_list = [get_video_hash_map(results, time_quantizer) for results in results_list]

    video_id_counts = collections.Counter()
    for shmap in shmap_list:
        video_id_counts.update(shmap.keys())
    
    video_ids = {vid for vid, count in video_id_counts.items() if count >= min_num_lists}

    for video_name in video_ids:
        hm_list = [shmap.get(video_name, {}) for shmap in shmap_list]
        quantized_times = set()
        for hm in hm_list:
            quantized_times.update(hm.keys())
        
        for q_time in quantized_times:
            best_results = []
            for i in range(n_lists_to_merge):
                match_result = None
                for offset in range(-qi, qi + 1):
                    match_result = hm_list[i].get(q_time + offset)
                    if match_result:
                        break
                best_results.append(match_result)
            
            scores = [res.score / max_scores[i] for i, res in enumerate(best_results) if res]
            if scores:
                combined_score = math.prod(scores)
                if combined_score > 0:
                    keyframe_id = next((res.keyframe_id for res in best_results if res), None)
                    merged_results.append(SearchResults(
                        keyframe_id=keyframe_id,
                        score=combined_score,
                        video_name=video_name
                    ))

    merged_results.sort(key=lambda x: x.score, reverse=True)
    return merged_results[:top_k]

def convert_to_search_results(json_response):
    '''Convert raw JSON response to list of SearchResults objects'''
    return [SearchResults(d['keyframe_id'], d['score'], d['video_name']) for d in json_response]

def merge_results_rrf_with_boost(results_list, top_k, k_rrf=100, n=3):
    '''Reciprocal Rank Fusion (RRF) with boosting for top-N ranks'''
    fused_scores = collections.defaultdict(lambda: {'score': 0.0, 'video_name': None})
    n_hits = len(results_list)

    for result_set in results_list:
        max_rank = min(top_k, len(result_set))
        for rank, res in enumerate(result_set[:max_rank]):
            keyframe_id = res['keyframe_id']
            score = float(res['score'])
            video_name = res['video_name']
            rrf_score = k_rrf / (rank + k_rrf)
            if rank < n:
                rrf_score *= n_hits
            fused_scores[keyframe_id]['score'] += rrf_score
            if fused_scores[keyframe_id]['video_name'] is None:
                fused_scores[keyframe_id]['video_name'] = video_name

    sorted_results = sorted(fused_scores.items(), key=lambda x: -x[1]['score'])
    return [(kfid, data['video_name'], data['score']) for kfid, data in sorted_results[:top_k]]

@app.get("/search_temporal")
async def search_temporal(text: str = Query(...), model: str = Query(...), search_chung: str = Query("")):
    '''Temporal combination search'''
    logger.info(f"Temporal Search | model: {model} | text: {text} | search_chung: {search_chung}")

    text_parts = [i.strip() for i in text.split('.') if i.strip()]
    if not text_parts:
        raise HTTPException(status_code=400, detail="No valid text parts provided")

    temporal_queries = []
    for part in text_parts:
        if model == "Laion":
            url = f"http://192.168.1.252:8391/predict?text={part}&search_chung={search_chung}"
        elif model == "DFN5B":
            url = f"http://192.168.1.252:8392/predict?text={part}&search_chung={search_chung}"
        elif model == "SigLIP":
            url = f"http://192.168.1.252:8393/predict?text={part}&search_chung={search_chung}"
        else:
            raise HTTPException(status_code=400, detail="Invalid model specified")

        try:
            response = requests.get(url)
            response.raise_for_status()
            json_data = response.json()
            results = json_data.get("results", None) if isinstance(json_data, dict) else json_data
            if results and isinstance(results, list):
                temporal_queries.append(convert_to_search_results(results))
            else:
                logger.warning(f"No valid results for query '{part}', response: {json_data}")
        except Exception as e:
            logger.error(f"Request failed for query '{part}': {e}")

    if not temporal_queries:
        raise HTTPException(status_code=404, detail="No valid results from queries")

    merged_results = combine_results_temporal(
        temporal_queries,
        top_k=200,
        time_quantizer=200.0,
        time_interval=300.0,
        min_num_lists=1
    )
    logger.info(f"Temporal merged results: {len(merged_results)} items")
    return [(res.video_name, res.keyframe_id) for res in merged_results]

@app.get("/search_rrf")
async def search_rrf(text: str = Query(...), search_chung: str = Query("")):
    '''RRF-based late fusion search'''
    logger.info(f"RRF Search | text: {text} | search_chung: {search_chung}")

    models = ["DFN5B", "SigLIP", "Laion"]
    results = []

    for model in models:
        if model == "Laion":
            url = f"http://192.168.1.252:8381/predict?text={text}&search_chung={search_chung}"
        elif model == "DFN5B":
            url = f"http://192.168.1.252:8392/predict?text={text}&search_chung={search_chung}"
        elif model == "SigLIP":
            url = f"http://192.168.1.252:8393/predict?text={text}&search_chung={search_chung}"
        else:
            continue

        try:
            response = requests.get(url)
            response.raise_for_status()
            json_data = response.json()
            res = json_data.get("results", None) if isinstance(json_data, dict) else json_data
            if res and isinstance(res, list):
                results.append(res)
            else:
                logger.warning(f"No valid results from {model}, response: {json_data}")
        except Exception as e:
            logger.error(f"Request failed for model {model}: {e}")

    if not results:
        raise HTTPException(status_code=404, detail="No valid results from models")

    merged_results = merge_results_rrf_with_boost(results, top_k=200)
    logger.info(f"RRF merged results: {len(merged_results)} items")
    return [(res[1], res[0]) for res in merged_results]

# Run FastAPI
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Combine_FastAPI:app", host="0.0.0.0", port=4000, reload=True)
