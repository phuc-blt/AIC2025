from collections import defaultdict
import flask
from flask import jsonify, request
import os
import numpy as np
import faiss
import collections
import math
import time
import requests
import grequests  # Import grequests for asynchronous HTTP requests with Gevent
from functools import partial

app = flask.Flask("Combine")
app.config["DEBUG"] = True

# Class to store search results
class SearchResults:
    def __init__(self, keyframe_id, score, video_name):
        self.keyframe_id = int(keyframe_id)
        self.score = float(score)
        self.video_name = video_name

    def get_img_id(self):
        return self.keyframe_id

    def to_dict(self):
        """Convert the object to a dictionary so it can be JSON serializable."""
        return {
            'keyframe_id': self.keyframe_id,
            'score': self.score,
            'video_name': self.video_name
        }

    def __repr__(self):
        return f"SearchResults(keyframe_id={self.keyframe_id}, score={self.score}, video_name={self.video_name})"


def get_video_hash_map(results, time_quantizer):
    """Creates a hash map of video IDs with quantized times."""
    shmap = collections.defaultdict(dict)
    for result in results:
        # Quantize keyframe_id as a proxy for time
        quantized_time = result.keyframe_id // time_quantizer
        shmap[result.video_name][quantized_time] = result
    return shmap


def combine_results_temporal(results_list, top_k, time_quantizer, time_interval, min_num_lists=1):
    n_lists_to_merge = len(results_list)
    qi = round(time_interval / time_quantizer)  # Number of intervals to search within

    # Initialize storage for merged results
    merged_results = []

    # Compute max scores for each list, avoid division by zero
    max_scores = [max((result.score for result in results), default=1) for results in results_list]

    # Group results by video
    shmap_list = [get_video_hash_map(results, time_quantizer) for results in results_list]

    # Count occurrences of video IDs
    video_id_counts = collections.Counter()
    for shmap in shmap_list:
        video_id_counts.update(shmap.keys())

    # Include videos that appear in at least 'min_num_lists' result sets
    video_ids = {video_id for video_id, count in video_id_counts.items() if count >= min_num_lists}

    for video_name in video_ids:
        hm_list = [shmap.get(video_name, {}) for shmap in shmap_list]

        # Collect all quantized times for this video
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

            # Combine scores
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

    # Sort and return top K results
    merged_results.sort(key=lambda x: x.score, reverse=True)
    return merged_results[:top_k]


# Helper function to convert JSON response to SearchResults objects
def convert_to_search_results(json_response):
    return [SearchResults(d['keyframe_id'], d['score'], d['video_name']) for d in json_response]


def merge_results_rrf_with_boost(results_list, top_k, k_rrf=100, n=3):
    """
    Merges multiple search result sets using Reciprocal Rank Fusion (RRF) with score boosting
    for top n results in each set, and includes the video_name in the output.

    Args:
        results_list: List of lists of dictionaries [{'keyframe_id': '...', 'score': '...', 'video_name': '...'}]
                      Each inner list represents a set of search results.
        top_k: Number of top results to return.
        k_rrf: Rank constant (higher values give more weight to lower-ranked documents).
        n: Boosting the score of the top-n results of each list before merging them.

    Returns:
        List of top_k results sorted by score in descending order.
        Each entry contains (keyframe_id, video_name, score).
    """
    fused_scores = collections.defaultdict(lambda: {'score': 0.0, 'video_name': None})
    n_hits = len(results_list)  # Number of result sets

    def process_results(result_set):
        max_rank = min(top_k, len(result_set))
        for rank, result in enumerate(result_set[:max_rank]):
            keyframe_id = result['keyframe_id']
            score = float(result['score'])  # Convert score to float
            video_name = result['video_name']
            # Compute RRF score
            rrf_score = k_rrf / (rank + k_rrf)
            # Boost the score of the top-n results
            if rank < n:
                rrf_score *= n_hits
            # Accumulate score and store video_name
            fused_scores[keyframe_id]['score'] += rrf_score
            if fused_scores[keyframe_id]['video_name'] is None:
                fused_scores[keyframe_id]['video_name'] = video_name

    # Process all result sets sequentially
    for result_set in results_list:
        process_results(result_set)

    # Sort by score (descending) and return the top_k results with video_name
    sorted_results = sorted(fused_scores.items(), key=lambda x: -x[1]['score'])

    return [(keyframe_id, data['video_name'], data['score']) for keyframe_id, data in sorted_results[:top_k]]


@app.route('/search_temporal', methods=['GET'])
def search_temporal():
    start = time.time()
    text = request.args.get('text', '')
    model = request.args.get('model', '')
    search_chung = request.args.get('search_chung', '')

    # Clean and split text parts
    text_parts = [i.strip() for i in text.split('.') if i.strip()]
    if not text_parts:
        return jsonify({'error': 'No valid text parts provided'}), 400

    temporal_queries = []
    for i in text_parts:
        if model == "Laion":
            output = f"https://api.siu.edu.vn/aic_huytq1/predict?text={i}&search_chung={search_chung}"
        elif model == "DFN5B":
            output = f"https://api.siu.edu.vn/aic_huytq2/predict?text={i}&search_chung={search_chung}"
        elif model == "SigLIP":
            output = f"https://api.siu.edu.vn/aic_huytq3/predict?text={i}&search_chung={search_chung}"
        else:
            return jsonify({'error': 'Invalid model specified'}), 400

        response = requests.get(output)
        if response.status_code == 200:
            results = response.json()
            if results:
                temporal_queries.append(convert_to_search_results(results))
            else:
                print(f"No results for query '{i}'")
        else:
            print(f"Request failed for query '{i}' with status code {response.status_code}")

    if not temporal_queries:
        return jsonify({'error': 'No results from queries'}), 404

    # Adjust qi and min_num_lists as needed
    temporal_ans = combine_results_temporal(
        temporal_queries,
        top_k=200,
        time_quantizer=200.0,
        time_interval=300.0,
        min_num_lists=1  # Adjust based on desired strictness
    )
    lst_video_name = [(res.video_name, res.keyframe_id) for res in temporal_ans]
    print(len(lst_video_name))
    return jsonify(lst_video_name)


@app.route('/search_rff', methods=['GET'])
def search_rff():
    start = time.time()
    text = request.args.get('text')
    models = ["DFN5B", "SigLIP", "Laion"]
    search_chung = request.args.get('search_chung')
    results = []
    for i in models:
        if i == "Laion":
            output = f"https://api.siu.edu.vn/aic_huytq1/predict?text={text}&search_chung={search_chung}"
        elif i == "DFN5B":
            output = f"https://api.siu.edu.vn/aic_huytq2/predict?text={text}&search_chung={search_chung}"
        elif i == "SigLIP":
            output = f"https://api.siu.edu.vn/aic_huytq3/predict?text={text}&search_chung={search_chung}"
        else:
            continue  # Skip invalid model
        print(i)
        response = requests.get(output)
        if response.status_code == 200:
            results.append(response.json())
        else:
            print(f"Request failed for model '{i}' with status code {response.status_code}")

    if not results:
        return jsonify({'error': 'No results from models'}), 404

    merged_results = merge_results_rrf_with_boost(results, 200, 100, 3)
    print(len(merged_results))
    lst_video_name = [(res[1], res[0]) for res in merged_results]
    return jsonify(lst_video_name)

if __name__ == "__main__":
    app.run("0.0.0.0", port=4000, debug=True)
