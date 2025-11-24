import os
import json
from flask import Flask, request, jsonify
from elasticsearch import Elasticsearch

app = Flask(__name__)

# Elasticsearch client
es = Elasticsearch("http://localhost:9200")
asr_index = "asr_segments"

# FPS file
with open("/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/video_fps_0.json", "r") as f:
    fps_results = json.load(f)

# Folder chứa transcript txt (tên file = video_name.txt)
ASR_FOLDER = "/workspace/competitions/AIC_2025/SIU_ChillOut/asr_txt"


def recreate_index():
    """Xóa + tạo lại index"""
    if es.indices.exists(index=asr_index):
        es.indices.delete(index=asr_index)

    mapping = {
        "mappings": {
            "properties": {
                "video_name": {"type": "keyword"},
                "start": {"type": "float"},
                "end": {"type": "float"},
                "text": {"type": "text"}
            }
        }
    }
    es.indices.create(index=asr_index, body=mapping)


def time_to_seconds(t: str) -> float:
    """Chuyển từ 00:32.802 → float giây"""
    t = t.strip()
    if "," in t:  # đôi khi là 00:32,802
        t = t.replace(",", ".")
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_asr_data():
    """Đọc txt file ASR và index vào Elasticsearch"""
    for fname in os.listdir(ASR_FOLDER):
        if not fname.endswith(".txt"):
            continue

        video_name = os.path.splitext(fname)[0]
        with open(os.path.join(ASR_FOLDER, fname), "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        buffer_text = []
        start, end = None, None

        for line in lines:
            if "-->" in line:
                parts = line.split("-->")
                start = time_to_seconds(parts[0])
                end = time_to_seconds(parts[1])
            elif line.strip() == "":
                # flush segment
                if buffer_text and start is not None and end is not None:
                    es.index(index=asr_index, document={
                        "video_name": video_name,
                        "start": start,
                        "end": end,
                        "text": " ".join(buffer_text)
                    })
                buffer_text, start, end = [], None, None
            else:
                buffer_text.append(line.strip())

        # flush cuối cùng
        if buffer_text and start is not None and end is not None:
            es.index(index=asr_index, document={
                "video_name": video_name,
                "start": start,
                "end": end,
                "text": " ".join(buffer_text)
            })


def search_asr_frames(text, take="all"):
    query = {"query": {"match": {"text": text}}}
    res = es.search(index=asr_index, body=query, size=50)
    search_results = []

    for hit in res["hits"]["hits"]:
        seg = hit["_source"]
        video_name = seg["video_name"]
        start, end = seg["start"], seg["end"]

        fps = fps_results.get(f"{video_name}.mp4", 25)

        if "K" in video_name:
            frames_folder = f"/dataset/AIC_2025/SIU_Pumpking/1/frames/autoshot/Keyframes_{video_name[:3]}/keyframes/{video_name}"
        else:
            frames_folder = f"/dataset/AIC_2025/SIU_Pumpking/0/frames/autoshot/Keyframes_{video_name[:3]}/keyframes/{video_name}"

        if not os.path.exists(frames_folder):
            continue

        frame_files = sorted(os.listdir(frames_folder))
        start_idx = int(start * fps)
        end_idx = int(end * fps)

        # lấy hết frame trong khoảng thời gian đoạn ASR
        frame_indices = range(start_idx, min(end_idx + 1, len(frame_files)))

        for idx in frame_indices:
            if idx >= len(frame_files):
                continue
            keyframe_id = frame_files[idx].split('.')[0]
            result = {
                "video_name": f"{video_name}.mp4",
                "keyframe_id": str(keyframe_id),
                "score": str(hit["_score"])
            }
            search_results.append(result)

    return {"success": True, "request_type": "ASR", "results": search_results}


@app.route("/search", methods=["POST"])
def search():
    data = request.json
    text = data.get("text")

    if not text:
        return jsonify({"success": False, "error": "Missing text"}), 400

    result = search_asr_frames(text)
    return jsonify(result)


if __name__ == "__main__":
    recreate_index()
    load_asr_data()
    print("✅ ASR index loaded!")
    app.run(host="0.0.0.0", port=6006, debug=True)
