import json
from collections import defaultdict

# Load your predict.json file
with open("/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/predict.json", "r") as f:
    data = json.load(f)["results"]

# Build exclude_dict = { video_name_without_ext : {frame_idx, ...}, ... }
exclude_dict = defaultdict(set)
for item in data:
    video_name = item["video_name"].replace(".mp4", "")
    frame_idx = int(item["keyframe_id"])
    exclude_dict[video_name].add(frame_idx)

# Optional: save for reuse
with open("/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/exclude_dict.json", "w") as f:
    json.dump({k: list(v) for k, v in exclude_dict.items()}, f, indent=2)
