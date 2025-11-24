import os
import json
import numpy as np
from tqdm import tqdm

# === CONFIG ===
exclude_json = "exclude_map.json"          # your first JSON
index_map_json = "frame_index_map.json"    # your second JSON (if needed)
feature_dir = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP"
output_dir = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP_CLEAN"

os.makedirs(output_dir, exist_ok=True)

# === LOAD JSONs ===
with open(exclude_json, "r") as f:
    exclude_map = json.load(f)

# optional: only needed if you want to verify mapping
if os.path.exists(index_map_json):
    with open(index_map_json, "r") as f:
        index_map = json.load(f)
else:
    index_map = {}

# === PROCESS EACH VIDEO ===
for video_name, exclude_indices in tqdm(exclude_map.items(), desc="Processing videos"):
    feat_path = os.path.join(feature_dir, f"{video_name}.npy")
    if not os.path.exists(feat_path):
        print(f"⚠️ Missing file for {video_name}")
        continue

    feats = np.load(feat_path, mmap_mode="r")
    total = feats.shape[0]

    # Convert exclude indices to a set for fast lookup
    exclude_set = set(exclude_indices)

    # Keep only embeddings whose indices are NOT excluded
    keep_mask = np.array([i not in exclude_set for i in range(total)])
    feats_clean = feats[keep_mask]

    # Save new cleaned array
    save_path = os.path.join(output_dir, f"{video_name}.npy")
    np.save(save_path, feats_clean)

    print(f"{video_name}: removed {len(exclude_indices)} / {total} embeddings")

print("✅ Done cleaning embeddings.")
