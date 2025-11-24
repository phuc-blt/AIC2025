import os
import sys
import json
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# No need to import MetaCLIP_Encoder since we’re not embedding anymore
# from Models.encoder_metaclip import MetaCLIP_Encoder

main_path = "/dataset/AIC_2025/SIU_Pumpking/1/frames/autoshot"
save_root = "/dataset/AIC_2025/SIU_ChillOut/Index/MetaCLIP_JSON"
os.makedirs(save_root, exist_ok=True)

# encoder = MetaCLIP_Encoder()  # ❌ Not needed

# Duyệt qua các thư mục Keyframes_L01, Keyframes_L02,...
for level_folder in tqdm(sorted(os.listdir(main_path)), desc="🔍 Level folders"):
    level_path = os.path.join(main_path, level_folder)
    keyframes_root = os.path.join(level_path, "keyframes")
    if not os.path.isdir(keyframes_root):
        continue

    # Duyệt qua các folder video: L01_V001, L01_V002,...
    for video_folder in tqdm(sorted(os.listdir(keyframes_root)), desc=f"📂 {level_folder}", leave=False):
        video_path = os.path.join(keyframes_root, video_folder)
        if not os.path.isdir(video_path):
            continue

        save_path = os.path.join(save_root, f"{video_folder}.json")
        if os.path.exists(save_path):
            print(f"⏭️ Skip {video_folder}, đã có output: {save_path}")
            continue

        # Lấy danh sách ảnh trong video
        image_files = sorted([
            f for f in os.listdir(video_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        if not image_files:
            print(f"⚠️ No images in {video_path}")
            continue

        # Tạo dictionary: frame_number → index_when_look
        frame_index_map = {}
        for idx, image_name in enumerate(image_files):
            frame_number = os.path.splitext(image_name)[0]
            frame_index_map[frame_number] = idx

        # Gói vào cấu trúc JSON: { video_name: {...} }
        result_json = {video_folder: frame_index_map}

        # Lưu file JSON
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result_json, f, indent=4, ensure_ascii=False)

        print(f"✅ Saved index map for {video_folder} → {save_path}")
