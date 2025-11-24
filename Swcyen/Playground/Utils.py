import os
import json

fps_file_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/video_fps_0.json"
with open(fps_file_path, 'r') as f:
    fps_data = json.load(f)

dataset_base_root = "/dataset/AIC_2025/SIU_Pumpking"
video_data = {}

def frame_to_timecode(frame_time):
    minutes = int(frame_time // 60)
    seconds = int(frame_time % 60)
    return f"{str(minutes).zfill(2)}:{str(seconds).zfill(2)}"

def frame_name_to_int(frame_name):
    return int(frame_name.replace(".jpg", ""))

# Loop over both dataset types: 0 and 1
for dataset_type in ["0", "1"]:
    dataset_base_path = os.path.join(dataset_base_root, dataset_type, "frames", "autoshot")

    for video_id in os.listdir(dataset_base_path):
        video_id_path = os.path.join(dataset_base_path, video_id, "keyframes")

        if os.path.isdir(video_id_path):
            for video_name in os.listdir(video_id_path):
                video_name_path = os.path.join(video_id_path, video_name)

                if os.path.isdir(video_name_path):
                    frame_data = []
                    frame_names = [f for f in os.listdir(video_name_path) if f.endswith(".jpg")]
                    frame_names.sort(key=frame_name_to_int)

                    video_fps_key = f"{video_name}.mp4"
                    fps = fps_data.get(video_fps_key, 25.0)  # fallback default

                    if video_fps_key not in fps_data:
                        print(f"[WARN] FPS not found for {video_fps_key}, using default 25.0")

                    for frame in frame_names:
                        frame_int = frame_name_to_int(frame)
                        keyframe_time = frame_int / fps
                        timecode = frame_to_timecode(keyframe_time)
                        milliseconds = int(keyframe_time * 1000)

                        frame_data.append({
                            "frame_name": frame,
                            "timecode": timecode,
                            "milliseconds": milliseconds
                        })

                    # Store video info (merged for 0 and 1)
                    video_data[video_name] = {
                        "video_id": video_id,
                        "fps": fps,
                        "frames": frame_data
                    }

# Save combined JSON
with open('video_frames.json', 'w') as json_file:
    json.dump(video_data, json_file, indent=4)

print("✅ Đã lưu video_frames.json (gồm cả dataset 0 và 1)")
