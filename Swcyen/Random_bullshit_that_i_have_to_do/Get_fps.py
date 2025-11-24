from moviepy import VideoFileClip
import json
import os

json_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Random_bullshit_that_i_have_to_do/videos.json"

with open(json_path, "r") as f:
    video_paths = json.load(f)

fpses = {}

for video_path in video_paths:
    clip = VideoFileClip(video_path)
    fps = clip.fps
    # Use just the file name (e.g., L01_V016.mp4)
    filename = os.path.basename(video_path).split("/")[-1]
    fpses[filename] = fps
    clip.close()  # release resources

out_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Random_bullshit_that_i_have_to_do/fps.json"
with open(out_path, "w") as f:
    json.dump(fpses, f, indent=4)

print(f"✅ FPS data saved to {out_path}")
