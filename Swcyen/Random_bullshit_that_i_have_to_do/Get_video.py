import os
import json
def find_all_videos_fast(root_dir, extensions=None):
    if extensions is None:
        extensions = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}

    video_files = []

    def scan(dir_path):
        with os.scandir(dir_path) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(tuple(extensions)):
                    video_files.append(entry.path)
                elif entry.is_dir(follow_symlinks=False):
                    scan(entry.path)

    scan(root_dir)
    return video_files

# Usage
videos = find_all_videos_fast("/dataset/AIC_2025/original_dataset/0")
all_vid_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Random_bullshit_that_i_have_to_do"

# Save the list to a JSON file
with open(os.path.join(all_vid_path, "videos.json"), "w") as f:
    json.dump(videos, f, indent=4)

