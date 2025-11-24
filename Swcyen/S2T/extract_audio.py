from audio_extract import extract_audio
import json
video_paths = ("/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Random_bullshit_that_i_have_to_do/videos.json") 
with open(video_paths, "r") as f:
    video_paths = json.load(f)

for video_path in video_paths:
    input_path = video_path
    output_path = "/dataset/AIC_2025/SIU_ChillOut/Audios/" + video_path.split("/")[-1].replace(".mp4", ".mp3")
    print(f"Extracting audio from {input_path} to {output_path}")
    extract_audio(input_path=f"{input_path}", output_path=f"{output_path}")
