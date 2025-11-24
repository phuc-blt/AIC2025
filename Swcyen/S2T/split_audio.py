import os
import json
from pydub import AudioSegment

# --- CONFIG ---
audio_folder = "/dataset/AIC_2025/SIU_ChillOut/Audios"  # Path to folder with all MP3 audio files
root_json_dir = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/SceneJson"            # Folder containing Videos_L1 to Videos_L12
output_root = "/dataset/AIC_2025/SIU_ChillOut/Audio_shots"
frame_rate = 25                # FPS of the video

def frame_to_ms(frame):
    return int((frame / frame_rate) * 1000)

# Loop over Videos_L1 to Videos_L12
for i in range(1, 13):
    folder_name = f"Videos_L{str(i).zfill(2)}"  # e.g., Videos_L01, Videos_L02, ..., Videos_L12
    json_dir = os.path.join(root_json_dir, folder_name, "video")
    
    if not os.path.exists(json_dir):
        print(f"⛔ Folder not found: {json_dir}, skipping...")
        continue

    for json_file in os.listdir(json_dir):
        if not json_file.endswith(".json"):
            continue

        base_name = os.path.splitext(json_file)[0]  # e.g., L1_V001
        audio_path = os.path.join(audio_folder, base_name + ".mp3")
        json_path = os.path.join(json_dir, json_file)
        output_dir = os.path.join(output_root, base_name)

        # Check if audio exists
        if not os.path.exists(audio_path):
            print(f"⚠️ Missing audio for {base_name}, skipping...")
            continue

        # Load shots
        try:
            with open(json_path, "r") as f:
                shot_list = json.load(f)
        except Exception as e:
            print(f"❌ Error loading JSON {json_file}: {e}")
            continue

        # Load audio
        try:
            audio = AudioSegment.from_file(audio_path)
        except Exception as e:
            print(f"❌ Error loading audio {audio_path}: {e}")
            continue

        # Create output dir
        os.makedirs(output_dir, exist_ok=True)

        # Split and export
        for idx, (start_f, end_f) in enumerate(shot_list):
            start_ms = frame_to_ms(start_f)
            end_ms = frame_to_ms(end_f)
            shot_audio = audio[start_ms:end_ms]
            out_path = os.path.join(output_dir, f"{base_name}_shot_{idx:04}.wav")
            shot_audio.export(out_path, format="wav")

        print(f"✅ Done: {base_name} ({len(shot_list)} shots)")

print("🎉 All video segments processed.")
