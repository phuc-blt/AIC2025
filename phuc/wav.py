import os
import subprocess

input_root = "/dataset/AIC_2025/original_dataset/1/videos"
output_root = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/audiok"

os.makedirs(output_root, exist_ok=True)

for root, _, files in os.walk(input_root):
    for file in files:
        if file.lower().endswith(".mp4"):
            mp4_path = os.path.join(root, file)
            wav_filename = os.path.splitext(file)[0] + ".wav"
            wav_path = os.path.join(output_root, wav_filename)

            cmd = [
                "ffmpeg",
                "-i", mp4_path,
                "-vn",  # no video
                "-acodec", "pcm_s16le",  # WAV format
                "-ar", "44100",  # sample rate
                "-ac", "2",  # stereo
                wav_path
            ]

            print(f"Extracting audio: {mp4_path} -> {wav_path}")
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                print(f"Done: {wav_path}")
            except subprocess.CalledProcessError as e:
                print(f"Failed: {mp4_path}\nError: {e.stderr.decode()}")
