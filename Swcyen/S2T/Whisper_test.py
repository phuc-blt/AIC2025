import os
import whisper

# --- CONFIG ---
audio_dir = "/dataset/AIC_2025/SIU_ChillOut/Audio_shots"
cache_dir = "/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils/Cache"
output_dir = "/dataset/AIC_2025/SIU_ChillOut/Audio_shots/S2T/Transcripts"
model_size = "large"  # use "base", "small", "medium", "large" or "tiny" for better compatibility

# Load Whisper model
print("🔄 Loading model...")
model = whisper.load_model(model_size, download_root=cache_dir)

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Loop through audio chunks
for audio_folder_name in sorted(os.listdir(audio_dir)):
    for audio in sorted(os.listdir(os.path.join(audio_dir, audio_folder_name))):
        file_name = audio_folder_name + "/" + audio
        if not file_name.endswith(".wav"):
            continue

        audio_path = os.path.join(audio_dir, file_name)
        output_txt_path = os.path.join(output_dir, file_name.replace(".wav", ".txt"))

        print(f"🎧 Transcribing: {file_name}")

        # Load and transcribe
        audio = whisper.load_audio(audio_path)
        result = model.transcribe(audio, language="vi")

        # Save result
        with open(output_txt_path, "w", encoding="utf-8") as f:
            f.write(result["text"].strip())

        print(f"✅ Saved transcript to: {output_txt_path}")

print("🎉 All chunks transcribed.")
