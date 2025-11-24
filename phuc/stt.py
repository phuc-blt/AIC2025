import os
import torch
import ffmpeg
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from tqdm import tqdm

# --- CONFIG ---
VIDEO_DIR = "/dataset/AIC2024/original_dataset/0/videos/Videos_L02/video/"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/STTs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.set_float32_matmul_precision("high")
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if device == "cuda" else torch.float32

# --- LOAD MODEL ---
print("🔄 Loading Whisper-large-v3...")
model_id = "openai/whisper-large-v3"
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True
).to(device)

# Optional: compile forward pass
try:
    model.forward = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)
except Exception as e:
    print(f"⚠️ torch.compile failed: {e} — continuing without compile")

# --- Processor & Pipeline ---
processor = AutoProcessor.from_pretrained(model_id)
pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=0 if device == "cuda" else -1,
)

# --- Function: Extract audio from video ---
def extract_audio(video_path, audio_path):
    ffmpeg.input(video_path).output(audio_path, ac=1, ar=16000).overwrite_output().run(quiet=True)

# --- Process videos ---
video_exts = [".mp4", ".mkv", ".mov", ".avi"]
video_files = [f for f in os.listdir(VIDEO_DIR) if os.path.splitext(f)[1].lower() in video_exts]

print(f"🎬 Found {len(video_files)} video(s)")

for filename in tqdm(video_files, desc="Processing videos"):
    video_path = os.path.join(VIDEO_DIR, filename)
    base_name = os.path.splitext(filename)[0]
    audio_path = f"/tmp/{base_name}.wav"
    output_path = os.path.join(OUTPUT_DIR, f"{base_name}.txt")

    try:
        print(f"\n🔊 Extracting audio from: {filename}")
        extract_audio(video_path, audio_path)

        print(f"🧠 Transcribing: {filename}")
        result = pipe(
            audio_path,
            return_timestamps=True,  # ✅ cần thiết cho audio dài >30s
            generate_kwargs={"language": "vi"}
        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["text"])

        print(f"✅ Saved: {output_path}")

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")
