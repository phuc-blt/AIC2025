from pyannote.audio import Pipeline
import torch
import os

# === Hugging Face Token ===
hf_token = ""

# === Audio path ===
audio_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/phuc/input.wav"
assert os.path.exists(audio_path), f"❌ File không tồn tại: {audio_path}"

# === Load Pipeline ===
try:
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
except Exception as e:
    raise RuntimeError(f"❌ Không thể load pipeline: {e}")

# === Gửi pipeline lên GPU nếu có ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipeline.to(device)

# === Chạy diarization ===
diarization = pipeline(audio_path)

# === In kết quả ===
print("\n🎙️ Kết quả phân đoạn người nói:")
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"🗣️ speaker_{speaker} | start: {turn.start:.1f}s | end: {turn.end:.1f}s")
