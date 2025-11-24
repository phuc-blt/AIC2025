import os
import json
import math
import torch
import ffmpeg
from pyannote.audio import Pipeline
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from huggingface_hub import login

# =========================
# === CONFIG ============
# =========================
INPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/audiok"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/transcriptsk"

# Đặt HF_TOKEN qua biến môi trường cho an toàn:
#   export HF_TOKEN="hf_xxx"
HF_TOKEN = ""
login(token=HF_TOKEN)
if not HF_TOKEN:
    raise RuntimeError("Missing HF_TOKEN. Please `export HF_TOKEN=...` before running.")

# Tuỳ chọn mirror cho Hugging Face (nếu cần)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

login(token=HF_TOKEN)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# === DEVICE ============
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_dtype = torch.float16 if device.type == "cuda" else torch.float32
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# =========================
# === LOAD DIAR =========
# =========================
print("🔄 Loading PyAnnote diarization pipeline...")
diar_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=HF_TOKEN
)
diar_pipeline.to(device)

# =========================
# === LOAD WHISPER ======
# =========================
print("🔊 Loading Whisper-large-v3...")
model_id = "openai/whisper-large-v3"
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True
).to(device)
processor = AutoProcessor.from_pretrained(model_id)

asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=0 if device.type == "cuda" else -1,
)

# =========================
# === HELPERS ===========
# =========================
def cut_audio_segment(src_path: str, start: float, end: float, out_path: str):
    """
    Cắt [start, end] (giây) từ src_path -> out_path (mono, 16kHz)
    """
    start = max(0.0, float(start))
    end = float(end)
    if end <= start:
        return False
    (
        ffmpeg
        .input(src_path, ss=start, to=end)
        .output(out_path, ac=1, ar=16000)
        .overwrite_output()
        .run(quiet=True)
    )
    return True

def split_segment(start: float, end: float, max_duration: float = 30.0):
    """
    Chia segment dài thành các đoạn <= max_duration
    """
    segments = []
    s = float(start)
    e = float(end)
    while s < e - 1e-6:
        seg_end = min(s + max_duration, e)
        segments.append((s, seg_end))
        s = seg_end
    return segments

def fmt_ts(x: float) -> str:
    """
    Định dạng thời gian giây -> mm:ss.mmm
    - Ví dụ: 1050.72 giây -> "17:30.720"
    - Nếu dài hơn 60 phút, phút vẫn tiếp tục tăng (vd: 120:05.123)
    """
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "00:00.000"
    x = float(x)
    minutes = int(x // 60)                 # tổng số phút
    seconds = int(x % 60)                  # phần giây nguyên trong phút hiện tại
    millis = int(round((x - int(x)) * 1000))  # mili-giây
    # Điều chỉnh khi làm tròn lên 1000 ms
    if millis == 1000:
        millis = 0
        seconds += 1
        if seconds == 60:
            seconds = 0
            minutes += 1
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"

# =========================
# === MAIN LOOP =========
# =========================
for filename in os.listdir(INPUT_DIR):
    if not filename.lower().endswith(".wav"):
        continue

    audio_path = os.path.join(INPUT_DIR, filename)
    print(f"🎙️ Processing: {audio_path}")

    # 1) Diarization để tìm khoảng nói (không xuất speaker ra file)
    diarization = diar_pipeline(audio_path)

    # 2) Lưu các chunk (text + start + end) vào list
    #    Mỗi phần tử: {"start": float, "end": float, "text": str}
    outputs = []

    # Duyệt từng đoạn nói (turn) do pyannote xác định
    for idx, (turn, _, _speaker_label) in enumerate(diarization.itertracks(yield_label=True)):
        seg_start = float(turn.start)
        seg_end = float(turn.end)

        # Chia nhỏ nếu > 30s
        sub_segments = split_segment(seg_start, seg_end, max_duration=30.0)

        for sub_idx, (sub_start, sub_end) in enumerate(sub_segments):
            tmp_audio = f"/tmp/segment_{idx}_{sub_idx}.wav"
            ok = cut_audio_segment(audio_path, sub_start, sub_end, tmp_audio)
            if not ok:
                continue

            try:
                # return_timestamps=True để lấy 'chunks' kèm (start, end)
                # generate_kwargs: language='vi' để bắt buộc tiếng Việt
                result = asr_pipeline(
                    tmp_audio,
                    return_timestamps=True,
                    generate_kwargs={"language": "vi", "task": "transcribe"},
                )

                chunks = result.get("chunks")
                if chunks:
                    for ch in chunks:
                        ch_text = (ch.get("text") or "").strip()
                        ts = ch.get("timestamp")  # (start, end) theo tmp
                        if not ch_text:
                            continue

                        if (
                            ts
                            and isinstance(ts, (list, tuple))
                            and len(ts) == 2
                            and ts[0] is not None
                            and ts[1] is not None
                        ):
                            abs_start = float(sub_start) + float(ts[0])
                            abs_end = float(sub_start) + float(ts[1])
                        else:
                            # fallback: dùng biên sub-segment nếu thiếu timestamp chi tiết
                            abs_start = float(sub_start)
                            abs_end = float(sub_end)

                        outputs.append({
                            "start": round(abs_start, 3),
                            "end": round(abs_end, 3),
                            "text": ch_text,
                        })
                else:
                    # fallback: chỉ có text toàn đoạn
                    full_text = (result.get("text") or "").strip()
                    if full_text:
                        outputs.append({
                            "start": round(float(sub_start), 3),
                            "end": round(float(sub_end), 3),
                            "text": full_text,
                        })

            except Exception as e:
                print(f"⚠️ Whisper failed on segment {idx}_{sub_idx} of {filename}: {e}")

    # 3) Sắp xếp theo thời gian bắt đầu, loại bỏ trùng lặp
    outputs.sort(key=lambda x: (x["start"], x["end"]))
    deduped = []
    seen = set()
    for o in outputs:
        key = (round(o["start"], 3), round(o["end"], 3), o["text"])
        if key not in seen:
            seen.add(key)
            deduped.append(o)

    # 4) Ghi ra .txt theo format:
    #    <text>\n<start>--><end>\n\n
    out_basename = os.path.splitext(filename)[0]
    out_txt = os.path.join(OUTPUT_DIR, out_basename + ".txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        for o in deduped:
            # Làm phẳng xuống dòng trong text để giữ 1 dòng/đoạn
            text_line = o["text"].replace("\n", " ").strip()
            f.write(text_line + "\n")
            f.write(f"{fmt_ts(o['start'])}-->{fmt_ts(o['end'])}\n\n")

    print(f"✅ Saved: {out_txt}")

print("🎉 All done!")
