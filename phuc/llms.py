import os
import re
import time
from rapidfuzz import fuzz

import torch
from transformers import pipeline

# === CONFIG ===
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/L23"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llm/L23"

# HuggingFace model + cache
MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"
CACHE_DIR = "/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache"  # Thư mục riêng để lưu mô hình cache

# === LOAD MODEL ===
print(f"🔄 Đang tải mô hình {MODEL_ID} từ Hugging Face...")
llama_pipeline = pipeline(
    "text-generation",
    model=MODEL_ID,
    tokenizer=MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    cache_dir=CACHE_DIR,
)
print("✅ Đã sẵn sàng.")

# === CALL MODEL ===
def call_llama(prompt, max_tokens=2048, temperature=0.7):
    response = llama_pipeline(
        prompt,
        max_new_tokens=max_tokens,
        temperature=temperature,
        do_sample=True,
        top_p=0.95,
        eos_token_id=llama_pipeline.tokenizer.eos_token_id,
        pad_token_id=llama_pipeline.tokenizer.pad_token_id,
    )
    return response[0]['generated_text'].replace(prompt, "").strip()

# === PROMPTS ===

def build_intro_detection_prompt(text):
    return f"""
Bạn là một công cụ phân tích video thể thao dựa trên transcript.

Văn bản dưới đây là bản ghi lời bình của một video thể thao, bao gồm thời gian và lời nói.

**Nhiệm vụ của bạn:**

1. Tìm ra các **đoạn giới thiệu hoặc giới thiệu tiêu đề sự kiện**. Đây là những đoạn xuất hiện ở đầu hoặc giữa video, dùng để:
   - Nêu tóm tắt các nội dung sắp có
   - Nhắc lại các nội dung đã trình bày
   - Dạng như "Hãy subscribe..." hoặc "trong video hôm nay bạn sẽ thấy..."

2. Chỉ ra **vị trí các đoạn giới thiệu**, dưới dạng:

- Đoạn 1: <start_time --> end_time>
- Đoạn 2: <start_time --> end_time>
...

**Lưu ý:**
- Chỉ đánh dấu các đoạn giới thiệu thực sự, không đánh dấu các sự kiện thật trong video.
- Nếu không có đoạn giới thiệu, hãy trả lời: [KHÔNG CÓ].

--- Transcript đầu vào ---

{text}
"""

def build_extract_event_prompt(text):
    return f"""
Bạn là một trợ lý phân tích thể thao.

Transcript dưới đây là lời bình có thời gian của một video thể thao, có thể gồm nhiều sự kiện. Các đoạn giới thiệu (nếu có) đã được loại bỏ.

**Yêu cầu:**

1. Trích xuất các **sự kiện thể thao quan trọng**, theo định dạng sau:

* **Tiêu đề sự kiện:** ...
* **Thời gian:** ...
* **Địa điểm:** ...
* **Ai làm gì:** ...
* **Ý nghĩa hoặc kết quả:** ...
* **Khoảng thời gian video:** <start_time --> end_time>

2. Mỗi sự kiện cách nhau một dòng trống.
3. Nếu không đủ thông tin về một trường, có thể ghi là: [Không rõ].
4. Trả lời bằng tiếng Việt.

--- Transcript đầu vào ---

{text}
"""

def build_merge_event_prompt(events_text):
    return f"""
Dưới đây là danh sách các sự kiện đã trích xuất từ một video thể thao. Một số sự kiện có thể trùng lặp hoặc bổ sung cho nhau.

**Nhiệm vụ của bạn:**

1. **So sánh các sự kiện**, nếu thấy:
   - Nội dung tương tự, nói về cùng người/cùng đội/cùng kết quả
   - Thời gian video cách nhau không quá 30 giây
   - Có thể gộp lại cho đầy đủ, rõ ràng hơn

→ Hãy **gộp lại thành 1 sự kiện tổng hợp**, với tiêu đề bao quát hơn.

2. Nếu nội dung **khác nhau rõ ràng**, không được gộp (ngay cả khi cùng thời điểm hay đội thi đấu).

3. Kết quả trả về: danh sách sự kiện **sau khi gộp**, vẫn theo định dạng:

* **Tiêu đề sự kiện:** ...
* **Thời gian:** ...
* **Địa điểm:** ...
* **Ai làm gì:** ...
* **Ý nghĩa hoặc kết quả:** ...
* **Khoảng thời gian video:** <start_time --> end_time>

Mỗi sự kiện cách nhau 1 dòng trống.

--- Danh sách sự kiện ban đầu ---

{events_text}
"""

# === UTILS ===

def chunk_text(text, max_length=12000):
    sentences = text.split(". ")
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) < max_length:
            current += s + ". "
        else:
            chunks.append(current.strip())
            current = s + ". "
    if current: chunks.append(current.strip())
    return chunks

def parse_events_blocks(text):
    return re.findall(r"(\* \*\*Tiêu đề sự kiện:\*\*.+?)(?=\n\* \*\*Tiêu đề sự kiện:|\Z)", text.strip(), re.DOTALL)

def normalize_title(text):
    match = re.search(r"\*\*Tiêu đề sự kiện:\*\*\s*(.+)", text)
    return re.sub(r"\s+", " ", match.group(1).strip().lower()) if match else ""

def deduplicate_events(events, threshold=90):
    unique, seen = [], []
    for ev in events:
        title = normalize_title(ev)
        if not any(fuzz.ratio(title, t) >= threshold for t in seen):
            seen.append(title)
            unique.append(ev)
    return unique

def remove_intro_segments(text, intro_ranges):
    for line in intro_ranges:
        m = re.search(r"<(\d{2}:\d{2}.\d+)\s*-->\s*(\d{2}:\d{2}.\d+)>", line)
        if m:
            start, end = m.group(1), m.group(2)
            # Regex match and remove all lines within that time range
            text = re.sub(rf"{start}-->{end}.*?(?=\d{{2}}:\d{{2}}\.\d+-->\d{{2}}:\d{{2}}\.\d+|\Z)", "", text, flags=re.DOTALL)
    return text

# === MAIN PROCESSING ===

def process_transcript_file(filename):
    path = os.path.join(TRANSCRIPTS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        print(f"⚠️ File rỗng: {filename}")
        return

    print(f"\n📄 Đang xử lý: {filename}")
    chunks = chunk_text(text)
    all_events = []

    for i, chunk in enumerate(chunks):
        print(f"🧩 Chunk {i+1}/{len(chunks)}")

        # Prompt 1: Detect intro segments
        intro_prompt = build_intro_detection_prompt(chunk)
        intro_result = call_llama(intro_prompt)
        intro_lines = [line for line in intro_result.strip().splitlines() if "<" in line and "-->" in line]

        # Remove intro segments
        cleaned_chunk = remove_intro_segments(chunk, intro_lines)

        # Prompt 2: Extract events
        extract_prompt = build_extract_event_prompt(cleaned_chunk)
        extract_result = call_llama(extract_prompt)
        events = parse_events_blocks(extract_result)
        print(f"  → {len(events)} sự kiện")
        all_events.extend(events)

    print("🧹 Lọc trùng nội bộ...")
    unique_events = deduplicate_events(all_events)

    print("🧠 Gộp sự kiện trùng...")
    merge_prompt = build_merge_event_prompt("\n\n".join(unique_events))
    merged_result = call_llama(merge_prompt)
    final_events = parse_events_blocks(merged_result)

    print(f"✅ Tổng cộng: {len(final_events)} sự kiện sau khi gộp")

    # Lưu kết quả
    base = os.path.splitext(filename)[0]
    save_path_txt = os.path.join(OUTPUT_DIR, f"{base}.txt")
    with open(save_path_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(final_events))
    print(f"💾 Đã lưu: {save_path_txt}")

# === RUNNER ===

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt")]

    if not files:
        print("❌ Không có file transcript nào.")
    else:
        for file in files:
            base = os.path.splitext(file)[0]
            save_path_txt = os.path.join(OUTPUT_DIR, f"{base}.txt")
            if os.path.exists(save_path_txt):
                print(f"⏭️ Bỏ qua {file}, đã có file output.")
                continue
            try:
                process_transcript_file(file)
            except Exception as e:
                print(f"❌ Lỗi khi xử lý {file}: {e}")
