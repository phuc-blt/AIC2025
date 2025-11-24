#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import time
from rapidfuzz import fuzz
import google.generativeai as genai

# =============== CONFIG ===============
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/K01"
OUTPUT_DIR      = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llm/K01"
API_KEY = "AIzaSyDoF3_r5ErLwuo2A_WcfNfmH4MLWFaavtg"
#"AIzaSyCylMw6IAs4ovcVwjGuVp6yZwh2reYOlqs"

#"AIzaSyBky_xrt8hx12e2B1d-o7wkSZ-_vW2ReQg"
#"AIzaSyDQV4RtrKBRY7oA9aB7LZqV6rKoG1HS_yM"
#"AIzaSyDxgJ_nk9vzSdNzJ5uDh_8HdCRjiVNcyh8"
#"AIzaSyDckdSk5hJdG7TPqd92kHmYOXg4TgBFwZ4"
MODEL = "gemini-1.5-flash"

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(model_name=MODEL)



# =============== UTILS ===============

def chunk_text(text, max_length=12000):
    """Chia transcript thành các đoạn nhỏ < max_length chars."""
    sentences = re.split(r"(?<=[\.\?!])\s+", text.strip())
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_length:
            current += (s + " ")
        else:
            if current.strip():
                chunks.append(current.strip())
            current = s + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks

# ---------- PROMPTS (Cycling-specific) ----------

def build_extract_prompt(text):
    return f"""
Bạn là một bình luận viên AI cho **môn đua xe đạp**.
Hãy đọc nội dung sau và trích xuất các **sự kiện chính trong cuộc đua**.

Với mỗi sự kiện, hãy ghi rõ đầy đủ các mục sau (đúng thứ tự, đúng nhãn):

* **Diễn biến:** (tóm tắt ngắn gọn sự kiện, ví dụ: "Domesco Đồng Tháp vượt 620 Châu Thới Vĩnh Long")
* **Thời gian video:** <start_time --> end_time>
* **Đội/Tay đua liên quan:** (liệt kê rõ các tay đua/đội xuất hiện)
* **Hành động:** (ai đã làm gì, ví dụ: "Peter Rikunov kéo tốc độ, TP.HCM rớt 2 tay đua")
* **Kết quả/Tác động:** (hệ quả ngay sau diễn biến, ví dụ: "Khoảng cách rút còn 39 giây; Ivanov giữ áo vàng")

Yêu cầu:
- Viết bằng tiếng Việt.
- Chỉ tập trung vào **diễn biến thể thao** (chiến thuật, tấn công, kéo, vượt, tách nhóm, rớt lại, áo vàng/áo xanh/áo trắng, đồng đội…).
- Không mô tả kiểu thời sự/xã hội.
- Mỗi sự kiện cách nhau đúng 1 dòng trống.
- Nếu trong đoạn không có sự kiện rõ ràng, bỏ qua.

Nội dung:
{text}
""".strip()


def build_merge_prompt(events_text):
    return f"""
Dưới đây là danh sách các **sự kiện đua xe đạp** đã được trích xuất theo từng đoạn nhỏ.
Một số sự kiện có thể trùng lặp hoặc mô tả cùng một diễn biến.

Yêu cầu gộp & chuẩn hóa:

1) **Gộp trùng** nếu mô tả cùng diễn biến và thời gian video gần nhau (cách nhau <= 30 giây).
   - Nếu 2 sự kiện chỉ khác cách diễn đạt → gộp lại thành 1 sự kiện đầy đủ hơn.
   - Nếu có bổ sung chi tiết → giữ lại chi tiết đầy đủ hơn.
   - **KHÔNG** gộp các sự kiện khác biệt (ví dụ: một sự kiện “vượt nhóm” và một sự kiện “rớt lại”).

2) Viết lại mục **Diễn biến** ngắn gọn, rõ ràng, đúng chất thể thao.

3) Output phải theo **đúng format** sau (đúng thứ tự, đúng nhãn), mỗi sự kiện cách nhau **1 dòng trống**:

* **Diễn biến:** ...
* **Thời gian video:** <start_time --> end_time>
* **Đội/Tay đua liên quan:** ...
* **Hành động:** ...
* **Kết quả/Tác động:** ...

Dữ liệu đầu vào:
{events_text}
""".strip()

# ---------- Parsing & Dedup ----------

def parse_events_blocks(text):
    """Cắt mỗi sự kiện theo marker '* **Diễn biến:**' """
    if not text or not text.strip():
        return []
    blocks = re.split(r"\n(?=\*\s\*\*Diễn biến:\*\*)", text.strip())
    return [b.strip() for b in blocks if "**Diễn biến:**" in b]

def _extract_field(ev_text, field_label):
    pattern = rf"\*\*{re.escape(field_label)}:\*\*\s*(.+)"
    m = re.search(pattern, ev_text)
    return m.group(1).strip() if m else None

def normalize_key_for_dedup(text):
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()

def deduplicate_events(events_blocks, threshold=90):
    """Loại bỏ sự kiện trùng nhau theo nội dung **Diễn biến** (fuzzy)."""
    unique, seen_keys = [], []
    for ev in events_blocks:
        dien_bien = _extract_field(ev, "Diễn biến") or ""
        key = normalize_key_for_dedup(dien_bien)
        if not key:
            unique.append(ev)
            continue
        if not any(fuzz.ratio(key, k) >= threshold for k in seen_keys):
            seen_keys.append(key)
            unique.append(ev)
    return unique

# ---------- LLM helpers ----------

def safe_generate(prompt, retries=3, delay=15):
    last_err = None
    for i in range(retries):
        try:
            response = model.generate_content(prompt)
            txt = (response.text or "").strip()
            if txt:
                return txt
        except Exception as e:
            last_err = e
            print(f"❌ Gemini error ({i+1}/{retries}): {e}")
        time.sleep(delay)
    raise RuntimeError(f"Gọi Gemini thất bại. Lỗi cuối: {last_err}")

# ---------- Pipeline ----------

def process_transcript_file(filename):
    path = os.path.join(TRANSCRIPTS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        print(f"⚠️ File rỗng: {filename}")
        return

    print(f"\n📄 Đang xử lý: {filename}")
    chunks = chunk_text(text)
    all_events_blocks = []

    for i, chunk in enumerate(chunks):
        print(f"🧩 Chunk {i+1}/{len(chunks)}...")
        prompt = build_extract_prompt(chunk)
        chunk_result = safe_generate(prompt)
        events_blocks = parse_events_blocks(chunk_result)
        print(f"  → {len(events_blocks)} sự kiện")
        all_events_blocks.extend(events_blocks)

    print("🧹 Lọc trùng nội bộ (sau bước extract)...")
    unique_blocks = deduplicate_events(all_events_blocks, threshold=90)

    if not unique_blocks:
        print("ℹ️ Không trích xuất được sự kiện nào sau bước extract.")
        return

    print("🧠 Gọi Gemini để gộp/chuẩn hóa các sự kiện trùng...")
    merged_text = safe_generate(build_merge_prompt("\n\n".join(unique_blocks)))
    final_blocks = parse_events_blocks(merged_text)

    if not final_blocks:
        print("⚠️ Merge không trả về block hợp lệ. Dùng unique_blocks.")
        final_blocks = unique_blocks

    print(f"✅ Tổng cộng: {len(final_blocks)} sự kiện sau khi gộp/chuẩn hóa")

    # ---------- Lưu ----------
    base = os.path.splitext(filename)[0]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path_txt  = os.path.join(OUTPUT_DIR, f"{base}.txt")

    with open(save_path_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(final_blocks))

    print(f"💾 Đã lưu: {save_path_txt}")

# =============== MAIN ===============
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.isdir(TRANSCRIPTS_DIR):
        raise RuntimeError(f"Không tìm thấy thư mục TRANSCRIPTS_DIR: {TRANSCRIPTS_DIR}")

    files = [f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt")]
    if not files:
        print("❌ Không có file transcript nào.")
    else:
        for file in sorted(files):
            base = os.path.splitext(file)[0]
            save_path_txt = os.path.join(OUTPUT_DIR, f"{base}.txt")

            # Nếu file output đã tồn tại thì bỏ qua
            if os.path.exists(save_path_txt):
                print(f"⏭️ Bỏ qua {file}, đã có file output.")
                continue

            try:
                process_transcript_file(file)
            except Exception as e:
                print(f"❌ Lỗi khi xử lý {file}: {e}")
