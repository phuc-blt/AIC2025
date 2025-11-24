#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import time
from rapidfuzz import fuzz
import google.generativeai as genai

# =============== CONFIG ===============
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/L25"
OUTPUT_DIR      = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llm/L25"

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
    sentences = re.split(r"(?<=[\.\?!])\s+|\n{2,}", text.strip())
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

# ---------- PROMPTS (THPTQG đa môn) ----------

def build_extract_prompt(text):
    return f"""
Bạn là một trợ giảng AI cho **ôn thi THPT Quốc gia** (đa môn: Toán, Ngữ văn, Tiếng Anh, Vật lí, Hóa, Sinh, Lịch sử, Địa lí, GDCD, Tin học, ...).
Hãy đọc transcript sau và trích xuất **các ý chính phục vụ ôn tập**. Hãy cố gắng suy đoán **môn học** nếu có thể.

Quan trọng:
- **BỎ QUA** mọi nội dung không liên quan học thuật (lời chào/kết, quảng cáo/tuyển sinh/học bổng, kêu gọi subscribe, PR trường/lớp, lời chúc, off-topic).
- **KHÔNG** tóm tắt lan man; chỉ lấy nội dung giúp ôn thi: khái niệm/công thức/dạng bài/bước giải/mẫu lập luận, ví dụ minh họa, mẹo làm bài, lỗi sai thường gặp, trích dẫn/đoạn văn (nếu là Văn), thông điệp/ý nghĩa (nếu là Văn), kỹ thuật làm bài (MB–TB–KB, outline).
- Nếu đoạn không có ý kiến thức rõ ràng, **bỏ qua**.

Với mỗi **ý chính**, trả về đúng format sau (đúng thứ tự, đúng nhãn, dùng tiếng Việt):

* **Chủ đề/Bài học:** ...
* **Môn học (suy đoán):** ...
* **Thời gian video:** <start_time --> end_time>
* **Trọng tâm kiến thức:** ...
* **Dạng bài / Công thức / Khái niệm:** ...
* **Ví dụ / Bước giải / Mẫu lập luận:** ...
* **Mẹo / Chiến lược làm bài:** ...
* **Lỗi sai thường gặp / Lưu ý:** ...
* **Kết luận / Tips ghi nhớ:** ...

Ghi chú:
- Nếu không chắc môn học, ghi: "Không xác định rõ (suy đoán: ...)".
- **Thời gian video**: lấy mốc trong đoạn; nếu chỉ có một mốc, điền dạng <mm:ss.xxx --> mm:ss.xxx>.
- Mỗi **ý chính** cách nhau **1 dòng trống**.

Transcript:
{text}
""".strip()


def build_merge_prompt(events_text):
    return f"""
Dưới đây là danh sách các **ý chính ôn thi THPTQG (đa môn)** đã trích xuất theo từng đoạn nhỏ.
Một số ý có thể trùng lặp (cùng chủ đề, cùng môn, thời gian video gần nhau).

Hãy gộp & chuẩn hóa theo quy tắc:

1) **Gộp trùng** nếu cùng **Chủ đề/Bài học** (hoặc gần nghĩa), cùng **Môn học** (hoặc suy đoán giống), và **thời gian video** cách nhau ≤ 60 giây.
   - Giữ phiên bản **đầy đủ hơn** (nếu 2 bản bổ sung chi tiết cho nhau, hãy nhập chung nội dung).
   - Không gộp các ý thuộc **khác chủ đề** hoặc **khác môn**.

2) Chuẩn hóa các mục, viết ngắn gọn, trọng tâm ôn thi (không lan man). 
   - Nếu là Ngữ văn, mục "Ví dụ / Bước giải / Mẫu lập luận" có thể là **mẫu dàn ý** (MB–TB–KB), **luận điểm–luận cứ–dẫn chứng**.
   - Nếu là các môn tự nhiên/ngoại ngữ, ưu tiên **công thức, định nghĩa, dạng bài, bước giải, ví dụ tính toán/bài mẫu, cấu trúc ngữ pháp**.

3) Trả kết quả đúng format (đúng thứ tự, đúng nhãn). Mỗi ý cách nhau **1 dòng trống**:

* **Chủ đề/Bài học:** ...
* **Môn học (suy đoán):** ...
* **Thời gian video:** <start_time --> end_time>
* **Trọng tâm kiến thức:** ...
* **Dạng bài / Công thức / Khái niệm:** ...
* **Ví dụ / Bước giải / Mẫu lập luận:** ...
* **Mẹo / Chiến lược làm bài:** ...
* **Lỗi sai thường gặp / Lưu ý:** ...
* **Kết luận / Tips ghi nhớ:** ...

Dữ liệu đầu vào:
{events_text}
""".strip()

# ---------- Parsing & Dedup ----------

def parse_items(text):
    """Cắt mỗi 'ý chính' theo marker '* **Chủ đề/Bài học:**' """
    if not text or not text.strip():
        return []
    blocks = re.split(r"\n(?=\*\s\*\*Chủ đề/Bài học:\*\*)", text.strip())
    return [b.strip() for b in blocks if "**Chủ đề/Bài học:**" in b]

def _extract_field(ev_text, field_label):
    pattern = rf"\*\*{re.escape(field_label)}:\*\*\s*(.+)"
    m = re.search(pattern, ev_text)
    return m.group(1).strip() if m else None

def normalize_for_dedup(topic, subject):
    key = (topic or "").strip().lower()
    sub = (subject or "").strip().lower()
    key = re.sub(r"\s+", " ", key)
    sub = re.sub(r"\s+", " ", sub)
    return f"{key}||{sub}"

def deduplicate_items(blocks, threshold=90):
    """
    Loại bỏ trùng theo (Chủ đề/Bài học + Môn học).
    Dùng fuzzy cho phần Chủ đề; Môn học so sánh trực tiếp sau normalize.
    """
    unique, seen = [], []
    for b in blocks:
        topic = _extract_field(b, "Chủ đề/Bài học") or ""
        subject = _extract_field(b, "Môn học (suy đoán)") or ""
        key = normalize_for_dedup(topic, subject)
        # tách lại để so fuzzy theo topic + exact subject
        key_topic, key_subject = key.split("||")
        is_dup = False
        for s in seen:
            s_topic, s_subject = s.split("||")
            if key_subject == s_subject and fuzz.ratio(key_topic, s_topic) >= threshold:
                is_dup = True
                break
        if not is_dup:
            seen.append(key)
            unique.append(b)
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
    all_blocks = []

    for i, chunk in enumerate(chunks):
        print(f"🧩 Chunk {i+1}/{len(chunks)}...")
        prompt = build_extract_prompt(chunk)
        chunk_result = safe_generate(prompt)
        items = parse_items(chunk_result)
        print(f"  → {len(items)} ý chính")
        all_blocks.extend(items)

    print("🧹 Lọc trùng nội bộ (sau bước extract)...")
    unique_blocks = deduplicate_items(all_blocks, threshold=90)

    if not unique_blocks:
        print("ℹ️ Không trích xuất được ý chính nào sau bước extract.")
        return

    print("🧠 Gọi Gemini để gộp/chuẩn hóa các ý trùng...")
    merged_text = safe_generate(build_merge_prompt("\n\n".join(unique_blocks)))
    final_blocks = parse_items(merged_text)

    if not final_blocks:
        print("⚠️ Merge không trả về block hợp lệ. Dùng unique_blocks.")
        final_blocks = unique_blocks

    print(f"✅ Tổng cộng: {len(final_blocks)} ý chính sau khi gộp/chuẩn hóa")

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
