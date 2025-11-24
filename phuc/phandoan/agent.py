# pipeline_batch.py
# -*- coding: utf-8 -*-

"""
Batch agent:
- Import 3 prompt: introduc.py (build_filter_prompt), sumary.py (build_segment_prompt), check.py (build_review_merge_prompt)
- Đọc tất cả transcript trong TRANSCRIPTS_DIR
- Pipeline: Lọc giới thiệu -> Phân đoạn -> Rà soát & gộp
- Bắt buộc mỗi sự kiện có "Khoảng thời gian video" (ưu tiên dùng mốc từ input)
- Lưu mỗi transcript ra 1 file .txt duy nhất chứa danh sách sự kiện đã gộp

Yêu cầu:
  pip install google-generativeai
"""

from __future__ import annotations
import os
import re
import glob
from typing import List

# === CONFIG ===
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/transcripts"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llmts"
API_KEY = "AIzaSyDckdSk5hJdG7TPqd92kHmYOXg4TgBFwZ4"
MODEL = "gemini-1.5-flash"

# === LLM (Gemini) ===
try:
    import google.generativeai as genai
except Exception as e:
    raise RuntimeError("Chưa cài đặt google-generativeai. Chạy: pip install google-generativeai") from e

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(model_name=MODEL)

# === Import 3 prompt có sẵn ===
try:
    from introduct import build_filter_prompt
except Exception as e:
    raise ImportError("Không thể import build_filter_prompt từ introduct.py") from e

try:
    from sumary import build_segment_prompt
except Exception as e:
    raise ImportError("Không thể import build_segment_prompt từ summary.py") from e

try:
    from check import build_review_merge_prompt
except Exception as e:
    raise ImportError("Không thể import build_review_merge_prompt từ check.py") from e


# === Helpers ===
TIME_PATTERNS = [
    r"\[\d{1,2}:\d{2}\]",                 # [mm:ss]
    r"\[\d{1,2}:\d{2}\.\d{1,3}\]",        # [mm:ss.mmm]
    r"\d{1,2}:\d{2}\.\d{1,3}",            # mm:ss.mmm
    r"\d{1,2}:\d{2}:\d{2}",               # hh:mm:ss
    r"\d{1,2}:\d{2}",                     # mm:ss
    r"\d{2}:\d{2}\.\d{3}",                # 00:00.000
]

def extract_all_timecodes(text: str, max_return: int = 200) -> List[str]:
    """
    Trích toàn bộ mốc thời gian có trong transcript theo các pattern phổ biến.
    Trả về danh sách mốc (giữ nguyên hình thức như trong input), unique theo thứ tự xuất hiện.
    """
    seen = set()
    ordered = []
    for pat in TIME_PATTERNS:
        for m in re.finditer(pat, text):
            t = m.group(0)
            if t not in seen:
                seen.add(t)
                ordered.append(t)
                if len(ordered) >= max_return:
                    return ordered
    return ordered

def call_llm(prompt: str, temperature: float = 0.2, top_p: float = 1.0, top_k: int = 40) -> str:
    """Gọi Gemini, trả về plain text."""
    resp = model.generate_content(
        prompt,
        generation_config={
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        },
    )
    return getattr(resp, "text", "").strip()

def extract_real_news_block(filtered_output: str) -> str:
    """
    Tách khối [ĐOẠN TIN THẬT SỰ ĐÃ LỌC] từ output bước 1.
    Nếu không thấy, trả về toàn bộ output (để không chặn pipeline).
    """
    pattern = r"\[ĐOẠN\s+TIN\s+THẬT\s+SỰ\s+ĐÃ\s+LỌC\]\s*(.*)"
    m = re.search(pattern, filtered_output, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return filtered_output.strip()

    tail = m.group(1).strip()
    # Cắt nếu có header khác sau đó.
    next_header = re.search(r"\n\s*\[[^\]]+\]\s*", tail, flags=re.IGNORECASE)
    if next_header:
        return tail[:next_header.start()].strip()
    return tail

def enforce_video_time_field(events_text: str) -> str:
    """
    Đảm bảo mỗi block sự kiện đều có dòng:
    '* **Khoảng thời gian video:** <...>'
    Nếu thiếu, tự động bổ sung với 'Không rõ' mà KHÔNG bịa mốc mới.
    """
    blocks = re.split(r"(\n\s*\n)", events_text)  # tách theo 2 dòng trống nhưng giữ delimiter
    out_parts = []
    buffer = ""
    for part in blocks:
        buffer += part
        # Khi gặp delimiter hoặc kết thúc, kiểm tra block hiện tại có tiêu đề sự kiện không:
        if part.strip() == "" or part.endswith("\n\n"):
            block = buffer.strip()
            if block.startswith("* **Tiêu đề sự kiện:**"):
                if "Khoảng thời gian video:" not in block:
                    # Thêm dòng thiếu vào cuối block
                    if not block.endswith("\n"):
                        block += "\n"
                    block += "* **Khoảng thời gian video:** Không rõ"
                out_parts.append(block)
            elif block:
                out_parts.append(block)
            buffer = ""
    if buffer.strip():
        block = buffer.strip()
        if block.startswith("* **Tiêu đề sự kiện:**") and "Khoảng thời gian video:" not in block:
            if not block.endswith("\n"):
                block += "\n"
            block += "* **Khoảng thời gian video:** Không rõ"
        out_parts.append(block)
    # Ghép lại, giữa các block cách nhau 1 dòng trống
    return "\n\n".join([b for b in out_parts if b.strip()])

def split_final_events(merged_output: str) -> List[str]:
    """
    Cắt danh sách sự kiện từ output bước 3 (review & merge).
    - Bỏ phần [CHECKLIST] (nếu có)
    - Tách theo 2 dòng trống
    - Giữ các block có format sự kiện (bắt đầu bằng '* **Tiêu đề sự kiện:**')
    """
    # Cắt trước phần [CHECKLIST]
    checklist_pos = merged_output.find("[CHECKLIST]")
    core = merged_output if checklist_pos == -1 else merged_output[:checklist_pos]
    core = core.strip()

    blocks = re.split(r"\n\s*\n", core, flags=re.DOTALL)

    events = []
    for b in blocks:
        b2 = b.strip()
        if not b2:
            continue
        if b2.lstrip().startswith("* **Tiêu đề sự kiện:**"):
            # Đảm bảo có trường "Khoảng thời gian video"
            if "Khoảng thời gian video:" not in b2:
                if not b2.endswith("\n"):
                    b2 += "\n"
                b2 += "* **Khoảng thời gian video:** Không rõ"
            events.append(b2)
    return events

def attach_time_hints_to_prompt(prompt: str, timecodes: List[str], max_show: int = 60) -> str:
    """
    Đính kèm phần 'GỢI Ý MỐC THỜI GIAN CÓ TRONG INPUT' vào *cuối* prompt,
    để nhắc LLM sử dụng các mốc này khi điền 'Khoảng thời gian video'.
    (Không đảm bảo khớp từng câu — nhưng giúp model ưu tiên mốc có sẵn, tránh bịa.)
    """
    if not timecodes:
        return prompt
    head = "\n\n[PHỤ LỤC — GỢI Ý MỐC THỜI GIAN CÓ TRONG INPUT]\n"
    head += "- Chỉ sử dụng mốc xuất hiện trong văn bản (không tạo mới).\n"
    head += "- Nếu không xác định được cho sự kiện, ghi 'Không rõ'.\n"
    shown = timecodes[:max_show]
    head += "Các mốc trích được (theo thứ tự xuất hiện):\n" + ", ".join(shown) + "\n"
    return prompt + head


# === Core processing ===
def process_one_file(filepath: str, temperature: float = 0.2) -> None:
    filename = os.path.basename(filepath)
    print(f"\n📄 Xử lý: {filename}")

    with open(filepath, "r", encoding="utf-8") as f:
        transcript = f.read()

    # Trích mốc thời gian từ transcript để ép model dùng khi điền cho sự kiện
    all_timecodes = extract_all_timecodes(transcript)
    if all_timecodes:
        print(f"⏱️  Phát hiện {len(all_timecodes)} mốc thời gian trong input.")

    # --- Bước 1: Lọc giới thiệu ---
    prompt1 = build_filter_prompt(transcript)
    # Gắn gợi ý mốc thời gian cho bước 1 (để model giữ nguyên & không xoá nhầm)
    prompt1 = attach_time_hints_to_prompt(prompt1, all_timecodes)
    out1 = call_llm(prompt1, temperature=temperature)

    real_news = extract_real_news_block(out1)
    if not real_news.strip():
        print("⚠️  Không tìm thấy phần [ĐOẠN TIN THẬT SỰ ĐÃ LỌC], dùng fallback (toàn bộ output Bước 1).")
        real_news = out1

    # --- Bước 2: Phân đoạn sự kiện ---
    prompt2 = build_segment_prompt(real_news)
    # Gắn gợi ý mốc thời gian để model điền <start --> end> từ chính các mốc này
    prompt2 = attach_time_hints_to_prompt(prompt2, all_timecodes)
    out2 = call_llm(prompt2, temperature=temperature)
    # Hậu kiểm: đảm bảo mỗi block có "Khoảng thời gian video"
    out2_fixed = enforce_video_time_field(out2)

    # --- Bước 3: Rà soát & gộp ---
    prompt3 = build_review_merge_prompt(out2_fixed)
    prompt3 = attach_time_hints_to_prompt(prompt3, all_timecodes)
    out3 = call_llm(prompt3, temperature=temperature)
    out3_fixed = enforce_video_time_field(out3)

    # --- Rút trích danh sách sự kiện cuối cùng ---
    final_events = split_final_events(out3_fixed)

    # In tổng cộng
    print(f"✅ Tổng cộng: {len(final_events)} sự kiện sau khi gộp")

    # === Lưu ra file .txt duy nhất ===
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(filename)[0]
    save_path_txt = os.path.join(OUTPUT_DIR, f"{base}.txt")

    with open(save_path_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(final_events))

    print(f"💾 Đã lưu: {save_path_txt}")


def main():
    print("🚀 Batch pipeline bắt đầu")
    print(f"  - TRANSCRIPTS_DIR = {TRANSCRIPTS_DIR}")
    print(f"  - OUTPUT_DIR      = {OUTPUT_DIR}")
    print(f"  - MODEL           = {MODEL}")

    files = sorted(glob.glob(os.path.join(TRANSCRIPTS_DIR, "*.txt")))
    if not files:
        print("❌ Không tìm thấy transcript .txt nào trong thư mục cấu hình.")
        return

    for fp in files:
        try:
            process_one_file(fp, temperature=0.2)
        except Exception as e:
            print(f"⛔ Lỗi khi xử lý {os.path.basename(fp)}: {e}")

    print("\n🎉 Hoàn tất batch pipeline.")


if __name__ == "__main__":
    main()
