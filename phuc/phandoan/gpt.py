# pipeline_batch_hf.py
# -*- coding: utf-8 -*-

"""
Batch agent (HuggingFace Router / GPT-OSS-120B):
- Import 3 prompt: introduc.py (build_filter_prompt), sumary.py (build_segment_prompt), check.py (build_review_merge_prompt)
- Đọc tất cả transcript trong TRANSCRIPTS_DIR
- Pipeline: Lọc giới thiệu -> Phân đoạn -> Rà soát & gộp
- Bắt buộc mỗi sự kiện có "Khoảng thời gian video" (ưu tiên dùng mốc từ input)
- Lưu mỗi transcript ra 1 file .txt duy nhất chứa danh sách sự kiện đã gộp

Backend: Hugging Face Router (OpenAI-compatible)
  base_url = "https://router.huggingface.co/v1"
  model    = "openai/gpt-oss-120b:together"
  auth     = HF_TOKEN (env hoặc HF_TOKEN_OVERRIDE)
"""

from __future__ import annotations
import os
import re
import glob
import time
from typing import List, Optional

# === CONFIG ===
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/transcripts"
OUTPUT_DIR      = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llmt"

# HF Router (OpenAI-compatible)
HF_BASE_URL = "https://router.huggingface.co/v1"
HF_MODEL    = "openai/gpt-oss-120b:together"
HF_TOKEN_OVERRIDE = ""  # KHÔNG KHUYẾN NGHỊ commit

# Generation options
TEMPERATURE    = 0.1          # kỷ luật hơn với format
TOP_P          = 0.9
MAX_TOKENS     = 4096         # nới thêm để tránh cắt cụt
FREQ_PENALTY   = 0.0
PRES_PENALTY   = 0.0
MAX_RETRIES    = 3
RETRY_SLEEP_S  = 2.0

# Ép model phải in đúng format chuẩn
FORMAT_CONTRACT = """
Chỉ dùng dữ liệu đầu vào, không suy diễn. In đúng khung, mỗi sự kiện cách nhau 1 dòng trống:

* **Tiêu đề sự kiện:** ...
* **Thời gian:** ...
* **Địa điểm:** ...
* **Ai làm gì:** ...
* **Ý nghĩa hoặc kết quả:** ...
* **Khoảng thời gian video:** <start_time --> end_time>

Nếu không tìm thấy sự kiện nào trong dữ liệu, in đúng 1 dòng: [NO_EVENTS]
"""

# ƯU TIÊN KHÔNG BỎ SÓT SỰ KIỆN — dùng cho Bước 2
SEGMENTATION_CONTRACT = r"""
[CHẾ ĐỘ PHÂN ĐOẠN KHÔNG BỎ SÓT]
Mục tiêu: TÁCH TỐI ĐA các sự kiện hạt nhân (atomic), sau đó có thể gộp ở bước 3. Ưu tiên RECALL > PRECISION.

Quy tắc:
1) Duyệt tuần tự từng câu/đoạn. Nếu một câu có >=2 hành động độc lập (dấu hiệu: “và”, “đồng thời”, “cũng”, liệt kê, nhiều động từ/chủ thể) → tách thành >=2 sự kiện.
2) Bất kỳ cấu trúc [Chủ thể + Hành động] + (thời gian/địa điểm/số liệu/kết quả/biện pháp) → tạo 1 sự kiện.
3) Danh sách/địa phương/liệt kê → mỗi mục là 1 sự kiện riêng nếu có hành động/kết quả riêng.
4) Khi phân vân: TÁCH RIÊNG (over-segmentation).
5) Trường thiếu ghi “Không rõ”.

Mốc thời gian video:
- Chỉ dùng mốc có trong input. Không tự tạo mốc mới.
- Nếu câu/đoạn có “A-->B” → dùng <A --> B>. Nếu chỉ có 1 mốc gần nhất → có thể dùng làm cả start & end; nếu không chắc → “Không rõ”.

Giữ đúng format mẫu của FORMAT_CONTRACT.
Cuối cùng in thêm: [EVENT_COUNT: <số nguyên>]
"""

# CHỐNG GỘP NHẦM — dùng cho Bước 3
MERGE_CONTRACT = r"""
[CHẾ ĐỘ GỘP THẬN TRỌNG]
Mục tiêu: Gộp CHỈ khi thật sự trùng chủ đề/chủ thể/hành động và mốc video sát nhau.

Gộp KHI VÀ CHỈ KHI:
- Cùng chủ đề + cùng (hoặc rất gần) chủ thể & hành động CỐT LÕI, VÀ
- Khoảng thời gian video cách nhau < 30 giây (hoặc cùng đoạn), HOẶC
- Hai mô tả là bổ sung số liệu/chi tiết cho CÙNG một diễn biến.

KHÔNG GỘP nếu:
- Khác chủ thể chính, khác hành động chính, hoặc là hai tuyến thông tin riêng (dù cùng thời gian/địa điểm/lĩnh vực).
- Một sự kiện là hệ quả tiếp nối sự kiện kia.

Cách gộp:
- Giữ phiên bản SAU, nhập số liệu còn thiếu vào “Ý nghĩa hoặc kết quả”. Không bịa.
- Mốc video: chỉ dùng mốc có trong input. Giao nhau/liền kề (<30s) → có thể dùng khoảng bao quát; khác biệt rõ → KHÔNG gộp.

Giữ đúng format mẫu của FORMAT_CONTRACT.
Cuối cùng in thêm: [EVENT_COUNT: <số nguyên>]
"""

# === Import 3 prompt có sẵn ===
try:
    from introduct import build_filter_prompt   # sửa lại đúng tên file
except Exception as e:
    raise ImportError("Không thể import build_filter_prompt từ introduc.py") from e

try:
    from sumary import build_segment_prompt
except Exception as e:
    raise ImportError("Không thể import build_segment_prompt từ sumary.py") from e

try:
    from check import build_review_merge_prompt
except Exception as e:
    raise ImportError("Không thể import build_review_merge_prompt từ check.py") from e

# === Thư viện OpenAI SDK (dùng cho HF Router) ===
try:
    from openai import OpenAI
except Exception as e:
    raise RuntimeError("Chưa cài đặt openai. Chạy: pip install 'openai>=1.40.0'") from e

# === Helpers: thời gian & format ===
TIME_PATTERNS = [
    r"\[\d{1,2}:\d{2}\]",
    r"\[\d{1,2}:\d{2}\.\d{1,3}\]",
    r"\d{1,2}:\d{2}\.\d{1,3}",
    r"\d{1,2}:\d{2}:\d{2}",
    r"\d{1,2}:\d{2}",
    r"\d{2}:\d{2}\.\d{3}",
]

def extract_all_timecodes(text: str, max_return: int = 400) -> List[str]:
    seen, ordered = set(), []
    for pat in TIME_PATTERNS:
        for m in re.finditer(pat, text):
            t = m.group(0)
            if t not in seen:
                seen.add(t); ordered.append(t)
                if len(ordered) >= max_return:
                    return ordered
    return ordered

def attach_time_hints_to_prompt_for_oss(prompt: str, timecodes: List[str], max_show: int = 100) -> str:
    if not timecodes:
        return prompt
    tail = ", ".join(timecodes[:max_show])
    suffix = [
        "",
        "[PHỤ LỤC MỐC THỜI GIAN — CHỈ THAM CHIẾU, KHÔNG BỊA]",
        "- Chỉ dùng đúng mốc xuất hiện trong input. Không tự tạo mốc mới.",
        "- Nếu không xác định được cho một sự kiện: ghi 'Không rõ'.",
        f"- Danh sách mốc (thứ tự xuất hiện): {tail}",
    ]
    return prompt + "\n" + "\n".join(suffix)

def enforce_video_time_field(events_text: str) -> str:
    blocks = re.split(r"\n\s*\n", events_text.strip(), flags=re.DOTALL)
    out = []
    for b in blocks:
        block = b.strip()
        if not block:
            continue
        if ("Tiêu đề sự kiện:" in block) and ("Khoảng thời gian video:" not in block):
            block = block.rstrip() + "\n* **Khoảng thời gian video:** Không rõ"
        out.append(block)
    return "\n\n".join(out)

def split_final_events(merged_output: str) -> List[str]:
    """
    Parser "dễ tính":
    - Bỏ [CHECKLIST] nếu có.
    - Chấp nhận nhiều biến thể tiêu đề.
    - Block kết thúc khi có 2 dòng trống hoặc hết chuỗi.
    - Đảm bảo có "Khoảng thời gian video:".
    - Nếu có [NO_EVENTS] → trả list rỗng.
    """
    text = (merged_output or "").strip()
    if "[NO_EVENTS]" in text:
        return []

    pos = text.find("[CHECKLIST]")
    if pos != -1:
        text = text[:pos].strip()

    text = re.sub(r"\r\n?", "\n", text)
    chunks = re.split(r"\n\s*\n", text, flags=re.DOTALL)

    title_patterns = [
        r"^\s*\*\s*\*\*Tiêu đề sự kiện:\*\*",
        r"^\s*-\s*\*\*Tiêu đề sự kiện:\*\*",
        r"^\s*\*\s*Tiêu đề sự kiện:",
        r"^\s*Tiêu đề sự kiện:",
        r"^\s*\*\*Tiêu đề sự kiện:\*\*",
    ]
    title_re = re.compile("|".join(title_patterns), flags=re.IGNORECASE)

    events = []
    for chunk in chunks:
        block = chunk.strip()
        if not block:
            continue
        first_lines = block.splitlines()[:3]
        if not (title_re.search(first_lines[0]) or any("Tiêu đề sự kiện:" in ln for ln in first_lines)):
            continue
        if "Khoảng thời gian video:" not in block:
            block = block.rstrip() + "\n* **Khoảng thời gian video:** Không rõ"
        events.append(block)
    return events

def extract_real_news_block(filtered_output: str) -> str:
    pattern = r"\[ĐOẠN\s+TIN\s+THẬT\s+SỰ\s+ĐÃ\s+LỌC\]\s*(.*)"
    m = re.search(pattern, filtered_output or "", flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return (filtered_output or "").strip()
    tail = m.group(1).strip()
    next_header = re.search(r"\n\s*\[[^\]]+\]\s*", tail, flags=re.IGNORECASE)
    return tail[:next_header.start()].strip() if next_header else tail

# === HF Router client (OpenAI SDK) ===
try:
    from dotenv import load_dotenv  # optional
    load_dotenv()
except Exception:
    pass

def get_hf_client() -> OpenAI:
    """
    Ưu tiên:
      1) HF_TOKEN_OVERRIDE
      2) env HF_TOKEN
      3) ~/.hf_token
    """
    token = HF_TOKEN_OVERRIDE or os.environ.get("HF_TOKEN")
    if not token:
        home = os.path.expanduser("~")
        p = os.path.join(home, ".hf_token")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                token = f.read().strip()
    if not token:
        raise RuntimeError("Thiếu HF_TOKEN. Set env hoặc HF_TOKEN_OVERRIDE hoặc ~/.hf_token")
    return OpenAI(base_url=HF_BASE_URL, api_key=token)

def hf_generate(prompt: str,
                model: Optional[str] = None,
                temperature: float = TEMPERATURE,
                top_p: float = TOP_P,
                max_tokens: int = MAX_TOKENS,
                freq_penalty: float = FREQ_PENALTY,
                pres_penalty: float = PRES_PENALTY,
                max_retries: int = MAX_RETRIES) -> str:
    client = get_hf_client()
    used_model = model or HF_MODEL
    system_guardrails = (
        "You are a disciplined Vietnamese assistant.\n"
        "- Only use information in the user message; DO NOT invent or add external knowledge.\n"
        "- Output MUST strictly follow the exact format required (no preface/suffix/commentary).\n"
        "- If no events can be extracted, output exactly one line: [NO_EVENTS]\n"
    )
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=used_model,
                messages=[
                    {"role": "system", "content": system_guardrails},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                frequency_penalty=freq_penalty,
                presence_penalty=pres_penalty,
            )
            msg = resp.choices[0].message
            content = getattr(msg, "content", None) or (msg["content"] if isinstance(msg, dict) else "")
            return (content or "").strip()
        except Exception as e:
            if attempt >= max_retries:
                raise RuntimeError(f"HF generate failed after {attempt} attempts: {e}")
            time.sleep(RETRY_SLEEP_S)

# === Core processing ===
def process_one_file(filepath: str) -> None:
    filename = os.path.basename(filepath)
    print(f"\n📄 Xử lý: {filename}")

    with open(filepath, "r", encoding="utf-8") as f:
        transcript = f.read()

    # 1) Mốc thời gian
    all_timecodes = extract_all_timecodes(transcript)
    if all_timecodes:
        print(f"⏱️  Phát hiện {len(all_timecodes)} mốc thời gian trong input.")

    # 2) Lọc giới thiệu
    prompt1 = build_filter_prompt(transcript)
    prompt1 = attach_time_hints_to_prompt_for_oss(prompt1, all_timecodes)
    out1 = hf_generate(prompt1)
    real_news = extract_real_news_block(out1) or out1
    if not real_news.strip():
        print("⚠️  Không thấy [ĐOẠN TIN THẬT SỰ ĐÃ LỌC], fallback dùng toàn bộ output bước 1.")
        real_news = out1

    # 3) Phân đoạn sự kiện (ưu tiên không bỏ sót)
    prompt2 = build_segment_prompt(real_news) + "\n" + FORMAT_CONTRACT + "\n" + SEGMENTATION_CONTRACT
    prompt2 = attach_time_hints_to_prompt_for_oss(prompt2, all_timecodes)
    out2 = hf_generate(prompt2)
    out2_fixed = enforce_video_time_field(out2)

    # 4) Rà soát & gộp (chống gộp nhầm)
    prompt3 = build_review_merge_prompt(out2_fixed) + "\n" + FORMAT_CONTRACT + "\n" + MERGE_CONTRACT
    prompt3 = attach_time_hints_to_prompt_for_oss(prompt3, all_timecodes)
    out3 = hf_generate(prompt3)
    out3_fixed = enforce_video_time_field(out3)

    # 5) Rút danh sách sự kiện cuối
    final_events = split_final_events(out3_fixed)

    # Fallback nếu 0 sự kiện: thử lấy trực tiếp từ bước 2
    if len(final_events) == 0:
        alt_events = split_final_events(out2_fixed)
        if alt_events:
            print(f"ℹ️  Parser fallback: lấy {len(alt_events)} sự kiện từ bước 2 (chưa merge).")
            final_events = alt_events
        else:
            # Lưu log trung gian để soi format
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            base = os.path.splitext(filename)[0]
            with open(os.path.join(OUTPUT_DIR, f"{base}.step1.txt"), "w", encoding="utf-8") as f:
                f.write(out1)
            with open(os.path.join(OUTPUT_DIR, f"{base}.step2.txt"), "w", encoding="utf-8") as f:
                f.write(out2_fixed)
            with open(os.path.join(OUTPUT_DIR, f"{base}.step3.txt"), "w", encoding="utf-8") as f:
                f.write(out3_fixed)
            print("📝 Đã lưu file debug step1/2/3 vì không tách được sự kiện. Kiểm tra format model xuất.")

    print(f"✅ Tổng cộng: {len(final_events)} sự kiện sau khi gộp")

    # 6) Lưu 1 file .txt duy nhất
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(filename)[0]
    save_path_txt = os.path.join(OUTPUT_DIR, f"{base}.txt")
    with open(save_path_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(final_events))
    print(f"💾 Đã lưu: {save_path_txt}")

def main():
    print("🚀 Batch pipeline (HF Router, GPT-OSS-120B) bắt đầu")
    print(f"  - TRANSCRIPTS_DIR = {TRANSCRIPTS_DIR}")
    print(f"  - OUTPUT_DIR      = {OUTPUT_DIR}")
    print(f"  - HF_MODEL        = {HF_MODEL}")
    print(f"  - HF_BASE_URL     = {HF_BASE_URL}")

    files = sorted(glob.glob(os.path.join(TRANSCRIPTS_DIR, '*.txt')))
    if not files:
        print("❌ Không tìm thấy transcript .txt nào trong thư mục cấu hình.")
        return

    for fp in files:
        try:
            process_one_file(fp)
        except Exception as e:
            print(f"⛔ Lỗi khi xử lý {os.path.basename(fp)}: {e}")

    print("\n🎉 Hoàn tất batch pipeline (HF Router, GPT-OSS-120B).")

if __name__ == "__main__":
    main()
