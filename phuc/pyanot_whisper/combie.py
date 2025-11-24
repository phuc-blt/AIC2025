# -*- coding: utf-8 -*-
import google.generativeai as genai
import os
import time
import re
from rapidfuzz import fuzz, process
from typing import List, Dict, Tuple

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# Nếu bạn dùng huggingface_hub cho phần khác thì import như dưới:
from huggingface_hub import hf_hub_download  # không dùng trực tiếp ở đây, giữ lại nếu bạn cần

# === CẤU HÌNH ===
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/transcripts"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llmt"
API_KEY = "AIzaSyCylMw6IAs4ovcVwjGuVp6yZwh2reYOlqs"
MODEL = "gemini-1.5-flash"

# Ngưỡng khớp mờ để gán khối SRT cho sự kiện
FUZZ_THRESHOLD = 68  # 65-75 là khoảng thực tế tốt; chỉnh nếu cần

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(model_name=MODEL)

# ------------------------
# Helpers: SRT time parsing/formatting
# ------------------------
TIME_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})"
)

def srt_time_to_ms(t: str) -> int:
    m = TIME_RE.fullmatch(t.strip())
    if not m:
        return 0
    h = int(m.group("h"))
    mi = int(m.group("m"))
    s = int(m.group("s"))
    ms = int(m.group("ms"))
    return ((h * 3600 + mi * 60 + s) * 1000) + ms

def ms_to_srt_time(ms: int) -> str:
    if ms < 0:
        ms = 0
    h = ms // 3600000
    r = ms % 3600000
    m = r // 60000
    r = r % 60000
    s = r // 1000
    ms_rem = r % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms_rem:03d}"

# ------------------------
# Load & parse transcripts
# ------------------------
def load_transcripts_from_dir(dir_path: str) -> List[Dict]:
    transcripts = []
    for fname in os.listdir(dir_path):
        if fname.endswith(".txt"):
            fpath = os.path.join(dir_path, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read().strip()
                if text:
                    transcripts.append({
                        "filename": fname,
                        "text": text
                    })
    return transcripts

SRT_LINE_RE = re.compile(
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2},\d{3})"
)

def parse_srt_blocks(raw_text: str) -> List[Dict]:
    """
    Parse transcript dạng SRT-like:
    00:00:05,347 --> 00:00:09,887
    Nội dung...
    [dòng trống]
    """
    lines = raw_text.splitlines()
    blocks = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()
        m = SRT_LINE_RE.match(line)
        if m:
            start_str = m.group("start")
            end_str = m.group("end")
            start_ms = srt_time_to_ms(start_str)
            end_ms = srt_time_to_ms(end_str)

            i += 1
            text_lines = []
            while i < n and not SRT_LINE_RE.match(lines[i].strip()):
                # Dừng khi gặp dòng trống trùng kiểu srt hoặc khi tới block tiếp theo
                if lines[i].strip() == "" and (i + 1 < n and not SRT_LINE_RE.match(lines[i+1].strip())):
                    # vẫn cho qua để gom text, vì dataset có thể không chuẩn block đánh số
                    pass
                text_lines.append(lines[i].strip())
                # Nếu dòng kế tiếp là timestamp -> break ở vòng while
                if i + 1 < n and SRT_LINE_RE.match(lines[i+1].strip()):
                    i += 1
                    break
                i += 1

            text = " ".join([t for t in text_lines if t])
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                blocks.append({
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "start": start_str,
                    "end": end_str,
                    "text": text
                })
        else:
            i += 1

    # Nếu không parse được block nào (ví dụ transcript không theo SRT)
    if not blocks:
        # Fallback: tạo block duy nhất bao toàn bộ text không timestamp
        # để pipeline vẫn chạy (timestamp sẽ là 00:00:00,000)
        merged = re.sub(r"\s+", " ", raw_text).strip()
        blocks = [{
            "start_ms": 0,
            "end_ms": 0,
            "start": "00:00:00,000",
            "end": "00:00:00,000",
            "text": merged
        }]
    return blocks

def blocks_to_prompt_text(blocks: List[Dict], max_length: int = 12000) -> List[str]:
    """
    Gom các block thành các đoạn (chunk) <= max_length ký tự để gửi LLM.
    Giữ timestamp trong prompt để LLM dễ nhóm sự kiện.
    """
    chunks = []
    current = ""
    for b in blocks:
        piece = f"[{b['start']} --> {b['end']}] {b['text']}\n"
        # cộng 1 chút buffer
        if len(current) + len(piece) <= max_length:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            current = piece
    if current.strip():
        chunks.append(current.strip())
    return chunks

# ------------------------
# Prompts & LLM calls
# ------------------------
def build_prompt(text_chunk: str) -> str:
    return f"""
Bạn là một phóng viên AI. Hãy đọc nội dung transcript sau (đã kèm timestamp cho từng câu) và trích xuất các **sự kiện chính**. 
Mỗi sự kiện cần bao gồm (giữ đúng tiêu đề khóa bên dưới):

- **Tiêu đề sự kiện**
- **Thời gian** (nếu có trong nội dung)
- **Địa điểm** (nếu có)
- **Ai làm gì**
- **Ý nghĩa hoặc kết quả**

⚠️ Quan trọng:
- Không cần tự ghi timestamp start/end. Hệ thống sẽ tự gắn sau.
- Viết ngắn gọn, rõ ràng, không thêm giải thích thừa.
- Mỗi sự kiện cách nhau bằng một dòng trống.

Nội dung transcript (một phần):
{text_chunk}
"""

def build_merge_prompt(events_text: str) -> str:
    return f"""
Bạn là một biên tập viên AI. Đây là danh sách các **sự kiện chính** được trích xuất từ nhiều phần của cùng một chương trình.
Có thể có sự trùng lặp hoặc diễn đạt khác nhau cho cùng một sự kiện.

Yêu cầu:
- Gộp những sự kiện trùng nhau (dựa theo **tiêu đề** và **nội dung**).
- Với nhóm sự kiện trùng nhau, hãy chọn 1 phiên bản đầy đủ và mạch lạc nhất.
- Giữ thứ tự xuất hiện như ban đầu nếu có thể.
- Giữ nguyên định dạng sau (không thêm trường mới, không bỏ trường):

**Tiêu đề sự kiện:** ...
**Thời gian:** ...
**Địa điểm:** ...
**Ai làm gì:** ...
**Ý nghĩa hoặc kết quả:** ...

Danh sách sự kiện (có thể dài):
{events_text}
"""

def safe_generate_content(prompt: str, retries: int = 5, delay: int = 30) -> str:
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            if hasattr(response, "text") and response.text:
                return response.text.strip()
            elif hasattr(response, "parts") and response.parts:
                return response.parts[0].text.strip()
            else:
                return "[Không có nội dung trả về]"
        except Exception as e:
            print(f"❌ Lỗi gọi Gemini (lần {attempt+1}): {e}")
            time.sleep(delay)
    raise Exception("❌ Gọi Gemini thất bại sau nhiều lần hoặc hết quota.")

# ------------------------
# Parse events from LLM output
# ------------------------
def parse_events(llm_text: str) -> List[str]:
    """
    Cắt các block sự kiện dựa trên mốc **Tiêu đề sự kiện:**
    (KHÔNG yêu cầu Start/End trong output của LLM)
    """
    if not llm_text or llm_text.strip() == "[Không có nội dung trả về]":
        return []

    # Chuẩn hóa đầu-cuối
    text = llm_text.strip()

    # Cắt theo pattern
    pattern = re.compile(
        r"\*\*Tiêu đề sự kiện:\*\*.+?(?=(?:\n\s*\*\*Tiêu đề sự kiện:\*\*)|\Z)",
        re.DOTALL | re.IGNORECASE
    )
    matches = pattern.findall(text)
    events = []
    for match in matches:
        block = match.strip()
        # Bỏ block quá ngắn
        if len(re.sub(r"\s+", "", block)) < 20:
            continue
        # Đảm bảo đủ các trường chính
        if "**Ai làm gì:**" in block and "**Ý nghĩa hoặc kết quả:**" in block:
            events.append(block)
    return events

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())

def deduplicate_events_by_title(events_list: List[str], similarity_threshold: int = 90) -> List[str]:
    deduped = []
    seen_titles = []

    for ev in events_list:
        title_match = re.search(r"\*\*Tiêu đề sự kiện:\*\*\s*(.+)", ev, re.IGNORECASE)
        if not title_match:
            continue
        title = normalize_text(title_match.group(1))
        found = False
        for seen_title in seen_titles:
            if fuzz.ratio(title, seen_title) >= similarity_threshold:
                found = True
                break
        if not found:
            seen_titles.append(title)
            deduped.append(ev)
    return deduped

# ------------------------
# Align events to SRT blocks (auto timestamp)
# ------------------------
def event_to_timespan(event_block: str, srt_blocks: List[Dict], threshold: int = FUZZ_THRESHOLD) -> Tuple[int, int]:
    """
    Tính khoảng thời gian (ms) cho sự kiện bằng cách khớp mờ nội dung event với text của các khối SRT.
    - Lấy min(start_ms) và max(end_ms) của những block có điểm khớp >= threshold
    - Nếu không có block nào vượt ngưỡng: chọn block có điểm cao nhất làm mốc
    """
    # Ghép nội dung sự kiện thành text khớp
    # Dùng tất cả phần sau tiêu đề để tăng khả năng match
    body = event_block
    # Loại bỏ các marker **...** để tránh noise
    body_clean = re.sub(r"\*\*[^*]+\*\*:", " ", body, flags=re.IGNORECASE)
    body_clean = re.sub(r"\s+", " ", body_clean).strip()

    if not body_clean:
        # fallback rất hiếm
        return (0, 0)

    scores = []
    for i, b in enumerate(srt_blocks):
        # Dùng token_set_ratio để bớt ảnh hưởng thứ tự
        score = fuzz.token_set_ratio(body_clean, b["text"])
        scores.append((i, score))

    # Chọn các block vượt ngưỡng
    chosen_idxs = [i for (i, sc) in scores if sc >= threshold]

    if not chosen_idxs:
        # Lấy block có score cao nhất
        best_i, best_sc = max(scores, key=lambda x: x[1]) if scores else (0, 0)
        start_ms = srt_blocks[best_i]["start_ms"]
        end_ms = srt_blocks[best_i]["end_ms"]
        return (start_ms, end_ms)

    start_ms = min(srt_blocks[i]["start_ms"] for i in chosen_idxs)
    end_ms = max(srt_blocks[i]["end_ms"] for i in chosen_idxs)
    return (start_ms, end_ms)

def attach_times_to_events(events: List[str], srt_blocks: List[Dict]) -> List[str]:
    out = []
    for ev in events:
        start_ms, end_ms = event_to_timespan(ev, srt_blocks, FUZZ_THRESHOLD)
        start_srt = ms_to_srt_time(start_ms)
        end_srt = ms_to_srt_time(end_ms)
        # Thêm 2 dòng thời gian ở CUỐI MỖI SỰ KIỆN
        ev_with_time = (
            ev.strip()
            + f"\nKhoảng thời gian video: {start_srt} --> {end_srt}"
            + f"\nStart: {start_srt} - End: {end_srt}"
        )
        out.append(ev_with_time)
    return out

# ------------------------
# IO
# ------------------------
def save_results(results: List[Dict], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for r in results:
        output_path = os.path.join(output_dir, r["filename"])
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(r["events"] + "\n")
    print(f"\n✅ Đã lưu {len(results)} kết quả tại thư mục: {output_dir}")

# ------------------------
# Main pipeline
# ------------------------
def extract_events(transcripts: List[Dict], overwrite: bool = False):
    """
    - Parse transcript dạng SRT thành các block (start/end/text).
    - Gửi LLM theo từng chunk (giữ timestamp trong prompt để giúp nhóm sự kiện).
    - Gộp + khử trùng lặp sự kiện.
    - TỰ ĐỘNG gán khoảng thời gian video (start/end) cho từng sự kiện bằng khớp mờ với SRT blocks.
    - Lưu KẾT QUẢ cuối cùng ra OUTPUT_DIR.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []
    try:
        for item in transcripts:
            out_path = os.path.join(OUTPUT_DIR, item["filename"])
            if not overwrite and os.path.exists(out_path):
                print(f"⏩ Bỏ qua {item['filename']} (đã có trong output)")
                continue

            print(f"\n📄 Đang xử lý: {item['filename']}")
            # 1) Parse SRT blocks
            srt_blocks = parse_srt_blocks(item["text"])
            # 2) Chunk cho LLM
            chunks = blocks_to_prompt_text(srt_blocks, max_length=12000)

            all_events = []
            for i, chunk in enumerate(chunks, start=1):
                prompt = build_prompt(chunk)
                try:
                    response_text = safe_generate_content(prompt)
                except Exception as e:
                    print(f"❌ Lỗi ở phần {i} ({item['filename']}): {e}")
                    if results:
                        print("💾 Lưu các kết quả trước khi thoát...")
                        save_results(results, OUTPUT_DIR)
                    raise RuntimeError("⛔ Dừng xử lý do lỗi API hoặc quota.")

                events = parse_events(response_text) or []
                print(f"  - Phần {i} có {len(events)} sự kiện")
                all_events.extend(events)

            # 3) Khử trùng lặp thô theo tiêu đề
            print("🧹 Lọc sự kiện trùng trước khi gộp lần cuối...")
            unique_events = deduplicate_events_by_title(all_events)

            # 4) Gửi LLM gộp phiên bản cuối (đảm bảo sạch trùng và định dạng chuẩn)
            print("🔄 Gửi danh sách sự kiện vào Gemini để gộp lần cuối...")
            try:
                if unique_events:
                    merge_prompt = build_merge_prompt("\n\n".join(unique_events))
                    final_events_text = safe_generate_content(merge_prompt)
                else:
                    final_events_text = "[Không phát hiện sự kiện]"
            except Exception as e:
                print(f"❌ Lỗi khi gộp sự kiện ({item['filename']}): {e}")
                if results:
                    print("💾 Lưu các kết quả trước khi thoát...")
                    save_results(results, OUTPUT_DIR)
                raise RuntimeError("⛔ Dừng xử lý do lỗi API hoặc quota.")

            # 5) Parse lại list sự kiện sau gộp
            final_events_list = parse_events(final_events_text)

            # 6) TỰ GÁN timestamp cho từng sự kiện
            if final_events_list:
                final_events_with_time = attach_times_to_events(final_events_list, srt_blocks)
                to_save = "\n\n".join(final_events_with_time)
            else:
                to_save = "[Không phát hiện sự kiện]"

            result_item = {
                "filename": item["filename"],
                "events": (to_save or "").strip()
            }
            results.append(result_item)

            # 7) Lưu ngay từng file
            save_results([result_item], OUTPUT_DIR)

    except KeyboardInterrupt:
        print("\n🛑 Bị huỷ bởi người dùng (KeyboardInterrupt).")
        if results:
            print("💾 Lưu lại các kết quả đã xử lý trước đó...")
            save_results(results, OUTPUT_DIR)
        else:
            print("⚠️ Không có gì để lưu.")
        return
    except RuntimeError:
        print("\n🛑 Dừng toàn bộ do lỗi nghiêm trọng.")
        if results:
            print("💾 Lưu lại các kết quả đã xử lý trước đó...")
            save_results(results, OUTPUT_DIR)
        else:
            print("⚠️ Không có gì để lưu.")
        return

    print(f"\n✅ Hoàn thành! Tổng số file đã trích xuất: {len(results)}")

# ------------------------
# Entry
# ------------------------
if __name__ == "__main__":
    transcripts = load_transcripts_from_dir(TRANSCRIPTS_DIR)
    if not transcripts:
        print("❌ Không tìm thấy transcript nào.")
    else:
        extract_events(transcripts)
