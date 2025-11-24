# -*- coding: utf-8 -*-
"""
Trích xuất SỰ KIỆN theo từng file transcript TV (.txt)
- Mỗi lần chỉ ĐỌC HẾT 1 FILE rồi mới trích sự kiện (không đọc-đến-đâu trích-đến-đó).
- RẤT QUAN TRỌNG: Đầu file có thể có phần GIỚI THIỆU/điểm tin (TEASER) -> PHẢI LOẠI.
- Chỉ lấy sự kiện từ BẢN TIN CHI TIẾT (DETAIL).
- Chỉ dùng nội dung có trong transcript; KHÔNG suy diễn bên ngoài.
- KHÔNG TÓM TẮT: đính kèm nguyên văn từ các block evidence.
- Bắt buộc trả JSON có "evidence_block_ids": [block_id,...]
- Gán timestamp NGUYÊN BẢN (start = block nhỏ nhất, end = block lớn nhất).
- Sau trích xuất: chạy PROMPT RÀ SOÁT (STRICT) để tránh gộp nhầm; union evidence.
- Lưu ra 1 file kết quả cho mỗi transcript, cùng tên trong OUTPUT_DIR.
"""

import os
import re
import json
import time
from typing import List, Dict, Any

import google.generativeai as genai
# from rapidfuzz import fuzz  # Giữ lại nếu bạn muốn bật dedup theo title

# =========================================================
# CẤU HÌNH
# =========================================================
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/transcripts"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llmt"

MODEL_NAME = os.getenv("GENAI_MODEL", "gemini-1.5-flash")
API_KEY = os.getenv("GENAI_API_KEY", "AIzaSyCylMw6IAs4ovcVwjGuVp6yZwh2reYOlqs")  # export GENAI_API_KEY="..."

DEBUG_PRINT_LLM = False
DEBUG_SLICE = 2000
FILE_CORPUS_MAX_LENGTH = 900_000  # bảo vệ context; tăng/giảm tùy model
INCLUDE_EVIDENCE_TEXT = True

# BẬT/TẮT dedup theo title (mặc định OFF để tránh xóa nhầm)
ENABLE_TITLE_DEDUP = False
TITLE_DUP_THRESHOLD = 90

# =========================================================
# Khởi tạo LLM
# =========================================================
def _init_llm():
    if not API_KEY:
        raise RuntimeError("❌ Thiếu GENAI_API_KEY. Hãy `export GENAI_API_KEY=...` trước.")
    genai.configure(api_key=API_KEY)
    return genai.GenerativeModel(model_name=MODEL_NAME)

MODEL = _init_llm()

# =========================================================
# Helpers: SRT parse
# =========================================================
TIME_RE = re.compile(r"^(?:(?P<h>\d{2}):)?(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{3})$")
SRT_LINE_RE = re.compile(
    r"(?P<start>(?:\d{2}:)?\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<end>(?:\d{2}:)?\d{2}:\d{2}[,.]\d{3})"
)

def srt_time_to_ms(t: str) -> int:
    m = TIME_RE.fullmatch(t.strip())
    if not m:
        return 0
    h = int(m.group("h") or 0)
    mi = int(m.group("m")); s = int(m.group("s")); ms = int(m.group("ms"))
    return ((h * 3600 + mi * 60 + s) * 1000) + ms

def parse_srt_blocks(raw_text: str) -> List[Dict[str, Any]]:
    lines = raw_text.splitlines()
    blocks = []; i = 0; n = len(lines); bid = 0
    while i < n:
        line = lines[i].strip()
        m = SRT_LINE_RE.match(line)
        if m:
            start_str_raw = m.group("start")
            end_str_raw = m.group("end")
            start_ms = srt_time_to_ms(start_str_raw)
            end_ms = srt_time_to_ms(end_str_raw)

            i += 1
            text_lines = []
            while i < n and not SRT_LINE_RE.match(lines[i].strip()):
                line_i = lines[i].strip()
                if re.fullmatch(r"(?:\d{2}:)?\d{2}:\d{2}[,.]\d{3}\s*-->\s*(?:\d{2}:)?\d{2}:\d{2}[,.]\d{3}", line_i):
                    i += 1
                    continue
                if line_i == "" and (i + 1 < n and not SRT_LINE_RE.match(lines[i+1].strip())):
                    pass
                text_lines.append(line_i)
                if i + 1 < n and SRT_LINE_RE.match(lines[i+1].strip()):
                    i += 1
                    break
                i += 1

            text = " ".join([t for t in text_lines if t])
            text = re.sub(r"\s+", " ", text).strip()

            blocks.append({
                "id": bid,
                "start_ms": start_ms, "end_ms": end_ms,
                "start": start_str_raw, "end": end_str_raw,
                "text": text
            })
            bid += 1
        else:
            i += 1

    if not blocks:
        merged = re.sub(r"\s+", " ", raw_text).strip()
        blocks = [{
            "id": 0,
            "start_ms": 0, "end_ms": 0,
            "start": "00:00:00,000", "end": "00:00:00,000",
            "text": merged
        }]
    return blocks

# =========================================================
# IO: nạp file & lưu file
# =========================================================
def load_transcripts_from_dir(dir_path: str) -> List[Dict]:
    items = []
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".txt"):
            continue
        fpath = os.path.join(dir_path, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            items.append({"filename": fname, "text": text})
    return items

def save_result_for_file(filename: str, content: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write((content or "").strip() + "\n")
    print(f"✅ Đã lưu: {out_path}")

# =========================================================
# Tạo corpus cho MỘT FILE
# =========================================================
def blocks_to_corpus_text_single(blocks: List[Dict], max_length: int = FILE_CORPUS_MAX_LENGTH) -> str:
    """
    Ghép toàn bộ block của MỘT FILE:
    [#ID {id} {start} --> {end}] {text}
    """
    lines = []
    total = 0
    for b in blocks:
        piece = f"[#ID {b['id']} {b['start']} --> {b['end']}] {b['text']}\n"
        n = len(piece)
        if total + n > max_length:
            break
        lines.append(piece); total += n
    return "".join(lines).strip()

# =========================================================
# PROMPT TRÍCH XUẤT (đọc hết 1 file; NHẤN MẠNH LOẠI TEASER)
# =========================================================
def build_prompt_single_file(corpus_text: str) -> str:
    return f"""
Bạn là biên tập viên AI xử lý transcript truyền hình (MỘT FILE). Hãy ĐỌC HẾT TOÀN BỘ FILE trước khi trích xuất.

BỐ CỤC THƯỜNG GẶP CỦA FILE:
- PHẦN GIỚI THIỆU/ĐIỂM TIN (TEASER) ở đầu: liệt kê, nhá hàng, câu ngắn, nhiều đầu mục, thiếu diễn biến/kết quả cụ thể.
- SAU ĐÓ mới là CÁC BẢN TIN CHI TIẾT (DETAIL): có diễn biến/đối tượng/thiệt hại/kết quả, thông tin rõ ràng.

MỤC TIÊU:
- TUYỆT ĐỐI **LOẠI TEASER**. CHỈ trích xuất sự kiện từ **BẢN TIN CHI TIẾT**.
- Chỉ bắt đầu liệt kê sự kiện SAU KHI đã đọc xong **toàn bộ file** (không đọc-đến-đâu trích-đến-đó).
- Chỉ sử dụng **nội dung có trong file**; KHÔNG suy diễn/ngoại suy từ bên ngoài.
- **KHÔNG TÓM TẮT** nội dung gốc: với mỗi sự kiện, trường `who_did_what` và `impact` phải giữ **câu chữ đầy đủ** lấy từ transcript chi tiết (có thể ghép từ nhiều block evidence).

NHẬN DIỆN & LOẠI TEASER (BẮT BUỘC):
- Vị trí thường **đầu file**; ngôn ngữ liệt kê (“trong chương trình hôm nay…”, “tiếp theo…”, “điểm tin…”).
- Không kèm mốc kết quả thiệt hại, không có diễn biến chi tiết.
- **MỌI BLOCK TEASER KHÔNG ĐƯỢC** dùng làm evidence.

CHỐNG TRÙNG TRONG TOÀN BỘ FILE:
- Xem là **cùng một sự kiện** nếu thỏa ≥2 tiêu chí: (A) địa điểm trùng/bao-hàm; (B) thời gian trùng/gần; (C) hành vi/đối tượng/nạn nhân/nội dung cốt lõi trùng; (D) evidence chồng lấn ≥50%.
- Giữ **bản CHI TIẾT NHẤT**; bỏ bản tổng quát/nhắc lại nếu không thêm thông tin.
- Phân biệt **hiện tượng/sự cố** với **biện pháp/cuộc họp/đề án**:
  - Nếu **độc lập rõ ràng** (loại thông tin khác hẳn, evidence khác) → GIỮ RIÊNG.
  - Nếu chỉ nhắc lại/không bổ sung → GỘP.

ĐỊNH DẠNG ĐẦU VÀO:
- Bạn sẽ nhận văn bản gồm nhiều dòng:
  [#ID {{block_id}} {{start}} --> {{end}}] {{text}}

BẮT BUỘC VỀ EVIDENCE:
- Mỗi sự kiện PHẢI có "evidence_block_ids": mảng số nguyên (ID các block thuộc **BẢN TIN CHI TIẾT**).
- Nếu sự kiện kéo dài nhiều câu → nên chọn ≥2 block; nếu rất ngắn → có thể 1 block.

ĐẦU RA (CHỈ JSON THUẦN – KHÔNG markdown/không giải thích/không ```):
Trả về một **MẢNG** các đối tượng, mỗi đối tượng có **CHÍNH XÁC** các khóa:
  "title": chuỗi (cụ thể, phản ánh đúng 1 sự kiện)
  "time_info": chuỗi (không có thì "")
  "location": chuỗi (không có thì "")
  "who_did_what": chuỗi (giữ nguyên câu chữ chi tiết từ transcript)
  "impact": chuỗi (giữ nguyên câu chữ chi tiết từ transcript; nếu không có thì "")
  "evidence_block_ids": mảng số nguyên (ID block từ **BẢN TIN CHI TIẾT**)
YÊU CẦU:
- Không thêm/bớt khóa.
- Không để null.
- Nếu không có sự kiện hợp lệ → [].

TRANSCRIPT (toàn bộ của MỘT FILE, đã gắn ID):
{corpus_text}
""".strip()

# =========================================================
# PROMPT RÀ SOÁT/HỢP NHẤT (STRICT) — tránh gộp nhầm sự kiện khác nhau
# =========================================================
def build_review_prompt_strict(events_json_text: str) -> str:
    return f"""
Bạn là biên tập viên AI. Nhiệm vụ: RÀ SOÁT các sự kiện đã trích từ **MỘT FILE** transcript TV để **loại trùng**, **chỉ gộp khi chắc chắn cùng một sự kiện**.

ĐẦU VÀO: MỘT MẢNG JSON sự kiện. Mỗi phần tử có:
- "title", "time_info", "location", "who_did_what", "impact", "evidence_block_ids"

NGUYÊN TẮC CHUNG:
- **ƯU TIÊN AN TOÀN**: Khi **không chắc chắn**, **GIỮ RIÊNG** (không gộp).
- CHỈ gộp khi đạt điều kiện chặt chẽ dưới đây. Nếu không đạt → giữ riêng.

ĐIỀU KIỆN GỘP (yêu cầu **mạnh**):
- Đạt **ít nhất 3 trong 4** tiêu chí sau:
  (A) Địa điểm trùng/bao-hàm (vd: “TP.HCM” ~ “Q.5, TP.HCM”; “ĐBSCL” ~ “Cần Thơ/Đồng Tháp” cùng bối cảnh địa lý **và** nội dung).
  (B) Thời gian trùng/gần (cùng ngày hoặc cùng mốc trong bản tin).
  (C) Hành vi/đối tượng/nạn nhân hoặc nội dung cốt lõi **trùng/đồng nhất** (vd: cùng “va chạm 5 xe máy”, cùng “vụ án mạng karaoke Tháp Mười”…).
  (D) Bằng chứng chồng lấn: giao nhau **≥50%** `evidence_block_ids`.
- Nếu **chỉ đạt 2/4**, vẫn có thể gộp **nhưng bắt buộc** phải thỏa **một trong hai**:
  - Có **evidence overlap ≥50%**; **hoặc**
  - Có **thực thể chính trùng khớp** rõ rệt (tên người/vụ án/địa danh cụ thể xuất hiện giống nhau trong `who_did_what`/`impact`).

QUY TẮC KHÔNG GỘP (giữ riêng):
- Khác **loại thông tin**: “hiện tượng/tổng quan” **≠** “biện pháp/cuộc họp/đề án”; “vụ việc cụ thể” **≠** “thông báo/khuyến cáo”.
- Khác **đơn vị địa lý** mà **không bao-hàm** (vd: Cần Thơ **≠** Đồng Tháp).
- Thời gian **xa nhau** (không cùng ngày/mốc) **và** không overlap evidence.
- `who_did_what`/`impact` mô tả **khác nội dung cốt lõi** (vd: “tai nạn 5 xe máy” **≠** “ngập quốc lộ 20”).
- Khi **nghi ngờ** sau cùng → **KHÔNG gộp**.

CÁCH HỢP NHẤT (khi đủ điều kiện):
- "title": rõ ràng, cụ thể (không mơ hồ/trùng ý với mục khác).
- "who_did_what", "impact": **chọn phiên bản DÀI/ĐẦY ĐỦ HƠN** từ ĐẦU VÀO (GIỮ NGUYÊN câu chữ; KHÔNG tóm tắt, KHÔNG bịa thêm).
- "time_info", "location": chọn cụ thể hơn; nếu bổ trợ → ghép bằng "; ".
- "evidence_block_ids": HỢP (union), bỏ trùng, sắp **tăng dần**.

ĐẦU RA (JSON THUẦN – KHÔNG markdown/không giải thích/không ```):
- Trả về **MẢNG** đối tượng với **chính xác** các khóa:
  "title", "time_info", "location", "who_did_what", "impact", "evidence_block_ids"
- Không thêm khóa khác; không null. Khi không còn sự kiện hợp lệ → [].

DỮ LIỆU SỰ KIỆN (JSON):
{events_json_text}
""".strip()

# =========================================================
# LLM I/O
# =========================================================
def safe_generate_content(prompt: str, retries: int = 5, delay: int = 30) -> str:
    for attempt in range(retries):
        try:
            response = MODEL.generate_content(prompt)
            text = ""
            if hasattr(response, "text") and response.text:
                text = response.text.strip()
            elif hasattr(response, "parts") and response.parts:
                text = (response.parts[0].text or "").strip()
            if DEBUG_PRINT_LLM:
                print(f"\n[LLM response slice {attempt+1}]:\n{text[:DEBUG_SLICE]}\n")
            return text if text else "[]"
        except Exception as e:
            print(f"❌ Lỗi gọi Gemini (lần {attempt+1}): {e}")
            time.sleep(delay)
    raise Exception("❌ Gọi Gemini thất bại sau nhiều lần hoặc hết quota.")

# =========================================================
# Parse JSON sự kiện (kiểu evidence_block_ids)
# =========================================================
def _strip_markdown_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _relax_json(s: str) -> str:
    s = s.strip()
    s = _strip_markdown_fences(s)
    if "[" in s and "]" in s:
        s = s[s.find("["): s.rfind("]") + 1]
    s = re.sub(r",\s*]", "]", s); s = re.sub(r",\s*}", "}", s)
    return s.strip()

def parse_events_single_file(llm_text: str) -> List[Dict]:
    raw = _relax_json(llm_text)
    try:
        data = json.loads(raw)
    except Exception:
        return []
    out = []
    if not isinstance(data, list):
        return out
    for ev in data:
        if not isinstance(ev, dict): 
            continue
        title = str(ev.get("title","")).strip()
        who = str(ev.get("who_did_what","")).strip()
        impact = str(ev.get("impact","")).strip()
        time_info = str(ev.get("time_info","")).strip()
        location = str(ev.get("location","")).strip()
        evidence_ids = []
        for x in ev.get("evidence_block_ids", []):
            try:
                xi = int(str(x).strip()); evidence_ids.append(xi)
            except Exception:
                continue
        # BẮT BUỘC phải có evidence để chắc chắn là bản tin chi tiết
        if title and (who or impact) and evidence_ids:
            out.append({
                "title": title,
                "time_info": time_info,
                "location": location,
                "who_did_what": who,
                "impact": impact,
                "evidence_block_ids": sorted(set(evidence_ids))
            })
    return out

# =========================================================
# Rà soát/hợp nhất bằng LLM (STRICT) sau trích trong 1 file
# =========================================================
def review_and_merge_events_strict(events: List[Dict]) -> List[Dict]:
    if not events:
        return []
    try:
        payload = json.dumps(events, ensure_ascii=False)
        prompt = build_review_prompt_strict(payload)
        llm_text = safe_generate_content(prompt)
        merged = parse_events_single_file(llm_text)
        # Nếu LLM trả rỗng ngoài ý muốn, fallback giữ nguyên
        return merged if merged is not None and len(merged) > 0 else events
    except Exception:
        return events

# =========================================================
# (TÙY CHỌN) Chống trùng theo title — OFF mặc định
# =========================================================
def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())

def deduplicate_events_by_title(events: List[Dict], thr: int = TITLE_DUP_THRESHOLD) -> List[Dict]:
    try:
        from rapidfuzz import fuzz
    except Exception:
        return events
    keep, seen = [], []
    for ev in events:
        t = normalize_text(ev.get("title",""))
        if not t:
            keep.append(ev); continue
        if any(fuzz.ratio(t, s) >= thr for s in seen):
            continue
        seen.append(t); keep.append(ev)
    return keep

# =========================================================
# Gắn timestamp NGUYÊN BẢN + đính kèm NGUYÊN VĂN (không tóm tắt)
# =========================================================
def attach_times_to_events(events: List[Dict], srt_blocks: List[Dict]) -> List[str]:
    id2block = {b["id"]: b for b in srt_blocks}
    out_blocks = []
    for ev in events:
        ids = [i for i in (ev.get("evidence_block_ids") or []) if i in id2block]
        if ids:
            min_id = min(ids); max_id = max(ids)
            start_str = id2block[min_id]["start"]
            end_str   = id2block[max_id]["end"]
        else:
            start_str = "00:00:00,000"; end_str = "00:00:00,000"

        evidence_text = ""
        if INCLUDE_EVIDENCE_TEXT and ids:
            parts = []
            for i in sorted(ids):
                txt = (id2block[i].get("text") or "").strip()
                if txt:
                    parts.append(txt)
            if parts:
                evidence_text = re.sub(r"\s+", " ", " ".join(parts)).strip()

        lines = [
            f"**Tiêu đề sự kiện:** {ev.get('title','')}",
            f"**Thời gian:** {ev.get('time_info','')}",
            f"**Địa điểm:** {ev.get('location','')}",
            f"**Ai làm gì:** {ev.get('who_did_what','')}",
            f"**Ý nghĩa hoặc kết quả:** {ev.get('impact','')}",
        ]
        if INCLUDE_EVIDENCE_TEXT and evidence_text:
            lines.append(f"**Nội dung gốc (theo transcript):** {evidence_text}")
        lines.append(f"{start_str.replace(' ', '')}-->{end_str.replace(' ', '')}")

        out_blocks.append("\n".join(lines).strip())
    return out_blocks

# =========================================================
# Xử lý MỘT FILE (đọc hết file rồi mới trích)
# =========================================================
def process_one_file(item: Dict[str, str]):
    fname = item["filename"]; raw_text = item["text"]
    print(f"\n📄 Đang xử lý file: {fname}")

    # 1) Parse toàn bộ file thành block
    srt_blocks = parse_srt_blocks(raw_text)

    # 2) Ghép corpus toàn bộ file
    corpus_text = blocks_to_corpus_text_single(srt_blocks, max_length=FILE_CORPUS_MAX_LENGTH)

    # 3) Gọi LLM (đọc hết file; LOẠI TEASER; CHỈ lấy DETAIL)
    prompt = build_prompt_single_file(corpus_text)
    llm_text = safe_generate_content(prompt)

    # 4) Parse JSON kết quả
    events = parse_events_single_file(llm_text)

    # 5) Rà soát & hợp nhất (STRICT) — tránh gộp nhầm
    before = len(events)
    events = review_and_merge_events_strict(events)
    after_review = len(events)
    print(f"🔎 Rà soát/hợp nhất (STRICT): {before} → {after_review}")

    # 6) (TÙY CHỌN) Chống trùng theo title (OFF mặc định)
    if ENABLE_TITLE_DEDUP:
        after_before = len(events)
        events = deduplicate_events_by_title(events, TITLE_DUP_THRESHOLD)
        after_dedup = len(events)
        if after_dedup != after_before:
            print(f"🧹 Dedup theo title: {after_before} → {after_dedup}")

    # 7) Gắn timestamp + nguyên văn evidence
    final_blocks = attach_times_to_events(events, srt_blocks)
    if not final_blocks:
        final_blocks = ["[Không phát hiện sự kiện]"]

    # 8) Lưu ra file cùng tên
    save_result_for_file(fname, "\n\n".join(final_blocks))

# =========================================================
# Entry point: duyệt từng file, xử lý độc lập
# =========================================================
def main_per_file():
    items = load_transcripts_from_dir(TRANSCRIPTS_DIR)
    if not items:
        print("❌ Không tìm thấy transcript nào.")
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for item in items:
        process_one_file(item)
    print("\n🎉 Hoàn tất tất cả file.")

if __name__ == "__main__":
    main_per_file()
