import google.generativeai as genai
import os
import time
import re
from rapidfuzz import fuzz
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import hf_hub_download

# === CẤU HÌNH ===
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/transcripts"  # thư mục input chứa nhiều .txt
OUTPUT_DIR      = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llmt"     
API_KEY = "AIzaSyCylMw6IAs4ovcVwjGuVp6yZwh2reYOlqs"
#AIzaSyDxgJ_nk9vzSdNzJ5uDh_8HdCRjiVNcyh8

MODEL = "gemini-1.5-flash"

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(model_name=MODEL)

def load_transcripts_from_dir(dir_path):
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

def chunk_text(text, max_length=12000):
    sentences = text.split(". ")
    chunks = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) < max_length:
            current += sent + ". "
        else:
            chunks.append(current.strip())
            current = sent + ". "
    if current:
        chunks.append(current.strip())
    return chunks

def build_prompt(text):
    return f"""
Bạn là một phóng viên AI. Hãy đọc nội dung sau và trích xuất các **sự kiện chính**. Mỗi sự kiện cần bao gồm:

- **Tiêu đề sự kiện**
- **Thời gian** (nếu có)
- **Địa điểm** (nếu có)
- **Ai làm gì**
- **Ý nghĩa hoặc kết quả**
- **Khoảng thời gian bắt đầu và kết thúc từng sự kiện**
Trả lời bằng tiếng Việt, phân chia từng sự kiện một cách rõ ràng.

Nội dung: 
{text}
"""

def build_merge_prompt(events_text):
    return f"""
Bạn là một biên tập viên AI. Tôi đã trích xuất danh sách các **sự kiện chính** từ một văn bản dài, nhưng có thể có những sự kiện bị trùng lặp do xử lý từng phần nhỏ.

Hãy:
- Soát lại toàn bộ danh sách sự kiện bên dưới
- Gộp những sự kiện trùng nhau (dựa vào **tiêu đề** và **nội dung tương tự**)
- Giữ lại 1 phiên bản đầy đủ và chính xác nhất cho mỗi sự kiện
- Giữ nguyên thứ tự xuất hiện như ban đầu nếu có thể
- Trả lại danh sách sự kiện cuối cùng, mỗi sự kiện giữ nguyên định dạng:

Đây là danh sách sự kiện: 
{events_text}
"""

def safe_generate_content(prompt, retries=5, delay=30):
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            if hasattr(response, "text"):
                return response.text.strip()
            elif hasattr(response, "parts") and response.parts:
                return response.parts[0].text.strip()
            else:
                return "[Không có nội dung trả về]"
        except Exception as e:
            print(f"❌ Lỗi gọi Gemini (lần {attempt+1}): {e}")
            time.sleep(delay)
    raise Exception("❌ Gọi Gemini thất bại sau nhiều lần hoặc hết quota.")

def parse_events(text):
    pattern = re.compile(
        r"\*\*Tiêu đề sự kiện:\*\*.+?(?=\n\*\*Tiêu đề sự kiện|\Z)",
        re.DOTALL
    )
    matches = pattern.findall(text)
    events = []
    seen_titles = set()

    for match in matches:
        title_match = re.search(r"\*\*Tiêu đề sự kiện:\*\*\s*(.+)", match)
        if title_match:
            title = title_match.group(1).strip().lower()
            if title and title not in seen_titles:
                events.append(match.strip())
                seen_titles.add(title)
    return events

def normalize_text(text):
    return re.sub(r"\s+", " ", text.lower().strip())

def merge_events(event1, event2):
    return event1 if len(event1) >= len(event2) else event2

def deduplicate_events_by_title(events_list, similarity_threshold=90):
    """
    Lọc sự kiện trùng nhau (dựa trên tiêu đề) và giữ sự kiện đầu tiên xuất hiện.
    """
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

def save_results(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for r in results:
        output_path = os.path.join(output_dir, r["filename"])
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(r["events"] + "\n")
    print(f"\n✅ Đã lưu {len(results)} kết quả tại thư mục: {output_dir}")

def extract_events(transcripts, overwrite: bool = False):
    """
    Xử lý danh sách transcript để trích xuất sự kiện.
    - Skip file nếu OUTPUT_DIR đã có file kết quả tương ứng (trừ khi overwrite=True).
    - Lưu từng kết quả ngay sau khi xử lý xong 1 file để tránh mất dữ liệu.
    - Tự lưu các kết quả đã xử lý nếu gặp lỗi nghiêm trọng hoặc bị KeyboardInterrupt.

    Args:
        transcripts (list[dict]): Mỗi phần tử có keys: {"filename", "text"}
        overwrite (bool): Nếu True sẽ xử lý lại cả các file đã có trong OUTPUT_DIR.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []
    try:
        for item in transcripts:
            out_path = os.path.join(OUTPUT_DIR, item["filename"])

            # ⚡ Bỏ qua nếu đã có file kết quả & không overwrite
            if not overwrite and os.path.exists(out_path):
                print(f"⏩ Bỏ qua {item['filename']} (đã có trong output)")
                continue

            print(f"\n📄 Đang xử lý: {item['filename']}")
            chunks = chunk_text(item["text"])
            all_events = []

            for i, chunk in enumerate(chunks, start=1):
                prompt = build_prompt(chunk)
                try:
                    response_text = safe_generate_content(prompt)
                except Exception as e:
                    print(f"❌ Lỗi ở phần {i} ({item['filename']}): {e}")
                    # Lưu các kết quả đã có trước khi dừng
                    if results:
                        print("💾 Lưu các kết quả trước khi thoát...")
                        save_results(results, OUTPUT_DIR)
                    raise RuntimeError("⛔ Dừng xử lý do lỗi API hoặc quota.")

                events = parse_events(response_text) or []
                print(f"  - Phần {i} có {len(events)} sự kiện")
                all_events.extend(events)

            print("🧹 Lọc sự kiện trùng trước khi gửi Gemini để gộp lần cuối...")
            unique_events = deduplicate_events_by_title(all_events)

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

            result_item = {
                "filename": item["filename"],
                "events": (final_events_text or "").strip()
            }
            results.append(result_item)

            # ⬅️ Lưu từng kết quả ngay sau khi xử lý xong 1 file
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

if __name__ == "__main__":
    transcripts = load_transcripts_from_dir(TRANSCRIPTS_DIR)
    if not transcripts:
        print("❌ Không tìm thấy transcript nào.")
    else:
        extract_events(transcripts)
