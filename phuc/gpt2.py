import os
import re
import time
import json
from rapidfuzz import fuzz
import google.generativeai as genai

# === CONFIG ===
TRANSCRIPTS_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/K04"
OUTPUT_DIR = "/dataset/AIC_2025/SIU_ChillOut/audio_llm/llm/K04"
API_KEY = "AIzaSyCylMw6IAs4ovcVwjGuVp6yZwh2reYOlqs"
#"AIzaSyB_isAw2iezUnoUNdWheE7o1tuRSnvKhJ4"
#"AIzaSyBky_xrt8hx12e2B1d-o7wkSZ-_vW2ReQg"
#"AIzaSyDQV4RtrKBRY7oA9aB7LZqV6rKoG1HS_yM"
#"AIzaSyDxgJ_nk9vzSdNzJ5uDh_8HdCRjiVNcyh8"
#"AIzaSyDckdSk5hJdG7TPqd92kHmYOXg4TgBFwZ4"
MODEL = "gemini-2.5-flash"

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(model_name=MODEL)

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

def build_extract_prompt(text):
    return f"""
Bạn là một phóng viên AI. Hãy đọc nội dung sau và trích xuất các **sự kiện chính**.

Với mỗi sự kiện, ghi rõ:

* **Tiêu đề sự kiện:** ...
* **Thời gian:** ...
* **Địa điểm:** ...
* **Ai làm gì:** ...
* **Ý nghĩa hoặc kết quả:** ...
* **Khoảng thời gian video:** <start_time --> end_time>

Trả lời bằng tiếng Việt, mỗi sự kiện cách nhau 1 dòng trống.

Nội dung: 
{text}
"""
def build_merge_prompt(events_text):
    return f"""
Dưới đây là danh sách các sự kiện bản tin đã trích xuất theo từng phần nhỏ. Một số sự kiện có thể bị trùng hoặc lặp lại.

Bạn cần:

1. Gộp các sự kiện trùng nhau (nếu cùng nội dung hoặc cùng chủ đề, thời gian video gần nhau dưới 30 giây).
- Mô tả có nội dung trùng lặp, mở rộng hoặc bổ sung lẫn nhau.
- Thời gian video cách nhau dưới 1 phút **hoặc** cùng nội dung khoa học/thời sự.
- Có thể viết lại tiêu đề sự kiện theo hướng tổng quát hơn để bao quát cả hai.
- Ví dụ: 
* **Tiêu đề sự kiện:** Biến đổi khí hậu ảnh hưởng đến bão ở Đông Nam Á  
* **Thời gian:** Nghiên cứu mới đây  
* **Địa điểm:** Đông Nam Á  
* **Ai làm gì:** Các nhà nghiên cứu từ Singapore và Mỹ phân tích hơn 64.000 cơn bão.  
* **Ý nghĩa hoặc kết quả:** Các cơn bão ở Đông Nam Á đang hình thành gần bờ biển hơn, mạnh lên nhanh hơn, kéo dài hơn trên đất liền do biến đổi khí hậu, đặt ra thách thức lớn trong công tác phòng chống thiên tai.  
* **Khoảng thời gian video:** 09:37.460 --> 10:11.887  

* **Tiêu đề sự kiện:** Biến đổi khí hậu tác động đến cường độ và quỹ đạo bão  
* **Thời gian:** Không được nêu rõ trong video.  
* **Địa điểm:** Vùng biển ấm trên toàn cầu.  
* **Ai làm gì:** Biến đổi khí hậu làm cho đại dương nóng lên, ảnh hưởng đến quỹ đạo của các cơn bão. Các nhà khoa học nghiên cứu tác động của biến đổi khí hậu lên các cơn bão.  
* **Ý nghĩa hoặc kết quả:** Các cơn bão mạnh hơn, mưa lớn hơn, lũ lụt nghiêm trọng hơn. Con người là tác nhân chính gây biến đổi khí hậu.  
* **Khoảng thời gian video:** 10:30.599 --> 10:45.259  
Hai sự kiện này giống nhau nên gộp lại thành một.

2. Chọn giữ lại phiên bản **sau** nếu nội dung tương tự.  
3. Viết lại tiêu đề nếu cần thiết sao cho bao quát.  
4. Không xóa hoặc gộp các sự kiện có nội dung khác biệt, ngay cả khi chúng xảy ra trong cùng khoảng thời gian, cùng địa điểm hoặc cùng thuộc lĩnh vực.

- Ví dụ:

* **Tiêu đề sự kiện:** Việt Nam dẫn đầu xuất khẩu thủy sản toàn cầu  
* **Thời gian:** 7 tháng đầu năm 2024  
* **Địa điểm:** Việt Nam  
* **Ai làm gì:** Việt Nam xuất khẩu thủy sản đạt 5,32 tỷ USD, tăng 8% so với cùng kỳ năm ngoái.  
* **Ý nghĩa hoặc kết quả:** Việt Nam đứng thứ 3 thế giới về xuất khẩu thủy sản, chiếm hơn 7% thị phần toàn cầu. Hoa Kỳ là thị trường xuất khẩu lớn nhất. Dự báo xuất khẩu thủy sản sẽ tăng mạnh trong các tháng tới.  
* **Khoảng thời gian video:** 00:17.446 --> 01:15.120

* **Tiêu đề sự kiện:** Ngành gỗ Việt Nam khởi sắc  
* **Thời gian:** 7 tháng đầu năm 2024  
* **Địa điểm:** Việt Nam  
* **Ai làm gì:** Xuất khẩu gỗ và sản phẩm gỗ đạt 8,9 tỷ USD, tăng 23,5% so với cùng kỳ năm ngoái. Doanh nghiệp nỗ lực tìm kiếm khách hàng, tăng cường sản xuất.  
* **Ý nghĩa hoặc kết quả:** Ngành gỗ vượt qua giai đoạn khó khăn, nhưng vẫn còn thiếu bền vững và đối mặt với thách thức về giá thành, nhân công và cước phí.  
* **Khoảng thời gian video:** 01:15.130 --> 02:36.124

→ Mặc dù hai sự kiện này đều lLarge Language Models for Supply Chain Optimizationiên quan đến xuất khẩu, cùng thời gian và cùng quốc gia, nhưng nội dung và chủ thể khác nhau hoàn toàn (một nói về ngành thủy sản, một nói về ngành gỗ). **Không được gộp thành một sự kiện chung** vì sẽ làm mất đi thông tin chi tiết, chuyên biệt của từng ngành.


5. Trả lại kết quả ở định dạng giống như sau, mỗi sự kiện cách nhau 1 dòng trống:

* **Tiêu đề sự kiện:** ...
* **Thời gian:** ...
* **Địa điểm:** ...
* **Ai làm gì:** ...
* **Ý nghĩa hoặc kết quả:** ...
* **Khoảng thời gian video:** <start_time --> end_time>

Dữ liệu đầu vào:
{events_text}
"""


def safe_generate(prompt, retries=3, delay=15):
    for i in range(retries):
        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"❌ Gemini error ({i+1}/{retries}): {e}")
            time.sleep(delay)
    raise RuntimeError("Gọi Gemini thất bại.")

def parse_events_blocks(text):
    """Tách mỗi sự kiện markdown thành block riêng"""
    raw_events = re.split(r"\n(?=\*\*Tiêu đề sự kiện:\*\*)", text.strip())
    return [e.strip() for e in raw_events if "**Tiêu đề sự kiện:**" in e]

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

def extract_fields_from_event(ev_text):
    def get(field):
        match = re.search(rf"\*\*{field}:\*\*\s*(.+)", ev_text)
        return match.group(1).strip() if match else None

    return {
        "title": get("Tiêu đề sự kiện"),
        "time": get("Thời gian"),
        "location": get("Địa điểm"),
        "action": get("Ai làm gì"),
        "meaning": get("Ý nghĩa hoặc kết quả"),
        "video_time": get("Khoảng thời gian video")
    }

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
        print(f"🧩 Chunk {i+1}/{len(chunks)}...")
        prompt = build_extract_prompt(chunk)
        chunk_result = safe_generate(prompt)
        events = parse_events_blocks(chunk_result)
        print(f"  → {len(events)} sự kiện")
        all_events.extend(events)

    print("🧹 Lọc trùng nội bộ...")
    unique_events = deduplicate_events(all_events)

    print("🧠 Gọi Gemini để gộp các sự kiện trùng...")
    final_text = safe_generate(build_merge_prompt("\n\n".join(unique_events)))
    final_events = parse_events_blocks(final_text)

    print(f"✅ Tổng cộng: {len(final_events)} sự kiện sau khi gộp")

    # === Lưu ra file .txt duy nhất ===
    base = os.path.splitext(filename)[0]
    save_path_txt = os.path.join(OUTPUT_DIR, f"{base}.txt")

    with open(save_path_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(final_events))

    print(f"💾 Đã lưu: {save_path_txt}")


# === MAIN ===
# === MAIN ===
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt")]

    if not files:
        print("❌ Không có file transcript nào.")
    else:
        for file in files:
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
