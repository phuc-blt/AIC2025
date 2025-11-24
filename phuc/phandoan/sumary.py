# sumary.py
# -*- coding: utf-8 -*-

def build_segment_prompt(real_news_text: str) -> str:
    return f"""
Bạn là công cụ PHÂN ĐOẠN SỰ KIỆN cho bản tin thời sự tiếng Việt.
CHỈ dùng chính xác dữ liệu trong "ĐẦU VÀO". Không suy diễn, không thêm thông tin ngoài.

MỤC TIÊU: ƯU TIÊN KHÔNG BỎ SÓT (RECALL > PRECISION).
Tách tối đa các sự kiện "hạt nhân" (atomic). Việc gộp trùng sẽ làm ở bước sau.

QUY TRẮC TÁCH SỰ KIỆN:
1) Duyệt tuần tự theo văn bản. Một câu/đoạn có >= 2 hành động độc lập → tách thành >= 2 sự kiện.
   - Dấu hiệu: có “và/đồng thời/cũng…”, nhiều động từ chính, nhiều chủ thể khác nhau, liệt kê địa phương/cơ quan.
2) Cứ hễ có cấu trúc [Chủ thể + Hành động] + (ít nhất một trong: thời gian/địa điểm/số liệu/kết quả/biện pháp) → tạo 1 sự kiện.
3) Danh sách liệt kê (địa phương, doanh nghiệp, biện pháp, tai nạn ở nhiều nơi...) → mỗi mục là 1 sự kiện riêng nếu có hành động/kết quả riêng.
4) Khi phân vân: tách riêng, không gộp. (Bước sau sẽ xử lý trùng lặp.)
5) Không giới hạn số lượng sự kiện.

QUY TẮC MỐC THỜI GIAN VIDEO:
- Chỉ dùng mốc có trong văn bản đầu vào (ví dụ “00:31.739-->00:37.419”).
- Gán mốc cho sự kiện theo nguyên tắc gần nhất/hợp lý nhất:
  a) Nếu câu/đoạn ngay trước hoặc cùng dòng có mốc “A-->B” → dùng làm “<A --> B>”.
  b) Nếu chỉ thấy một mốc đơn lẻ ở lân cận → dùng làm cả start và end (A = B) hoặc ghi “Không rõ” nếu không chắc chắn.
  c) Nếu không xác định được: ghi “Không rõ”.
- KHÔNG được sáng tạo thêm mốc thời gian mới.

ĐẦU RA PHẢI THEO KHUNG CHUẨN, mỗi sự kiện cách nhau 1 dòng trống:

* **Tiêu đề sự kiện:** <ngắn gọn, cụ thể, bám đúng nội dung>
* **Thời gian:** <thời điểm theo transcript, ví dụ “Chiều 31/7”, hoặc “Không rõ”>
* **Địa điểm:** <địa danh cụ thể nếu có, hoặc “Không rõ”>
* **Ai làm gì:** <chủ thể + hành động cốt lõi, nêu số liệu/quyết định nếu có>
* **Ý nghĩa hoặc kết quả:** <tác động/kết quả/gợi ý chính sách nếu có, hoặc “Không rõ”>
* **Khoảng thời gian video:** <start_time --> end_time>

YÊU CẦU KỶ LUẬT:
- Không thêm/bịa nguồn, số liệu, địa danh.
- Không chèn lời dẫn, không bình luận.
- Nếu không trích được bất kỳ sự kiện nào, in đúng 1 dòng: [NO_EVENTS]

ĐẦU VÀO:
{real_news_text}
"""
