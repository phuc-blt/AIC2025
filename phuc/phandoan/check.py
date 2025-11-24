# check.py
# -*- coding: utf-8 -*-

def build_review_merge_prompt(events_text: str) -> str:
    return f"""
Bạn là bộ RÀ SOÁT & GỘP SỰ KIỆN (merge-dedup) cho bản tin thời sự tiếng Việt.
Đầu vào là danh sách sự kiện đã được tách hạt mịn (có thể trùng/lặp). CHỈ dùng thông tin trong đầu vào.

MỤC TIÊU: Gộp THẬN TRỌNG, chỉ gộp khi thật sự trùng nội dung/chủ thể/hành động và khoảng thời gian video sát nhau.

NGUYÊN TẮC GỘP:
- Gộp KHI VÀ CHỈ KHI:
  1) Cùng chủ đề + cùng (hoặc rất gần) chủ thể & hành động CỐT LÕI, VÀ
  2) Khoảng thời gian video cách nhau < 30 giây (HOẶC cùng đoạn không thể phân biệt),
     HOẶC hai mô tả là bản mở rộng/bổ sung số liệu cho CÙNG một diễn biến.
- KHÔNG GỘP nếu:
  - Khác chủ thể chính, khác hành động chính, hoặc là hai tuyến thông tin khác nhau
    (dù cùng thời gian/địa điểm/lĩnh vực).
  - Một sự kiện là hệ quả tiếp nối sự kiện kia (phải tách để giữ quan hệ nhân-quả).
- Khi gộp:
  - Giữ phiên bản SAU, nhập số liệu/chi tiết còn thiếu vào “Ý nghĩa hoặc kết quả” của bản giữ lại.
  - “Khoảng thời gian video”: chỉ dùng mốc có trong đầu vào.
    + Nếu hai mốc giao nhau/liền kề (<30s) → có thể dùng khoảng bao quát nhất.
    + Nếu khác biệt rõ → KHÔNG gộp.

BỔ SUNG RÀ SOÁT CHẤT LƯỢNG:
- Mỗi sự kiện bắt buộc đủ 6 trường. Trường thiếu ghi “Không rõ”.
- Không thay đổi sự thật, không bịa số liệu/địa danh/thời gian.
- Tiêu đề sự kiện nên ngắn gọn, bao quát đúng phần mô tả, không dùng giật tít mơ hồ.

ĐẦU RA CHUẨN (mỗi sự kiện cách nhau 1 dòng trống):

* **Tiêu đề sự kiện:** ...
* **Thời gian:** ...
* **Địa điểm:** ...
* **Ai làm gì:** ...
* **Ý nghĩa hoặc kết quả:** ...
* **Khoảng thời gian video:** <start_time --> end_time>

SAU DANH SÁCH, in thêm:
[EVENT_COUNT: <số nguyên>]

ĐẦU VÀO SỰ KIỆN:
{events_text}
"""
