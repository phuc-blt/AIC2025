# introduc.py
# -*- coding: utf-8 -*-

def build_filter_prompt(text: str) -> str:
    return f"""
Bạn là một trình tiền xử lý transcript bản tin thời sự bằng tiếng Việt.
CHỈ dùng đúng nội dung được cung cấp trong phần "NỘI DUNG GỐC" bên dưới; KHÔNG suy diễn, KHÔNG thêm thông tin ngoài.

NHIỆM VỤ:
1) NHẬN DIỆN & LOẠI BỎ "ĐOẠN GIỚI THIỆU/OUTRO/RÁC" (không dùng để tách sự kiện):
   - Lời chào mở đầu, câu “Chào mừng quý vị…”, “Chương trình có những thông tin nổi bật…”.
   - Danh sách TEASER tiêu đề (đọc lướt các đầu mục) chưa đi vào nội dung chi tiết.
   - Cụm chuyển đoạn: “Trong phần sau của chương trình…”.
   - Lời kêu gọi “Hãy subscribe…”, “đăng ký kênh…”, “cảm ơn đã theo dõi…”, “hẹn gặp lại…”.
   - Nhạc hiệu, lặp lại khẩu hiệu, câu cảm thán không có dữ kiện.
   - Cuối chương trình (outro): “kết thúc chương trình… hẹn gặp lại…”.

2) GIỮ LẠI "ĐOẠN TIN THẬT SỰ" (dùng cho phân đoạn sự kiện):
   - Các đoạn có thông tin “Ai làm gì/Khi nào/Ở đâu/Kết quả/Số liệu…”.
   - Toàn bộ mốc thời gian dạng “00:04.807-->00:08.047” phải được GIỮ NGUYÊN VỊ TRÍ (không sửa, không bịa).
   - Câu trích dẫn nguyên văn (nếu có) được giữ lại.

3) ĐẦU RA:
   - In 2 khối theo đúng thứ tự sau:
     [NHẬN DIỆN]
     - Liệt kê các khoảng thời gian được xem là GIỚI THIỆU / OUTRO / RÁC (nếu phát hiện), dạng:
       + <start-->end>: <loại>  (ví dụ: + 00:04.807-->00:10.273: GIỚI THIỆU)
       + Nếu không tìm thấy bất kỳ đoạn giới thiệu/outro, ghi: (Không phát hiện)
     [ĐOẠN TIN THẬT SỰ ĐÃ LỌC]
     - Chỉ dán NGUYÊN VĂN các câu/đoạn còn lại (nội dung tin thật sự), kèm đúng các dòng mốc thời gian kế cận như trong input.
     - Không thêm tiêu đề, không viết lời dẫn mới, không tóm tắt lại.

4) QUY TẮC MỐC THỜI GIAN:
   - Chỉ sử dụng các mốc có trong input. Không tự tạo mốc mới.
   - Không xoá/cắt gọn chuỗi mốc (ví dụ đang có mili giây thì giữ nguyên).

5) NẾU KHÔNG CÓ ĐOẠN TIN THẬT SỰ:
   - In [ĐOẠN TIN THẬT SỰ ĐÃ LỌC] rồi ghi đúng 1 dòng: [NO_REAL_NEWS].

NỘI DUNG GỐC:
{text}
"""
