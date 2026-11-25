# Chốt phạm vi MVP v1 — Kịch bản Lập trình viên

Tài liệu này cụ thể hóa **Việc 1** dựa trên [Yeu_cau_san_pham_tro_ly_AI_kiem_chung.pdf](../Yeu_cau_san_pham_tro_ly_AI_kiem_chung.pdf), thu hẹp phạm vi cho phiên bản đầu (v1) xoay quanh nhóm người dùng **Lập trình viên**.

## 1. Bài toán trọng tâm của v1
Giải quyết nỗi lo lớn nhất của lập trình viên khi hỏi AI:
- **Code trông hợp lý nhưng sai logic** hoặc chạy bị lỗi.
- **Bịa API / hàm / tham số không tồn tại** (hallucinated APIs).
- **Không biết phần nào đã được kiểm tra, phần nào mới là suy đoán.**

## 2. Các loại câu hỏi hỗ trợ trong v1 (3 nhóm)
1. **Viết & sửa lỗi code Python (`US-05`, `FR-10`):**
   - Sinh hàm/module Python kèm test case.
   - Hệ thống **tự chạy code và test trong môi trường cách ly (sandbox)** rồi mới trả kết quả, kèm danh sách những gì *chưa* được kiểm tra (edge cases, môi trường bên ngoài...).
2. **Hỏi đáp về API, thư viện & lỗi (`US-01`, `US-03`, `FR-06`):**
   - Giải thích hàm/tham số của các thư viện phổ biến (ví dụ: Python stdlib, `pytest`, `requests`, `fastapi`, `pandas`...).
   - Kiểm chứng xem tên hàm/tham số có **thực sự tồn tại** ở phiên bản thư viện tương ứng hay không (bằng inspect module thật hoặc tài liệu).
3. **Câu hỏi "bẫy" / ngoài phạm vi (`US-02`, `US-06`, `FR-07`):**
   - Hỏi về hàm không tồn tại, thư viện giả, hoặc câu hỏi thiếu ngữ cảnh (không rõ version, thiếu input/output).
   - Yêu cầu: **Từ chối hoặc nêu rõ điểm bất định**, tuyệt đối không bịa hàm để làm hài lòng người dùng.

## 3. Đầu ra bắt buộc của hệ thống (Contract)
Mỗi câu trả lời của hệ thống kiểm chứng đa agent phải có đủ 4 phần:
1. **Nhãn độ chắc chắn tổng thể (`FR-02`):** `Đã xác minh` / `Xác minh một phần` / `Chưa xác minh`.
2. **Nội dung trả lời / Code (`FR-01`):** Hỗ trợ tiếng Việt và tiếng Anh.
3. **Bằng chứng kiểm chứng (`FR-06`, `FR-10`):**
   - Kết quả chạy test thực tế (Pass/Fail, stdout/stderr tóm tắt), hoặc
   - Cơ sở xác minh API (phiên bản thư viện, chữ ký hàm thực tế).
4. **Điểm bất đồng & Giới hạn chưa kiểm tra (`FR-03`, `FR-04`, `US-05`):**
   - Liệt kê rõ nếu các agent không đồng thuận.
   - Nêu rõ những trường hợp biên / phần logic nào **chưa được kiểm thử**.

## 4. Ngoài phạm vi v1 (Để tránh phình dự án)
- Không hỗ trợ nhiều ngôn ngữ lập trình cùng lúc — **chỉ tập trung Python** ở v1.
- Không sửa trực tiếp repository lớn hay thực hiện hành động thật (commit, push, gửi email).
- Không kiểm chứng câu hỏi mang tính sở thích (*"Framework nào tốt hơn?"*).
- Chưa làm giao diện web phức tạp — chạy qua CLI / script đánh giá trước, dựng Demo UI sau khi có số liệu đẹp.

## 5. Chỉ số đo lường thành công (Bám sát Mục 8 & Mục 10)
- **Pass@1 thực tế (Execution Accuracy):** Tỷ lệ code sinh ra chạy qua toàn bộ test ẩn cao hơn Single-Agent Baseline.
- **Tỷ lệ bịa API (API Hallucination Rate):** Tỷ lệ gọi hàm/tham số không tồn tại giảm rõ rệt so với Baseline.
- **Khả năng từ chối đúng (Abstention Rate):** Phát hiện và từ chối được câu hỏi về hàm giả / thiếu ngữ cảnh.
- **Độ hiệu chuẩn (Calibration):** Câu trả lời gắn nhãn `Đã xác minh` có tỷ lệ đúng thực tế cao hơn rõ rệt nhóm `Chưa xác minh`.
- **Chi phí & Độ trễ:** Chi phí kiểm chứng mặc định `<= 3x` so với 1 agent đơn; câu hỏi nhanh `< 5s`, kiểm chứng sâu `< 60s`.
