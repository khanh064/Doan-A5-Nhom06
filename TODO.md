# TODO — Danh sách cần sửa trước khi nộp & bảo vệ (Đề tài A5 — Nhóm 06)

- **Hạn nộp:** `23:59` Chủ nhật **27/12/2026**
- **Bảo vệ:** `08:00` sáng thứ Năm **31/12/2026** (mở sẵn `Nhom06_DoAn.ipynb` chạy live)
- **Lưu ý:** Không sửa thêm `report/du_doan.md` nữa. Trước commit cuối cùng nộp bài, nhớ **xoá tệp `TODO.md` này** (hoặc bỏ ra khỏi bản nộp) để kho mã nguồn sạch sẽ.

---

## Ưu tiên 1 — Lỗi kỹ thuật, phương pháp đo & số liệu (T1, T2, T3, T4)

- [ ] **Vẽ lại Hình 1 (`[Kết quả chính]`, `results/sai_so_theo_N.png`) theo trung vị 10 hạt giống (T3):**
  - Sửa `src/plotting.py` (`err_plot` / `generate_all`) để vẽ trung vị 10 hạt giống (kèm khoảng tin cậy Bootstrap) từ `results/khoang_tin_cay.csv` thay vì vẽ 1 hạt giống `seed=61` bị nhiễu mạnh (khiến `naive_bf16` tại $N=576$ tụt xuống dưới `kahan_fp16` và `naive_fp16`).
  - Cập nhật lại chú thích Hình 1 và phần dẫn nhập Mục 3.1 trong `report/bao_cao.tex` và `report/slide.tex`.

- [ ] **Sửa cách tính số liệu Bảng 5 — Ưu điểm và nhược điểm (`report/bao_cao.tex`, T2):**
  - Bỏ các con số "sai số trung bình" (`41,23%`, `0,575%`, `10,56%`, `8,45%`) vì đang gộp trung bình cộng lẫn 3 nhóm bài toán khác bản chất (`layer` + `large` + `adversarial`) và âm thầm loại bỏ `inf` ở `tran_fp16`.
  - Thay bằng các con số tách bạch: trung vị sai số trên 5 lớp (`khoang_tin_cay.csv`), sai số tại $N=10^6$, và kết quả thí nghiệm nghịch (ghi rõ `inf` với nhóm FP16).

- [ ] **Sửa lỗi đếm cắt biên (`cat_bien=0` / `overflow_count=0`) của `mixed_int8asym_fp32` ở `adversarial:nuot_so` (T1, T3):**
  - Sửa `_asym_clip_count` trong `src/fp32_accumulator_exp.py` (dòng 75–80): kiểm tra trực tiếp trước khi `clamp` xem `torch.round(a / scale) + zp` có nằm ngoài `[-128, 127]` hay không (thay vì so sánh `err > scale/2`, vốn bỏ sót việc `+2048 -> 128` bị cắt về `127` có sai số đúng bằng `0.5 * scale`).
  - Sửa `scripts/run_all.py` (dòng 40–44): thay giá trị gán cứng `overflow_count=0` bằng hàm đếm cắt biên thực tế cho `mixed_int8asym_fp32`.

- [ ] **Hoàn thiện phần độ phức tạp bộ nhớ & giải thích đúng `tracemalloc` (`80,0 MB`) (T4):**
  - Bổ sung `"bo_nho_byte"` vào `summarize_slopes` trong `scripts/run_all.py` (dòng 78–89) để kiểm chứng độ dốc log–log cho cả bộ nhớ trong `results/tong_hop_do_doc.csv`.
  - Sửa Mục 4.1 trong `report/bao_cao.tex`: giải thích đúng bản chất `80,0 MB` tại $N=10^6$ (giống hệt nhau giữa FP32, FP16, BF16, INT8) là chi phí cấp phát 1 triệu đối tượng Python `Tensor` wrapper (~80 byte/phần tử) khi duyệt `for value in values:` do `tracemalloc` chỉ theo dõi heap Python, còn bộ nhớ dữ liệu C++ của mảng tích $w_i x_i$ chỉ là `4 MB` (FP32), `2 MB` (FP16/BF16), `1 MB` (INT8).
  - Xử lý điểm nhảy thời gian `naive_fp32` tại $N=50\,000$ (`0,0714 s` kéo độ dốc xuống `0,872`): cân nhắc dùng `median` trong `src/metrics.py` (`measure_time`) hoặc tăng `n_repeats`, đồng thời giải thích đúng nguyên nhân dao động CPU tại $N=50\,000$ nếu vẫn còn lệch.
  - Ghi chú rõ ở Bảng 4 (`report/bao_cao.tex`) rằng dung lượng tệp `11,802,784 byte` của `mixed_int8asym_fp32` hiện dùng chung số đo INT8 đối xứng, hoặc bổ sung lưu `zero_point` trong `src/metrics.py` (`measure_model_bytes`).

- [ ] **Bổ sung kiểm chứng mô phỏng lặp lại độ phủ khoảng tin cậy (nâng T3 lên Xuất sắc):**
  - Thêm kiểm chứng empirical coverage (ví dụ lặp lại 100–200 bộ 10 hạt giống trên lớp nhẹ như `fc.weight`, đo tỉ lệ % khoảng 95% Student và Bootstrap phủ được kỳ vọng chuẩn) vào `src/` và `scripts/run_all.py`, xuất bảng kết quả vào `results/` và bổ sung 1 đoạn phân tích ngắn vào Mục 7 (`report/bao_cao.tex`).

- [ ] **Đồng nhất đo thời gian ở `src/lop_fc.py` và bổ sung kiểm thử bắt lỗi cố ý (T1):**
  - Trong `src/lop_fc.py` (dòng 67–69): dùng `metrics.measure_time` (có `warmup` và `n_repeats`) thay vì đo 1 lần đơn lẻ.
  - Trong `tests/test_accumulators.py`: bổ sung test cố ý làm hỏng tệp/hash để kiểm chứng `check_hash` bắt được lỗi toàn vẹn, và test cố ý bơm lỗi vào hàm cộng để kiểm chứng hàm đo phát hiện được.

---

## Ưu tiên 2 — Đồ thị, nội dung báo cáo & tỉ lệ trang (T2, T3, T5)

- [ ] **Chỉnh sửa trình bày đồ thị trong `src/plotting.py`:**
  - `thi_nghiem_nghich.png`: kéo thanh đỏ (`inf`) vượt quá thanh hữu hạn lớn nhất (kèm nhãn chữ `inf` và chú giải màu đỏ vs xanh trên biểu đồ) để không còn tình trạng `inf` vẽ ở mức `1.0` trông ngắn hơn `mixed_int8asym_fp32` (`21,08`).
  - `thoi_gian_log_log.png`: sửa `doc =` thành `dốc =` và `Thời gian(s)` thành `Thời gian (s)`.

- [ ] **Thống nhất thuật ngữ & bổ sung số liệu đã đo sẵn vào `report/bao_cao.tex`:**
  - Thống nhất cách dùng "bit định trị" giữa Mục 1 (24 bit chính xác $p$ gồm bit ẩn) và Mục 2 / Bảng 1 (`23, 10, 7` bit phần định trị lưu trữ $t = p - 1$).
  - Bổ sung giá trị bước lượng tử hoá $\Delta$ thực đo của INT8 trên 5 lớp ResNet-18 (đáp ứng yêu cầu chung số 4 của Hướng A).
  - Bổ sung giá trị định lượng cụ thể cho $\kappa$ (tại $N = 2\cdot 10^5$) và tỉ số ngoại lai $r_w = \max|w|/\mathrm{std}(w)$ vào Bảng quyết định (Bảng 6); cân nhắc tận dụng kết quả đã đo sẵn trong `results/ket_qua.csv` (`dot_x_relu`, `nghich_int8_ngoai_lai`, `nghich_int8_tong_vuot_2^24`).
  - Thống nhất hoặc ghi chú ngắn về chênh lệch `2 880 byte` giữa `46 836 299 byte` ở Mục 1 (`data/resnet18_fp32.pt`) và `46 833 419 byte` ở Bảng 4 (`results/ket_qua.csv`).
  - Kiểm tra lại PDF sau biên dịch: đảm bảo tổng độ dài **Mục 3 + Mục 4 + Mục 5 chiếm $\ge 50\%$ số trang nội dung** (hiện đang ~47–49%) và tổng số trang vẫn $\le 12$ trang (không kể Tài liệu tham khảo).

---

## Ưu tiên 3 — Vệ sinh `ket_qua.csv`, mã nguồn & đóng gói nộp bài (T5)

- [ ] **Làm sạch `src/fp32_accumulator_exp.py` và `results/ket_qua.csv`:**
  - Sửa lỗi f-string `f"w = {{N}} ..."` thành `f"w = {n} ..."` tại `src/fp32_accumulator_exp.py` (dòng 163).
  - Xoá ghi chú nháp `micro-benchmark, de xuat chua chot` tại `src/fp32_accumulator_exp.py` (dòng 175).
  - Thống nhất ý nghĩa cột `bo_nho_byte` trong `results/ket_qua.csv` (hiện đang trộn 3 định nghĩa: `tracemalloc` peak / tính tay `operand_bytes` / dung lượng tệp `.pt`; không nên dùng công thức tính tay trong `ket_qua.csv` của Hướng A).
  - Đồng bộ danh sách `phuong_an` giữa `results/ket_qua.csv` và `report/phan_cong.md`: bổ sung `kiem_cheo_fp64`, `fp32_toan_phan_tf32_off` vào `report/phan_cong.md` (hoặc tách các dòng kiểm chéo/bổ sung của `fp32_accumulator_exp.py` sang bảng phụ riêng trong `results/`).

- [ ] **Chuẩn hoá vị trí tệp & tài liệu:**
  - Đặt bản PDF báo cáo vào thư mục `report/` (cạnh `report/bao_cao.tex`) theo đúng Mục 3.2 & Mục 4 của đề bài (có thể giữ thêm bản `Nhom06_BaoCao.pdf` ở gốc nếu trang nộp yêu cầu riêng).
  - Cập nhật `README.md`: thêm `scripts/run_fp32_accumulator.py` vào cây thư mục và đồng bộ toàn bộ con số sau lần chạy cuối cùng.

- [ ] **Chạy kiểm chứng toàn bộ trước khi chốt nộp:**
  - Chạy `python scripts/run_all.py --config config.yaml` **2 lần liên tiếp**, xác nhận 0 sai khác ở mọi cột không phải thời gian/bộ nhớ và thời gian chạy `< 15` phút.
  - Chạy `pytest -q`, xác nhận pass 100% và thời gian `< 3` phút.
  - Chạy *Restart & Run All* và Save `Nhom06_DoAn.ipynb`.
  - Biên dịch lại `report/bao_cao.tex` và `report/slide.tex`, soát lại toàn bộ con số khớp 100% với `results/`.
  - Xoá `TODO.md` trước khi push commit cuối / nén file nộp; đảm bảo gói nộp **không** chứa `.venv/`, `__pycache__/`, `.pytest_cache/` (lưu ý Mục 3.1 về việc chỉ nộp script tải + SHA-256 thay vì tệp trọng số lớn `data/resnet18_fp32.pt` nếu nộp dạng `.zip`).

---

## Chuẩn bị buổi bảo vệ (31/12/2026 — Mục 6.8)

- [ ] **Chuẩn bị giải trình lịch sử `git log` của `report/du_doan.md`:** giải thích minh bạch các commit bổ sung sáng 26/12 (00:48–04:06) sau khi `run_all.py` đã có từ tối 25/12.
- [ ] **Ôn 4 câu hỏi bắt buộc theo phân công cá nhân:**
  - **Bách (`naive`):** Vì sao `naive_bf16` ở $w_i = x_i = 300$ không tràn nhưng dừng ở $2^{25}$ (`33,554,432`, sai `63,59%`)? Đổi sang $400$ thì dừng ở đâu?
  - **Tuấn (`mixed`, `naive_fp32`):** Vì sao `mixed_int8asym_fp32` ở `nuot_so` sai `21,08` (lệch `-256 * scale`), và tại sao `cat_bien` từng báo `0`? Khi nào tổng nguyên INT8 làm FP32 mất chính xác ($> 2^{24}$)?
  - **Hào (`pairwise`):** Vì sao bậc $O(u \log_2 N)$ vẫn sai `100%` ở `nuot_so`? Nếu đổi thứ tự khối thành `[2048, -2048, 0.4, 0.4]` thì kết quả đổi thế nào?
  - **Khánh (`kahan`):** Cơ chế chu kỳ `1, 1, 2` làm `kahan_fp16` ra dư `341,0` thay vì `204,8` hay `0` trên `nuot_so`.
  - **Cả nhóm:** Giải thích câu 3 (*"Chỗ nào đã tin vào một con số chưa kiểm chứng?"* — `80 MB` `tracemalloc`, Bảng 5 trung bình cộng) và câu 4 (cắt giảm 1/10 thời gian chạy `274 s -> 27 s` thì bỏ/thu gọn phần nào).
