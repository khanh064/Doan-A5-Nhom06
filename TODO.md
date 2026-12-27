# TODO — Đồ án A5: Độ chính xác của bộ tích luỹ (ResNet-18, Nhóm 06)

- **Hạn nộp:** `23:59` Chủ nhật **27/12/2026** (dán link repo Git **công khai** vào cột L; không commit sau hạn).
- **Bảo vệ:** `08:00` sáng thứ Năm **31/12/2026** (online, 15' trình bày + 10' hỏi đáp; mở sẵn `Nhom06_DoAn.ipynb` chạy live).

---

## 1. Phần đã hoàn thành (100% mã nguồn, kiểm thử, số liệu & notebook)
- [x] Mô hình cố định **ResNet-18** (`float32`), `scripts/download_model.py`, `data/resnet18_fp32.pt`, `data/resnet18_fp32.sha256`, `data/README.md`.
- [x] Cấu trúc thư mục chuẩn (`data/`, `src/`, `scripts/`, `results/`, `tests/`, `report/`), `src/__init__.py`, `config.yaml`, `report/phan_cong.md`.
- [x] Chốt & đóng băng **`report/du_doan.md`** (đủ cả 4 thành viên, không sửa sau khi chạy số liệu).
- [x] Hoàn thiện toàn bộ **`src/`**: `data_loader.py`, `accumulators.py` (cả 11 phương án thống nhất vòng lặp Python PyTorch CPU), `metrics.py` (9/9 hàm), `plotting.py` (11 màu + 4 marker riêng, legend ngoài lề phải), `fp32_accumulator_exp.py`.
- [x] Hoàn thiện **`scripts/run_all.py`** và sinh toàn bộ **`results/`** (`ket_qua.csv` 262 dòng đủ 7 cột kể cả `ma_tran:fc`, `khoang_tin_cay.csv`, `tach_nguon_sai_so.csv`, `tong_hop_do_doc.csv`, 3 hình `.png` trong `274.1 s` < 15 phút).
- [x] Hoàn thiện **`tests/test_accumulators.py`**, `tests/test_fp32_accumulator.py` và `tests/test_lop_fc.py` (`pytest -q`: **46/46 passed** trong `2.92 s`).
- [x] Tạo sổ tay Jupyter **`Nhom06_DoAn.ipynb`** (đã kiểm thử chạy sạch toàn bộ các cell).
- [x] Ghim phiên bản chính xác trong **`requirements.txt`** (`pytest==9.2.0`, `matplotlib==3.11.2`, ...) và điền số liệu thật vào **`README.md`** (chờ Khánh điền thêm mục *Hạn chế đã biết*).

---

## 2. Hoàn thiện báo cáo & chốt nộp (27/12/2026)
- [x] Hoàn thiện báo cáo LaTeX 2 cột (`report/bao_cao.tex` đủ cả 8 mục, đồng bộ 100% số liệu `results/`).
- [x] Hoàn thiện slide thuyết trình 10 trang (`report/slide.tex`).
- [x] Hoàn thiện mục **Hạn chế đã biết** và đồng bộ số liệu trong `README.md`.
- [x] Xoá file nháp `tests/view_model.py` và mở theo dõi thư mục `results/` trong `.gitignore`.
- [x] Chạy *Restart & Run All* + **Save** sổ tay **`Nhom06_DoAn.ipynb`** (`exec = 1..9`, `0` lỗi, lưu sẵn đủ 3 biểu đồ & bảng).
- [ ] Biên dịch `report/bao_cao.tex` trên Overleaf và lưu bản PDF thành **`Nhom06_BaoCao.pdf`** ở thư mục gốc repo.

---

## 3. Tự kiểm cuối cùng trước `23:59` ngày 27/12/2026
- [x] Kiểm tra mọi con số trong `report/bao_cao.tex`, `report/slide.tex`, `README.md` khớp 100% với bản `results/` cuối cùng.
- [x] Chạy `pytest -q` pass sạch toàn bộ (`46 passed in 2.92s` < 3 phút).
- [x] Không có đường dẫn tuyệt đối, không truy cập mạng khi chạy `run_all.py` / `Nhom06_DoAn.ipynb`.
- [ ] `git add` & `git push` toàn bộ (kèm `results/` và `Nhom06_BaoCao.pdf`), kiểm tra repo ở chế độ **Public** và dán link vào **cột L trước 23:59 ngày 27/12/2026** (không commit thêm sau hạn).
