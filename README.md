# Đề tài A5 — Độ chính xác của bộ tích lũy

- **Mã đề tài:** A5 — Độ chính xác của bộ tích lũy (Hướng A: Lượng tử hóa mô hình học sâu)
- **Mã nhóm:** 06
- **Mô hình cố định:** ResNet-18 (`data/resnet18_fp32.pt`, kiểm tra toàn vẹn bằng `data/resnet18_fp32.sha256`)

## Thành viên và phương án phụ trách

| Thành viên | MSSV | Phương án phụ trách |
| :--- | :--- | :--- |
| `Nguyễn Đình Bách` | `24110003` | **LowPrecisionSequential:** `naive_fp16`, `naive_bf16` |
| `Nguyễn Hoàng Anh Tuấn` | `24110070` | **FP32Accumulator (+ đối chứng FP32):** `mixed_fp16_fp32`, `mixed_bf16_fp32`, `mixed_int8_fp32`, `mixed_int8asym_fp32`, `naive_fp32` |
| `Vương Nhật Hào` | `24110015` | **PairwiseSummation:** `pairwise_fp16`, `pairwise_bf16` |
| `Nguyễn Hữu Khánh` | `24110029` | **KahanSummation:** `kahan_fp16`, `kahan_bf16` |

## Cây thư mục
```text
doan-A5-06/
├── Nhom06_DoAn.ipynb         # sổ tay trình bày chạy sạch từ đầu tới cuối
├── Nhom06_BaoCao.pdf         # báo cáo cuối kỳ (xuất từ report/bao_cao.tex)
├── README.md                 # cách cài, cách chạy, thời gian chạy, kết quả chính
├── requirements.txt          # mọi gói Python kèm phiên bản
├── config.yaml               # mọi tham số và hạt giống ngẫu nhiên
├── data/                     # dữ liệu và mô hình đầu vào, chỉ đọc
│   ├── resnet18_fp32.pt      # trọng số gốc đã tải
│   ├── resnet18_fp32.sha256  # mã kiểm tra toàn vẹn
│   └── README.md             # ghi chú nguồn gốc & giấy phép của mô hình/dữ liệu
├── src/                      # hàm tính toán (tách khỏi notebook)
│   ├── data_loader.py        # nạp mô hình cục bộ, trích xuất lớp, sinh x
│   ├── accumulators.py       # naive fp16/fp32, hỗn hợp, pairwise, kahan
│   ├── metrics.py            # đo sai số, thời gian, bộ nhớ, độ dốc log-log
│   ├── plotting.py           # vẽ biểu đồ kết quả
│   ├── fp32_accumulator_exp.py # thí nghiệm chuyên sâu FP32Accumulator
│   ├── do_phu.py             # mô phỏng độ phủ khoảng tin cậy
│   └── lop_fc.py             # đo chất lượng đầu ra mô hình trên lớp fc (128 ảnh)
├── pytest.ini                # cấu hình kiểm thử
├── scripts/
│   ├── download_model.py     # tải mô hình một lần (không chạy khi chấm)
│   ├── run_fp32_accumulator.py # chạy riêng phần FP32Accumulator (không cần khi chấm)
│   └── run_all.py            # điểm vào duy nhất: sinh lại toàn bộ results/
├── results/                  # các bảng số liệu và hình, sinh bởi run_all.py
│   ├── ket_qua.csv           # bảng kết quả chính (đủ 7 cột bắt buộc, 262 dòng)
│   ├── khoang_tin_cay.csv    # trung vị và khoảng tin cậy 95% trên 10 hạt giống
│   ├── tach_nguon_sai_so.csv # tách sai số e1, e2
│   ├── tong_hop_do_doc.csv   # độ dốc log-log
│   ├── do_phu_khoang_tin_cay.csv # mô phỏng độ phủ khoảng tin cậy
│   ├── dac_tinh_du_lieu.csv  # đặc tính dữ liệu dùng cho bảng quyết định
│   ├── fp32acc_*.csv         # kết quả riêng phần FP32Accumulator
│   └── *.png                 # các hình vẽ đưa vào báo cáo
├── tests/                    # kiểm thử (pytest -q)
│   ├── test_accumulators.py
│   ├── test_fp32_accumulator.py
│   └── test_lop_fc.py
└── report/                   # báo cáo, slide, dự đoán, phân công
    ├── du_doan.md            # dự đoán của nhóm
    ├── phan_cong.md          # phân công công việc
    ├── bao_cao.tex           # mã nguồn báo cáo
    ├── Nhom06_BaoCao.pdf     # báo cáo cuối kỳ
    ├── slide.tex             # mã nguồn slide (10 trang, 16:9)
    └── Nhom06_Slide.pdf      # slide thuyết trình bảo vệ
```

## Cách cài đặt

Yêu cầu Python `3.12` (khuyến nghị tạo môi trường ảo riêng):

```bash
pip install -r requirements.txt
```

Nếu chưa có trọng số mô hình trong `data/resnet18_fp32.pt` (chỉ chạy một lần trước khi nộp/kiểm thử; không cần mạng khi chấm):

```bash
python scripts/download_model.py
```

## Cách chạy

Từ thư mục gốc dự án, chạy toàn bộ thí nghiệm và sinh lại toàn bộ thư mục `results/`:

```bash
python scripts/run_all.py --config config.yaml
```

Chạy bộ kiểm thử tự động:

```bash
pytest -q
```

Mở và chạy lại toàn bộ sổ tay trình bày (chạy *Restart & Run All* từ đầu đến cuối):

```text
Nhom06_DoAn.ipynb
```

## Thời gian chạy đã đo

- **Cấu hình máy đo:** Apple M5 Pro (CPU 15 nhân, 24 GB RAM, macOS 26.6.2)
- **`python scripts/run_all.py --config config.yaml`:** `153.7` giây (~`2.6` phút, gồm 262 dòng kết quả kể cả lớp `fc` + toàn bộ bảng phụ và hình `.png` — dưới giới hạn `15` phút trên CPU)
- **`pytest -q`:** `1.86` giây (`51/51` bài kiểm thử đạt — dưới giới hạn `3` phút)

## Thư viện và phiên bản dùng cho phần thuật toán

*(Khớp 1–1 với `requirements.txt`)*

- `Python`: `3.12.14`
- `torch`: `2.16.0` — nạp trọng số cục bộ `resnet18_fp32.pt` (`weights_only=True`), định dạng số thống nhất (`torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.int8`)
- `torchvision`: `0.29.2` — tải trọng số ResNet-18 một lần trong `scripts/download_model.py`
- `numpy`: `2.5.5` — sinh đầu vào `x` tất định theo `seed`, hồi quy tuyến tính và bootstrap
- `scipy`: `1.18.1` — phân phối *t-Student* cho khoảng tin cậy 95%
- `PyYAML`: `6.0.5` — đọc toàn bộ tham số và hạt giống từ `config.yaml`
- `matplotlib`: `3.11.2` — xuất toàn bộ biểu đồ `.png` vào `results/`
- `pytest`: `9.2.0` — chạy bộ kiểm thử tự động
- `ipykernel`: `7.4.0` — chạy sổ tay Jupyter `Nhom06_DoAn.ipynb` (kèm `IPython.display`)

## Kết quả chính

*(Mọi con số trích trực tiếp từ `results/ket_qua.csv`, `results/khoang_tin_cay.csv`, `results/tach_nguon_sai_so.csv` và `results/tong_hop_do_doc.csv`)*

- **Kết quả chính của nhóm (`results/sai_so_theo_N.png` & `results/khoang_tin_cay.csv`):** Trên 5 lớp ResNet-18 (trung vị 10 hạt giống), `naive_fp32` đạt sai số tương đối `2.9e-7 – 7.5e-7`; trong nhóm 16-bit, `mixed_fp16_fp32` (`2.9e-4 – 5.3e-4`) và `kahan_fp16` (`2.9e-4 – 7.1e-4`) chính xác nhất, tiếp đến `pairwise_fp16` (`6.9e-4 – 1.1e-3`), còn `naive_fp16` (`2.1e-3 – 4.9e-3`) và `naive_bf16` (`1.5e-2 – 5.4e-2`) tăng sai số mạnh theo $N$ (lên `5.57e-2` và `8.04e-1` tại $N = 10^6$).
- **Tách nguồn sai số (`results/tach_nguon_sai_so.csv`):** Với `naive` ở `layer4.0.conv2` ($N = 4608$), sai số cộng dồn $|e_2|$ lớn gấp `83×` (FP16) và `12×` (BF16) so với sai số lượng tử hoá & phép nhân $|e_1|$; các phương án `mixed_*_fp32` gần như triệt tiêu hoàn toàn $e_2$, chỉ còn sàn sai số $e_1$.
- **Độ phức tạp & chi phí (`results/thoi_gian_log_log.png` & `results/tong_hop_do_doc.csv`):** `naive`, `mixed`, `kahan` có độ dốc thời gian log–log $p \in [0.998;\, 1.012]$, khớp $O(N)$; `pairwise` là `0.860`–`0.876` do bộ dọn rác Python duyệt danh sách tensor. Độ dốc bộ nhớ đỉnh `0.999–1.000`. Tại $N = 10^6$, `naive`/`mixed` mất `0.55–0.57 s`, `pairwise` `0.95–0.96 s`, `kahan` `1.51 s`. Bộ nhớ đỉnh `80 MB` giống nhau ở mọi định dạng vì `tracemalloc` chỉ đếm đối tượng Python, không đếm dữ liệu tensor. Dung lượng tệp mô hình thực tế: FP32 `46.83 MB`, FP16/BF16 `23.44 MB` (`50.0%`), INT8 `11.80 MB` (`25.2%`).
- **Thí nghiệm nghịch (`results/thi_nghiem_nghich.png`):** Ở `nuot_so` (`[2048, 0.4, 0.4, -2048] × 256`), `naive`, `pairwise` (FP16/BF16), `kahan_bf16` và `mixed_int8_fp32` sai `100%`, `kahan_fp16` sai `66.5%`, `mixed_int8asym_fp32` sai `21.08` (cắt biên `+2048 -> 127`), trong khi `mixed_fp16_fp32` chỉ sai `0.024%`. Ở `tran_fp16` ($w_i = x_i = 300$), toàn bộ nhóm FP16 (kể cả `mixed_fp16_fp32`) tràn `inf`, còn `mixed_bf16_fp32`, `pairwise_bf16`, `kahan_bf16` chỉ sai `0.124%` (riêng `naive_bf16` sai `63.6%` do nuốt số).
- **Chất lượng đầu ra mô hình (`ma_tran:fc` trong `results/ket_qua.csv`, 128 ảnh tổng hợp):** Tỉ lệ trùng nhãn với FP32 đạt `100%` ở `mixed_fp16_fp32`, `mixed_bf16_fp32`, `kahan_fp16`, `pairwise_fp16`; `99.2%` ở `kahan_bf16`; `98.4%` ở `naive_fp16` và `pairwise_bf16`; `96.9%` / `93.8%` ở INT8 bất đối xứng / đối xứng; thấp nhất `84.4%` ở `naive_bf16`.

## Hạn chế đã biết

- **Độ chính xác của Kahan thuần 16-bit:** Thuật toán Kahan chuẩn vẫn mất phần bù khi gặp bước nhảy $|v| > |s|$ (sai `66.50%` trên `adversarial:nuot_so` với FP16 và `100%` với BF16); có thể khắc phục bằng biến thể Kahan–Neumaier hoặc lưu biến bù $c$ bằng FP32.
- **Môi trường đo hiệu năng:** Thí nghiệm chạy thống nhất bằng vòng lặp Python trên CPU để so sánh công bằng về thuật toán nên chưa phản ánh tăng tốc phần cứng của FP16/BF16 trên GPU có Tensor Core; thời gian đo cũng có dao động nhẹ tuỳ tải máy.
- **Định lượng bất định:** Với 10 hạt giống, phân bố sai số tương đối lệch phải mạnh (`CV` trung vị `1.22`), khiến `15/55` khoảng tin cậy *t-Student* có cận dưới âm và chưa đủ phân tách `mixed_fp16_fp32` với `kahan_fp16`. Mô phỏng (`results/do_phu_khoang_tin_cay.csv`) cho thấy khoảng 95% của trung bình chỉ phủ `14–40%`, còn bootstrap của trung vị phủ `93–96.5%`, nên nhóm so sánh bằng trung vị; cần tăng lên 30–100 hạt giống và kiểm chứng thêm trên dữ liệu kích hoạt thực tế.




