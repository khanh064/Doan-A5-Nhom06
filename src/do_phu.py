"""Mô phỏng lặp lại để đo độ phủ thực nghiệm của các khoảng tin cậy 95%.

Lặp `so_bo` lần: lấy một bộ hạt giống mới, dựng khoảng tin cậy như trong báo cáo, rồi đếm tỉ lệ khoảng
chứa giá trị tham chiếu. Giá trị tham chiếu ước lượng từ một mẫu lớn, độc lập với các bộ hạt giống.

Lưu ý: eps = |s^ - s| / |s| có mẫu số s gần chuẩn quanh 0, nên E[eps] gần như phân kỳ (kiểu log) và trung
bình tham chiếu phụ thuộc cỡ mẫu tham chiếu. Vì vậy đo thêm độ phủ cho trung vị, là đại lượng xác định tốt.
"""
import math

import numpy as np
import torch

from src import metrics
from src.data_loader import generate_input, load_layer_pairs
from src.lop_fc import nhan_ma_tran


def sai_so_nhieu_seed(w, seeds, methods, co_lo=5000):
    """Sai số tương đối của từng phương án trên mỗi hạt giống; trả về {phương án: mảng (số seed,)}.

    Tính theo lô bằng `nhan_ma_tran` (cộng đúng thứ tự như hàm tích vô hướng). Không dùng cho INT8, vì
    `nhan_ma_tran` lấy một bước lượng tử chung cho cả lô thay vì riêng từng vector x.
    """
    if any("int8" in m for m in methods):
        raise ValueError("sai_so_nhieu_seed: khong ho tro INT8")
    seeds = list(seeds)
    out = {m: [] for m in methods}
    W, w64 = torch.from_numpy(w)[None], w.astype(np.float64)
    for dau in range(0, len(seeds), co_lo):
        X = np.stack([generate_input(len(w), seed=s) for s in seeds[dau:dau + co_lo]])
        ref = np.array([math.fsum(p) for p in (X.astype(np.float64) * w64).tolist()])
        for m in methods:
            est = nhan_ma_tran(W, torch.from_numpy(X), m)[:, 0].numpy()
            out[m].append(np.abs(est - ref) / np.maximum(np.abs(ref), 1e-12))
    return {m: np.concatenate(v) for m, v in out.items()}


def run_do_phu(cfg, state):
    """Trả về mỗi phương án một dòng: tỉ lệ khoảng Student và bootstrap chứa giá trị tham chiếu."""
    dp, unc = cfg["do_phu"], cfg["uncertainty"]
    w, _ = load_layer_pairs(state, dp["layer_name"], cfg["seed"], cfg["experiment"]["row_idx"])
    so_bo, co_bo, n_ref = dp["so_bo"], len(unc["seeds"]), dp["so_mau_tham_chieu"]
    dau = dp["seed_dau"]
    bo = sai_so_nhieu_seed(w, range(dau, dau + so_bo * co_bo), dp["methods"])
    ref = sai_so_nhieu_seed(w, range(dau + so_bo * co_bo, dau + so_bo * co_bo + n_ref), dp["methods"])
    rows = []
    for m in dp["methods"]:
        tb, tv = float(ref[m].mean()), float(np.median(ref[m]))
        dem = dict(student=0, boot_tb=0, boot_tv=0, am=0)
        for i, mau in enumerate(bo[m].reshape(so_bo, co_bo)):
            _, lo, hi = metrics.confidence_interval_t(mau, unc["confidence"])
            dem["student"] += lo <= tb <= hi
            dem["am"] += lo < 0
            seed = cfg["seed"] + i
            _, lo, hi = metrics.confidence_interval_bootstrap(
                mau, unc["confidence"], unc["n_bootstrap"], seed)
            dem["boot_tb"] += lo <= tb <= hi
            _, lo, hi = metrics.confidence_interval_bootstrap(
                mau, unc["confidence"], unc["n_bootstrap"], seed, statistic=np.median)
            dem["boot_tv"] += lo <= tv <= hi
        rows.append(dict(phuong_an=m, bai_toan=dp["layer_name"], kich_co=len(w), so_bo=so_bo,
                         so_seed_moi_bo=co_bo, so_mau_tham_chieu=n_ref,
                         trung_binh_tham_chieu=tb, trung_binh_1_10_dau=float(ref[m][:n_ref // 10].mean()),
                         trung_vi_tham_chieu=tv, do_phu_student=dem["student"] / so_bo,
                         do_phu_bootstrap=dem["boot_tb"] / so_bo,
                         do_phu_bootstrap_trung_vi=dem["boot_tv"] / so_bo,
                         ti_le_student_am=dem["am"] / so_bo))
    return rows
