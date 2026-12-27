import hashlib
import time

import numpy as np
from src.data_loader import check_hash, generate_adversarial_pair, generate_input, load_state_dict
from src.do_phu import sai_so_nhieu_seed
from src.fp32_accumulator_exp import asym_clip_count
from src.accumulators import *
from src.metrics import *
import pytest

def test_generate_input_deterministics():
    """Kiem tra input co co dinh voi seed cho truoc hay khong"""
    x1 = generate_input(128, seed=67)
    x2 = generate_input(128, seed=36)
    x3 = generate_input(128, seed=67)
    assert np.array_equal(x1, x3)
    assert not np.array_equal(x1, x2)

def test_dot_and_errors():
    """Test sai so cac bo tinh voi mot so thuc bieu dien duoc o he nhi phan"""
    w = np.array([1.0, 2.0, 3.0])
    x = np.array([4.0, 5.0, 6.0])
    #dot prod of w, x is 32.0 = 2^5 so there wont be floating point err

    assert ref_dot_fp64(w, x) == 32.0
    for acc in ("naive_fp16", "naive_bf16", "naive_fp32", "mixed_fp16_fp32", "pairwise_fp16", "kahan_fp16"):
        calculator = get_accumulator(acc)
        assert calculator(w, x) == 32.

    assert math.isclose(abs_error(31.5, 32.0), 0.5)
    assert math.isclose(rel_error(31.5, 32.0), 0.5 / 32.0)

def test_swamping_loglog():
    """Kiem tra hien tuong nuot so va hoi quy log log"""
    # Nuot so
    ones = np.ones(4096, dtype=np.float32)
    assert naive_sum(ones, torch.float16) == 2048.0
    assert naive_sum(ones, torch.bfloat16) == 256.0
    assert pairwise_sum(ones, torch.float16) == 4096.0
    assert kahan_sum(ones, torch.float16) == 4096.0

    # Hoi quy loglog
    # kq la slope = 1.5, r2 = 1.0
    sizes = [10 ** k for k in range(2, 6)]
    vals = [3.0 * (n ** 1.5) for n in sizes]
    slope, _, r2 = fit_log_log_slope(sizes, vals)
    assert math.isclose(slope, 1.5, rel_tol=1e-9)
    assert math.isclose(r2, 1.0, rel_tol=1e-9)

def test_intentional_errors():
    """Kiem tra raise ValueError khi co y truyen tham so sai"""
    w = np.ones(10, dtype=np.float32)
    x = np.ones(12, dtype=np.float32)
    with pytest.raises(ValueError):
        pairwise_dot(w, x, torch.float16)
    with pytest.raises(ValueError):
        get_accumulator("khong_ton_tai")

    #abs_error phai phat hien duoc sai so > 0
    bad_est = ref_dot_fp64(np.ones(8), np.ones(8)) + 1e-6
    assert math.isclose(abs_error(bad_est, 8.0), 1e-6, rel_tol=1e-9)


def test_check_hash_bat_duoc_tep_hong(tmp_path):
    """Đổi một bit của tệp mô hình hoặc sửa mã băm đều phải bị check_hash phát hiện."""
    model, hash_file = tmp_path / "m.pt", tmp_path / "m.sha256"
    torch.save({"w": torch.arange(4.0)}, model)
    good = model.read_bytes()
    digest = hashlib.sha256(good).hexdigest()
    hash_file.write_text(f"{digest}  m.pt\n", encoding="utf-8")
    check_hash(model, hash_file)  # tệp nguyên vẹn: không báo lỗi

    bad = bytearray(good)
    bad[len(bad) // 2] ^= 1
    model.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="SHA-256"):
        check_hash(model, hash_file)
    with pytest.raises(ValueError, match="SHA-256"):
        load_state_dict(model, hash_file)

    model.write_bytes(good)
    hash_file.write_text("0" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        check_hash(model, hash_file)


def test_ham_do_phat_hien_loi_bom_vao_ham_cong():
    """Bơm lỗi vào hàm cộng (bỏ sót số hạng cuối): sai số phải lộ ra và được quy cho phần cộng dồn."""
    w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    x = np.ones(4, dtype=np.float32)

    def naive_dot_loi(w, x):
        return naive_sum((torch.as_tensor(w) * torch.as_tensor(x))[:-1], torch.float32)

    ref = ref_dot_fp64(w, x)
    assert rel_error(get_accumulator("naive_fp32")(w, x), ref) == 0.0
    assert rel_error(naive_dot_loi(w, x), ref) == pytest.approx(0.4)
    split = split_dot_errors(naive_dot_loi(w, x), w, x, torch.float32)
    assert split["err_quant_mul"] == 0.0
    assert split["err_accum"] == -4.0


def test_dem_cat_bien_int8_bat_doi_xung():
    """+2048 ứng với mức 128 nên bị cắt về 127, dù chỉ lệch đúng nửa bước lượng tử."""
    w, _ = generate_adversarial_pair(1024, 2048.0, 0.4)
    assert asym_clip_count(w) == 256
    assert asym_clip_count(np.ones(1024, dtype=np.float32)) == 0


def test_measure_time_dung_trung_vi():
    """Một lần chạy chậm bất thường không được kéo lệch thời gian báo cáo."""
    delays = iter([0.0, 0.0, 0.0, 0.2, 0.0, 0.0])  # 1 lần chạy nháp + 5 lần đo
    median, _, times = measure_time(lambda: time.sleep(next(delays)), warmup=1, n_repeats=5)
    assert max(times) >= 0.2
    assert median < 0.05


def test_do_phu_khop_ham_goc():
    """Bản tính theo lô của mô phỏng độ phủ phải trùng với hàm tích vô hướng gốc."""
    w = generate_input(77, seed=5)
    methods = ["naive_bf16", "kahan_fp16", "pairwise_fp16", "mixed_fp16_fp32"]
    batch = sai_so_nhieu_seed(w, range(20), methods, co_lo=7)
    for m in methods:
        for seed in range(20):
            x = generate_input(77, seed=seed)
            assert batch[m][seed] == rel_error(get_accumulator(m)(w, x), ref_dot_fp64(w, x))
    with pytest.raises(ValueError):
        sai_so_nhieu_seed(w, range(2), ["mixed_int8_fp32"])
