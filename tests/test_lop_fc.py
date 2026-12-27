import numpy as np
import pytest
import torch

from src.accumulators import _ACCUMULATORS, get_accumulator
from src.lop_fc import nhan_ma_tran


@pytest.mark.parametrize("method", _ACCUMULATORS)
def test_nhan_ma_tran_khop_ham_tich_vo_huong(method):
    """Mỗi phần tử đầu ra phải bằng đúng kết quả của hàm tích vô hướng cùng phương án."""
    rng = np.random.default_rng(3)
    W = torch.from_numpy(rng.standard_normal((1, 77)).astype(np.float32))
    X = torch.from_numpy(rng.standard_normal((1, 77)).astype(np.float32))
    assert nhan_ma_tran(W, X, method).item() == get_accumulator(method)(W[0], X[0])
