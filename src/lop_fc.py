"""Đo chất lượng mô hình và sai số tensor đầu ra so với FP32 ở lớp fc (yêu cầu chung của Hướng A)."""
import torch
from torchvision.models import resnet18

from src.accumulators import quantize_asymmetric_int8, quantize_symmetric_int8
from src.metrics import measure_time

DTYPE = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def nhan_ma_tran(W, X, method):
    """Tính X @ W.T bằng phương án `method`, cộng dồn mọi phần tử đầu ra cùng lúc theo đúng thứ tự.

    W cỡ (số lớp, N), X cỡ (số ảnh, N), đều float32. Trả về tensor float64 cỡ (số ảnh, số lớp).
    """
    co_che, ten = method.split("_")[:2]
    scale = 1.0
    if ten == "int8":
        (w, sw), (x, sx) = quantize_symmetric_int8(W), quantize_symmetric_int8(X)
        w, x, scale = w.int().reshape(W.shape), x.int().reshape(X.shape), sw * sx
    elif ten == "int8asym":
        (w, sw, zw), (x, sx, zx) = quantize_asymmetric_int8(W), quantize_asymmetric_int8(X)
        w, x, scale = (w.int() - zw).reshape(W.shape), (x.int() - zx).reshape(X.shape), sw * sx
    else:
        w, x = W.to(DTYPE[ten]), X.to(DTYPE[ten])
    acc = torch.float32 if co_che == "mixed" else DTYPE[ten]
    tich = [(x[:, k, None] * w[None, :, k]).to(acc) for k in range(W.shape[1])]
    if co_che == "pairwise":
        while len(tich) > 1:
            tich = [tich[i] + tich[i + 1] if i + 1 < len(tich) else tich[i]
                    for i in range(0, len(tich), 2)]
        return tich[0].double()
    tong = torch.zeros(X.shape[0], W.shape[0], dtype=acc)
    bu = torch.zeros_like(tong)
    for p in tich:
        if co_che == "kahan":
            y = p - bu
            moi = tong + y
            bu = (moi - tong) - y
            tong = moi
        else:
            tong = tong + p
    return tong.double() * scale


def run_lop_fc(cfg, state, model_bytes):
    """Trả về mỗi phương án một dòng 7 cột cho ket_qua.csv, với bai_toan = "ma_tran:fc".

    sai_so = ||Y - Y_fp32|| / ||Y_fp32||; tỉ lệ nhãn trùng với FP32 nằm ở ghi_chu. Ảnh đánh giá là
    ảnh tổng hợp cố định theo cfg["seed"], nên tỉ lệ này không phải độ chính xác phân loại.
    """
    net = resnet18(weights=None)
    net.load_state_dict(state)
    net.eval()
    gen = torch.Generator().manual_seed(cfg["seed"])
    anh = torch.nn.functional.interpolate(
        torch.randn(cfg["lop_fc"]["so_anh"], 3, 7, 7, generator=gen), size=224, mode="bicubic")
    dac_trung = {}
    net.avgpool.register_forward_hook(lambda _m, _i, out: dac_trung.update(x=out.flatten(1)))
    with torch.no_grad():
        net(anh)
    W, b, X = state["fc.weight"], state["fc.bias"].double(), dac_trung["x"]
    chuan = (X @ W.T).double()
    nhan = (chuan + b).argmax(1)
    so_luong = torch.get_num_threads()
    torch.set_num_threads(1)  # phép tính nhỏ: nhiều luồng làm thời gian đo dao động mạnh
    rows = []
    for method in cfg["methods"]:
        Y = nhan_ma_tran(W, X, method)
        giay, _, _ = measure_time(nhan_ma_tran, W, X, method, warmup=cfg["experiment"]["warmup"],
                                  n_repeats=cfg["experiment"]["n_repeats"])
        trung = float(((Y + b).argmax(1) == nhan).double().mean())
        dtype = DTYPE.get(method.split("_")[1], torch.int8)
        rows.append(dict(phuong_an=method, bai_toan="ma_tran:fc", kich_co=W.shape[1],
                         sai_so=float((Y - chuan).norm() / chuan.norm()), thoi_gian_s=giay,
                         bo_nho_byte=model_bytes[dtype],
                         ghi_chu=f"{cfg['owners'][method]}; nhan_trung_FP32={trung:.4f}; {len(X)} anh "
                                 f"tong hop; seed={cfg['seed']}; bo_nho_byte=dung luong tep mo hinh"))
    torch.set_num_threads(so_luong)
    return rows
