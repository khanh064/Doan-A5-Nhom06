import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
import numpy as np
import csv


_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#1b4f72", "#b03a2e",
]


def _method_style(method: str, idx: int) -> tuple[str, str]:
    """Trả về (màu, marker) riêng biệt cho từng phương án."""
    color = _PALETTE[idx % len(_PALETTE)]
    if method.startswith("naive"):
        marker = "o"
    elif method.startswith("mixed"):
        marker = "s"
    elif method.startswith("pairwise"):
        marker = "^"
    elif method.startswith("kahan"):
        marker = "D"
    else:
        marker = "x"
    return color, marker


def err_plot(rows: list[dict], out_path: Path | str) -> None:
    """Vẽ trung vị sai số tương đối theo N (log-log), kèm khoảng bootstrap 95% của trung vị.

    `rows` là các dòng của khoang_tin_cay.csv.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    grouped = {}
    for row in rows:
        method = str(row["phuong_an"])
        size = float(row["kich_co"])
        grouped.setdefault(method, []).append(
            (size, float(row["trung_vi"]), float(row["ci_boot_trung_vi_duoi"]),
             float(row["ci_boot_trung_vi_tren"])))

    for idx, (method, pairs) in enumerate(grouped.items()):
        pairs.sort(key = lambda p: p[0])
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        color, marker = _method_style(method, idx)
        ax.plot(xs, ys, marker=marker, color=color, label=method)
        ax.fill_between(xs, [p[2] for p in pairs], [p[3] for p in pairs], color=color, alpha=0.10, linewidth=0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kích cỡ N")
    ax.set_ylabel("Sai số tương đối")
    ax.set_title("Trung vị sai số trên 10 hạt giống (dải mờ: bootstrap 95% của trung vị)", fontsize=11)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=8.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

def time_plot(rows: list[dict], out_path: Path | str) -> None:
    """Ve do thi thoi gian chay tang theo kich co N tren thang log-log"""
    fig, ax = plt.subplots(figsize=(8, 5))

    grouped = {}
    for row in rows:
        method = str(row["phuong_an"])
        run_time = float(row["thoi_gian_s"])
        size = float(row["kich_co"])
        grouped.setdefault(method, []).append((size, run_time))

    for idx, (method, pairs) in enumerate(grouped.items()):
        pairs.sort(key = lambda p: p[0])
        xs = np.array([p[0] for p in pairs], dtype = float)
        ys = np.array([p[1] for p in pairs], dtype = float)
        color, marker = _method_style(method, idx)

        if len(set(xs)) < 2:
            ax.plot(xs, ys, marker=marker, color=color, label=method)
            continue
        log_xs, log_ys = np.log(xs), np.log(ys)
        slope, intercept = np.polyfit(log_xs, log_ys, 1)

        line = ax.plot(xs, ys, marker = marker, color = color, label = f"{method} (dốc = {slope:.2f})")[0]
        ax.plot(xs, np.exp(intercept + slope * log_xs), linestyle = "--", alpha = 0.6, color = line.get_color())

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kích cỡ N")
    ax.set_ylabel("Thời gian (s)")
    ax.set_title("Thời gian chạy theo kích cỡ N")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=8.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

def adversarial_plot(rows: list[dict], out_path: Path | str) -> None:
    """Bieu do ngang do bac sai so cua cac phuong an"""
    methods = []
    errs = []
    colors = []

    for row in rows:
        case = row["bai_toan"].split(":")[-1]
        methods.append(f"{row['phuong_an']} ({case})")
        err = float(row["sai_so"])
        if np.isfinite(err):
            errs.append(max(err, 1e-16))
            colors.append("tab:blue")
        else:
            errs.append(np.inf)
            colors.append("tab:red")

    # inf không có độ dài thật: vẽ dài hơn mọi thanh hữu hạn và ghi nhãn "inf"
    finite_max = max((e for e in errs if np.isfinite(e)), default=1.0)
    inf_len = finite_max * 100
    lengths = [e if np.isfinite(e) else inf_len for e in errs]

    fig, ax = plt.subplots(figsize=(8, max(5, len(methods) * 0.32)))
    ax.barh(methods, lengths, color=colors)
    for i, e in enumerate(errs):
        if not np.isfinite(e):
            ax.text(inf_len * 1.5, i, "inf", va="center", color="tab:red", fontweight="bold")
    ax.legend(handles=[Patch(color="tab:blue", label="Sai số hữu hạn"),
                       Patch(color="tab:red", label="Tràn số (inf), độ dài quy ước")],
              loc="upper center", bbox_to_anchor=(0.4, -0.07), ncol=2, frameon=False)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1e-17, inf_len * 100)
    ax.set_xlabel("Sai số (thang log)")
    ax.set_title("So sánh sai số trong thí nghiệm nghịch")
    ax.grid(True, axis="x", which="both", linestyle="--", alpha=0.5)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

def generate_all(results_dir: str | Path = "results", *, csv_path: str | Path | None = None) -> None:
    """Đọc ket_qua.csv và khoang_tin_cay.csv rồi xuất các hình .png vào results_dir."""
    rdir = Path(results_dir)
    csv_path = Path(csv_path) if csv_path is not None else rdir / "ket_qua.csv"
    with csv_path.open("r", encoding = "utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    ci_path = rdir / "khoang_tin_cay.csv"
    intervals = []
    if ci_path.exists():
        with ci_path.open("r", encoding="utf-8", newline="") as f:
            intervals = list(csv.DictReader(f))
    large = [r for r in rows if "large" in r["bai_toan"].lower()]
    adv = [r for r in rows if "adversarial" in r["bai_toan"].lower()]

    if intervals:
        err_plot(intervals, rdir / "sai_so_theo_N.png")
    if large:
        time_plot(large, rdir / "thoi_gian_log_log.png")
    if adv:
        adversarial_plot(adv, rdir / "thi_nghiem_nghich.png")
