# -*- coding: utf-8 -*-
"""方位向功率谱（真实数据版）：证明补全没有过度平滑。

数据全部来自 vis/data/：
  clean_test30.npy          完整真值（人工遮挡区里仍有真值，所以真值也能算谱）
  mask_test30.npy           人工结构楔形掩码（bool）
  valid_test30.npy          真实有效区（bool）
  ours_joint_test30.npy     Ours 联合训练补全
  compare_test30.npy        [M,69,85,125] 基线补全（**注意：基线的挖孔与我们不同源**，
                            见 出图数据需求清单.md 第七节，默认不叠加）

做法：对每个距离门行 h，在方位向（W 轴）上去均值 + Hann 窗做 rFFT，
功率按行平均得到 P(n)，n = 方位向波数（每圈循环数）。只统计"该行人工
遮挡点 >= min_gap 个"的行——否则这一行没测到补全；坏射线整列缺，先沿方位向
循环插值补齐，保证各行采样均匀。
各曲线按 P(n=1) 归一化，横轴 log n，附 -5/3 参考斜率。

输出 vis/out/psd_azimuth.{png,pdf,svg} 与 psd_summary.csv（高频/低频能量比）。

用法：
  python vis/psd.py
  python vis/psd.py --methods gain,dsaunet,biconvlstm --rate 0.30
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "vis", "data")
OUT_DIR = os.path.join(ROOT, "vis", "out")

LABELS = {
    "zero": "Zero-filling",
    "linear": "Linear interp",
    "knn": "KNN",
    "brits": "BRITS",
    "saits": "SAITS",
    "hess": "HESS",
    "biconvlstm": "Bi-ConvLSTM",
    "cgan": "CGAN (U-Net++)",
    "dsaunet": "DSA-UNet",
    "gain": "GAIN",
    "ours_joint": "PWGAIN-PRE (Ours)",
}
STYLES = {
    "clean": dict(color="black", lw=2.6, ls="-", zorder=6),
    "ours_joint": dict(color="#D62728", lw=2.4, ls="-", zorder=5),
    "gain": dict(color="#2CA02C", lw=1.8, ls="--", zorder=4),
    "dsaunet": dict(color="#1F77B4", lw=1.8, ls="-.", zorder=3),
    "biconvlstm": dict(color="#FF7F0E", lw=1.8, ls="--", zorder=2),
}


def load(name):
    return np.load(os.path.join(DATA_DIR, f"{name}.npy"))


def _fill_circular(x, min_finite=0.8):
    """沿方位向做循环插值补 NaN（坏射线是整列缺，直接丢掉整行会让样本几乎为空）。"""
    ok = np.isfinite(x)
    if ok.all():
        return x
    if ok.mean() < min_finite:
        return None
    idx = np.arange(x.size)
    known = idx[ok]
    known_ext = np.concatenate([known - x.size, known, known + x.size])
    vals_ext = np.tile(x[ok], 3)
    return np.interp(idx, known_ext, vals_ext)


def azimuth_spectrum(field, mask, min_gap=5, eps=1e-12):
    """返回 P(n)（n = 1..62）与参与统计的行数。

    只统计"该行人工遮挡点 >= min_gap"的行——否则这一行里没有补全结果可评。
    NaN（坏射线 / 真实缺测）先沿方位向循环插值补齐，保证各行采样均匀。
    """
    n_win, n_h, n_w = field.shape
    win = np.hanning(n_w)
    norm = np.sum(win ** 2)
    acc = np.zeros(n_w // 2 + 1)
    cnt = 0
    for w in range(n_win):
        for h in range(n_h):
            if int(mask[w, h].sum()) < min_gap:
                continue
            x = _fill_circular(field[w, h])
            if x is None:
                continue
            x = (x - x.mean()) * win
            X = np.fft.rfft(x)
            acc += (np.abs(X) ** 2) / (n_w * norm + eps)
            cnt += 1
    if cnt == 0:
        raise RuntimeError("没有可用行：检查 mask 的 min_gap 或 NaN 比例")
    return acc[1:] / cnt, cnt


def band_ratio(p, n, lo=(1, 5), hi=(9, 25)):
    """中高频 / 低频平均功率比，用来量化平滑程度（n>30 已接近噪声底，没有区分度）。"""
    lo_m = (n >= lo[0]) & (n <= lo[1])
    hi_m = (n >= hi[0]) & (n <= hi[1])
    return float(p[hi_m].mean() / (p[lo_m].mean() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.30)
    ap.add_argument("--ours", default="ours_joint",
                    help="Ours 的 npy 前缀。ours_joint=旧 recon 权重；"
                         "ours_joint_vfill=只填孔口径重训的权重（主结果）")
    ap.add_argument("--methods", default="",
                    help="要叠加的基线，逗号分隔；默认空（只画 GT 与 Ours）。"
                         "注意基线的挖孔与我们不同源，叠加只作参考。")
    ap.add_argument("--min-gap", type=int, default=5,
                    help="一行里至少多少个遮挡点才纳入统计")
    args = ap.parse_args()

    tag = f"test{int(round(args.rate * 100))}"
    clean = load(f"clean_{tag}")
    mask = load(f"mask_{tag}") > 0.5
    ours = load(f"{args.ours}_{tag}")
    print(f"[info] Ours 数据 = {args.ours}_{tag}.npy")
    comp = load(f"compare_{tag}")
    with open(os.path.join(DATA_DIR, "compare_methods.json"), encoding="utf-8") as f:
        methods = json.load(f)

    targets = [m.strip() for m in args.methods.split(",") if m.strip()]
    missing = [m for m in targets if m not in methods]
    if missing:
        raise ValueError(f"compare_methods.json 里没有 {missing}，可选: {methods}")
    if targets:
        # 基线是否与我们同一套挖孔：覆盖率低就会把真值混进曲线，必须先报警
        obs = load(f"observed_{tag}")
        mvalid = load(f"valid_{tag}") > 0.5
        reg = mask & mvalid
        cov = min(float((mvalid & (np.abs(comp[methods.index(m)] - obs) > 1e-6) & reg).sum())
                  / max(int(reg.sum()), 1) for m in targets)
        if cov < 0.90:
            print(f"[warn] 基线挖孔只覆盖我们 mask 的 {100 * cov:.1f}%，"
                  "叠加曲线里混有真值，不是公平对比（先跑 vis/check_mask_sync.py）")
        else:
            print(f"[ok] 基线挖孔覆盖我们 mask 的 {100 * cov:.1f}%，同源，可公平叠加")

    n_w = clean.shape[2]
    n = np.arange(1, n_w // 2 + 1)

    curves = {}
    p_gt, nrow = azimuth_spectrum(clean, mask, args.min_gap)
    curves["clean"] = p_gt
    p_ours, nrow_ours = azimuth_spectrum(ours, mask, args.min_gap)
    curves["ours_joint"] = p_ours
    for m in targets:
        curves[m] = azimuth_spectrum(comp[methods.index(m)], mask, args.min_gap)[0]

    print(f"统计行数：GT {nrow} / Ours {nrow_ours}（两套掩码口径需一致）")

    # 归一化到 P(n=1)，方便比较高频衰减
    norm_curves = {k: v / (v[0] + 1e-12) for k, v in curves.items()}

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "legend.fontsize": 12,
    })

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    order = ["clean", "ours_joint"] + targets
    for key in order:
        st = STYLES.get(key, dict(color="#7F7F7F", lw=1.6, ls="--"))
        label = "Ground Truth" if key == "clean" else LABELS.get(key, key)
        ax.plot(n, norm_curves[key], label=label, **st)

    # -5/3 参考斜率（贴着真值曲线，便于肉眼比较斜率）
    ref = norm_curves["clean"][0] * (n / n[0]) ** (-5.0 / 3.0)
    ax.plot(n, ref, color="#888888", lw=1.2, ls=":", zorder=1,
            label=r"Kolmogorov $-5/3$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Azimuthal wavenumber $n$ (cycles per revolution)")
    ax.set_ylabel(r"Normalized PSD  $P(n)\,/\,P(1)$")
    ax.set_xlim(n[0], n[-1])
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, edgecolor="#CCCCCC")
    ax.set_title("Azimuthal power spectrum of $V_r$ "
                 f"({int(round(args.rate * 100))}% missing)", pad=10)

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT_DIR, f"psd_azimuth.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[ok] 图已保存:", os.path.join(OUT_DIR, "psd_azimuth.png"))

    # 高频能量比：数越小越平滑
    rows = ["series,rows,high_band_ratio(n30-60/n1-8)"]
    for key in order:
        rows.append(f"{key},{nrow},{band_ratio(curves[key], n):.4f}")
    csv_path = os.path.join(OUT_DIR, "psd_summary.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("[ok] 高频/低频能量比:", csv_path)
    for key in order:
        print(f"  {key:12s} ratio={band_ratio(curves[key], n):.4f}")


if __name__ == "__main__":
    main()
