# -*- coding: utf-8 -*-
"""3.3 数据分析 —— 雷达 PPI 数据集（仅训练集）。

只读取 dataset/split_32/train.npy（验证集/测试集不参与任何分布估计），完成三类统计：
  1. 空间相关性（极坐标场口径，不做站点两两相关）：
     方位向(环形)/距离向邻域自相关衰减、分距离层方位自相关、首尾环形对接相关、通道间皮尔逊相关；
  2. 时间周期性：分段连续风速序列 FFT，周期(h)轴功率谱，标注可分辨周期上限与趋势项峰；
  3. 缺失分布：方位列 / 距离门有效率，连续缺失段长度统计与典型缺失形态示意。

输出（vis/out/data_analysis/）：
  fig3_radar_spatial_corr.png/.pdf/.svg
  fig4_radar_time_fft.png/.pdf/.svg
  fig5_radar_missing.png/.pdf/.svg
  radar_spatial_corr.csv / radar_time_fft.csv / radar_missing_summary.csv
  radar_data_summary.json

用法：
  D:\\software\\Anaconda\\envs\\gan\\python.exe vis/data_analysis_radar.py
  python vis/data_analysis_radar.py --train dataset/split_32/train.npy
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "vis", "out", "data_analysis")

# 物理通道（与 untils/data.py PHYS_CHANNELS=4 对齐）
CH_NAMES = ["V (径向风速)", "CNR", "SW", "Skew"]
CH_SHORT = ["V", "CNR", "SW", "Skew"]
# 实测单层帧间隔：config 口径 ≈ 9 min/帧（原始扫描配置 5 min）。
# 周期折算按此间隔；脚本同时在汇总里记录该假设，便于复核。
FRAME_INTERVAL_MIN = 9.0
BAD_RAYS = [73, 74, 75]

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "Times New Roman", "SimHei"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 12,
})


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def load_train(path):
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 4:
        raise ValueError(f"训练集必须为 [T,H,W,C]，当前 {arr.shape}")
    T, H, W, C = arr.shape
    phys = arr[..., :4]
    obs = (arr[..., 7] > 0.5) & (arr[..., 8] > 0.5)
    phys_ok = np.isfinite(phys).all(axis=-1)
    valid = obs & phys_ok
    return arr, phys, valid, (T, H, W, C)


def continuous_segments(valid_frame):
    """把连续有效帧切成段；返回 (start, stop) 左闭右开列表。"""
    idx = np.where(valid_frame)[0]
    if len(idx) == 0:
        return []
    segs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == p + 1:
            p = i
        else:
            segs.append((int(s), int(p) + 1))
            s = p = i
    segs.append((int(s), int(p) + 1))
    return segs


# --------------------------------------------------------------------------- #
# 1. 空间相关性
# --------------------------------------------------------------------------- #
def neighbor_autocorr(v, valid, max_lag=12):
    """沿方位向(W, 环形)与距离向(H, 线性)的全场邻域自相关，lag=0..max_lag。

    只在两帧像素同时有效处取皮尔逊相关；坏射线列由 valid 掩码自然剔除。
    """
    T, H, W = v.shape
    az_corr, rg_corr = [], []
    for lag in range(0, max_lag + 1):
        if lag == 0:
            x, y, m = v, v, valid
        else:
            x = v
            y = np.roll(v, -lag, axis=2)
            m = valid & np.roll(valid, -lag, axis=2)
        az_corr.append(_pearson(x[m], y[m]))

        if lag == 0:
            x, y, m = v, v, valid
        else:
            x = v[:, :-lag, :]
            y = v[:, lag:, :]
            m = valid[:, :-lag, :] & valid[:, lag:, :]
        rg_corr.append(_pearson(x[m], y[m]))
    return np.array(az_corr), np.array(rg_corr)


def circular_edge_corr(v, valid):
    """方位首尾环形对接相关：第 0 列 vs 第 W-1 列（证明方位是周期结构）。"""
    x = v[..., 0]
    y = v[..., -1]
    m = valid[..., 0] & valid[..., -1]
    return _pearson(x[m], y[m])


def layer_azimuth_autocorr(v, valid, n_layers=3, max_lag=6):
    """按距离近/中/远三层分别算方位向邻域自相关，看空间连续性是否随距离衰减。"""
    T, H, W = v.shape
    edges = np.linspace(0, H, n_layers + 1).astype(int)
    out = []
    for k in range(n_layers):
        h0, h1 = edges[k], edges[k + 1]
        vl, ml = v[:, h0:h1, :], valid[:, h0:h1, :]
        corr = []
        for lag in range(0, max_lag + 1):
            if lag == 0:
                x, y, m = vl, vl, ml
            else:
                x = vl
                y = np.roll(vl, -lag, axis=2)
                m = ml & np.roll(ml, -lag, axis=2)
            corr.append(_pearson(x[m], y[m]))
        out.append(np.array(corr))
    return out


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 30:
        return np.nan
    xc, yc = x - x.mean(), y - y.mean()
    denom = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    if denom < 1e-12:
        return np.nan
    return float((xc * yc).sum() / denom)


def channel_corr(phys, valid, sample=40000, seed=0):
    """前 4 物理通道在共同有效像素上的皮尔逊相关矩阵。"""
    T, H, W, _ = phys.shape
    m = valid.reshape(-1)
    idx_all = np.where(m)[0]
    rng = np.random.default_rng(seed)
    if len(idx_all) > sample:
        idx_all = rng.choice(idx_all, sample, replace=False)
    flat = phys.reshape(-1, 4)
    x = flat[idx_all]
    n = x.shape[0]
    corr = np.full((4, 4), np.nan)
    for i in range(4):
        for j in range(4):
            corr[i, j] = _pearson(x[:, i], x[:, j])
    return corr, n


def spatial_analysis(phys, valid, out_dir):
    v = phys[..., 0]
    max_lag = 12
    az_c, rg_c = neighbor_autocorr(v, valid, max_lag)
    edge_r = circular_edge_corr(v, valid)
    layer_corr = layer_azimuth_autocorr(v, valid, n_layers=3, max_lag=6)
    layer_names = ["近距层", "中距层", "远距层"]

    corr_mat, n_sample = channel_corr(phys, valid)

    # 落 CSV
    with open(os.path.join(out_dir, "radar_spatial_corr.csv"), "w", encoding="utf-8") as f:
        f.write("lag,azimuth_autocorr,range_autocorr\n")
        for lag, a, r in zip(range(max_lag + 1), az_c, rg_c):
            f.write(f"{lag},{a:.4f},{r:.4f}\n")
        f.write(f"\ncircular_edge_corr (az col0 vs col{valid.shape[2]-1}),{edge_r:.4f}\n")
        f.write("\nlayer_azimuth_autocorr\n")
        f.write("lag," + ",".join(layer_names) + "\n")
        for lag in range(len(layer_corr[0])):
            f.write(f"{lag}," + ",".join(f"{c[lag]:.4f}" for c in layer_corr) + "\n")
        f.write("\nchannel_pearson_corr\n")
        f.write("," + ",".join(CH_SHORT) + "\n")
        for i, name in enumerate(CH_SHORT):
            f.write(name + "," + ",".join(f"{corr_mat[i, j]:.4f}" for j in range(4)) + "\n")

    # 出图：(a) 全场方位/距离邻域自相关衰减；(b) 分层方位自相关；(c) 通道相关热图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    lags = np.arange(max_lag + 1)
    ax.plot(lags, az_c, "-o", color="#1F77B4", lw=2, ms=5, label="方位向（环形邻接）")
    ax.plot(lags, rg_c, "-s", color="#D62728", lw=2, ms=5, label="距离向")
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_xlabel("邻域间隔（方位射线 / 距离门）")
    ax.set_ylabel("风速自相关系数")
    ax.set_title("(a) 全场邻域自相关随间隔衰减")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(frameon=True, edgecolor="#CCCCCC")

    ax = axes[1]
    ll = np.arange(len(layer_corr[0]))
    layer_colors = ["#2CA02C", "#FF7F0E", "#9467BD"]
    for name, c, col in zip(layer_names, layer_corr, layer_colors):
        ax.plot(ll, c, "-o", lw=1.8, ms=5, color=col, label=name)
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_xlabel("方位向邻域间隔（射线）")
    ax.set_ylabel("风速自相关系数")
    ax.set_title("(b) 分距离层方位自相关")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(frameon=True, edgecolor="#CCCCCC")

    ax = axes[2]
    im = ax.imshow(corr_mat, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(4)); ax.set_xticklabels(CH_SHORT)
    ax.set_yticks(range(4)); ax.set_yticklabels(CH_SHORT)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{corr_mat[i, j]:.2f}", ha="center", va="center",
                    color="black" if abs(corr_mat[i, j]) < 0.6 else "white", fontsize=11)
    ax.set_title("(c) 物理通道皮尔逊相关矩阵")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out_dir, f"fig3_radar_spatial_corr.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_sample_channel_corr": int(n_sample),
        "azimuth_autocorr_lag1": _round(az_c[1]),
        "range_autocorr_lag1": _round(rg_c[1]),
        "azimuth_autocorr_lag4": _round(az_c[4]),
        "range_autocorr_lag4": _round(rg_c[4]),
        "azimuth_circular_edge_corr": _round(edge_r),
        "layer_azimuth_autocorr_lag1": [_round(c[1]) for c in layer_corr],
        "channel_corr": {
            f"{CH_SHORT[i]}-{CH_SHORT[j]}": _round(corr_mat[i, j])
            for i in range(4) for j in range(i + 1, 4)
        },
    }
    return summary


def _round(x, nd=4):
    return None if not np.isfinite(x) else round(float(x), nd)


# --------------------------------------------------------------------------- #
# 2. 时间周期性（FFT）
# --------------------------------------------------------------------------- #
def temporal_analysis(phys, valid, out_dir, dt_min=FRAME_INTERVAL_MIN):
    v = phys[..., 0]
    T = v.shape[0]
    frame_valid = valid.mean(axis=(1, 2)) > 0.5
    segs = continuous_segments(frame_valid)

    # 每段：全局风增速序列（有效像素均值），段内短缺口线性插值，去均值 + Hann 窗
    seg_series, seg_lens = [], []
    for s, e in segs:
        seg = v[s:e]
        m = valid[s:e]
        series = np.array([
            seg[t][m[t]].mean() if m[t].sum() > 0 else np.nan
            for t in range(seg.shape[0])
        ])
        series = _interp_nan(series)
        if len(series) >= 8:
            seg_series.append(series)
            seg_lens.append(len(series))

    # 各段 rFFT 功率按段平均；短段零填充到统一长度 N_fft
    N_fft = max(len(s) for s in seg_series) if seg_series else 1
    win_acc = np.zeros(N_fft // 2 + 1)
    n_seg = 0
    freqs = np.fft.rfftfreq(N_fft, d=dt_min / 60.0)  # 单位：h^-1
    for series in seg_series:
        n = len(series)
        x = series - series.mean()
        x *= np.hanning(n)
        pad = np.zeros(N_fft)
        pad[:n] = x
        X = np.fft.rfft(pad)
        win_acc += np.abs(X) ** 2
        n_seg += 1
    power = win_acc / max(n_seg, 1)
    power_db = 10 * np.log10(power + 1e-12)

    # 最长可分辨周期 = 最长连续段跨度；超过该跨度的低频峰只作趋势项，不作周期结论
    span_h = max(seg_lens) * dt_min / 60.0
    period = np.full_like(freqs, np.inf, dtype=float)
    nz = freqs > 0
    period[nz] = 1.0 / freqs[nz]

    # 主导峰（剔除直流）；flag: 周期是否在可分辨范围内
    order = np.argsort(power[1:])[::-1]
    top = []
    for k in order[:5]:
        f = freqs[k + 1]
        ph = float(1.0 / f) if f > 0 else np.inf
        top.append({
            "freq_h": round(float(f), 4),
            "period_h": None if not np.isfinite(ph) else round(ph, 2),
            "power": round(float(power[k + 1]), 4),
            "resolvable": bool(np.isfinite(ph) and ph <= span_h * 0.9),
        })

    # 落 CSV
    with open(os.path.join(out_dir, "radar_time_fft.csv"), "w", encoding="utf-8") as f:
        f.write("freq_h,period_h,power,power_db,resolvable\n")
        for k in range(len(freqs)):
            ph = "" if freqs[k] <= 0 else round(1.0 / freqs[k], 2)
            res = "" if freqs[k] <= 0 else bool(np.isfinite(1.0 / freqs[k]) and 1.0 / freqs[k] <= span_h * 0.9)
            f.write(f"{freqs[k]:.5f},{ph},{power[k]:.6f},{power_db[k]:.3f},{res}\n")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    longest = max(seg_series, key=len)
    t_min = np.arange(len(longest)) * dt_min
    ax.plot(t_min / 60.0, longest, color="#1F77B4", lw=1.8)
    ax.set_xlabel("时间 (h)")
    ax.set_ylabel("区域平均径向风速 (m/s)")
    ax.set_title(f"(a) 最长连续段风速序列（{len(longest)} 帧，{span_h:.1f} h）")
    ax.grid(True, ls="--", alpha=0.35)

    ax = axes[1]
    mask_p = freqs > 0
    ax.plot(period[mask_p], power[mask_p], color="#D62728", lw=1.8)
    ax.axvline(span_h, color="#888", ls="--", lw=1.2,
               label=f"最长可分辨周期 {span_h:.1f} h")
    for p in top[:3]:
        if p["period_h"] is None:
            continue
        ax.axvline(p["period_h"], color="#BBB", ls=":", lw=1)
        tag = f"{p['period_h']} h" if p["resolvable"] else f"{p['period_h']} h*"
        ax.annotate(tag, (p["period_h"], p["power"]),
                    textcoords="offset points", xytext=(4, 6), fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("周期 (h)")
    ax.set_ylabel("平均功率谱幅值")
    ax.set_title("(b) 风速序列 FFT 功率谱")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(frameon=True, edgecolor="#CCCCCC", fontsize=10)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out_dir, f"fig4_radar_time_fft.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "frame_interval_min": dt_min,
        "n_frames_total": int(T),
        "n_continuous_segments": int(n_seg),
        "segment_lengths": seg_lens,
        "segment_length_max": int(max(seg_lens)) if seg_lens else 0,
        "max_resolvable_period_h": round(span_h, 2),
        "dominant_peaks": top,
        "note": "带 * 的峰周期超出最长连续段跨度，属低频趋势项，不作为可分辨周期；"
                "雷达序列时长有限，不判定 24h 昼夜节律。",
    }
    return summary


def _interp_nan(s):
    s = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s)
    if ok.all():
        return s
    if not ok.any():
        return np.zeros_like(s)
    idx = np.arange(len(s))
    s[~ok] = np.interp(idx[~ok], idx[ok], s[ok])
    return s


# --------------------------------------------------------------------------- #
# 3. 缺失分布
# --------------------------------------------------------------------------- #
def missing_analysis(phys, valid, out_dir):
    T, H, W = valid.shape
    miss = ~valid

    az_rate = miss.mean(axis=(0, 1))          # 每个方位列的缺失比例
    rg_rate = miss.mean(axis=(0, 2))          # 每个距离门的缺失比例
    frame_rate = miss.mean(axis=(1, 2))      # 每帧缺失比例

    # 坏射线列是硬件固定缺失，逐帧形态统计时剔除，避免整列楔把连续段长度撑到满圈；
    # 全 NaN / 近全 NaN 隔离帧（跨天、切分空隙）同样不计入单帧缺失形态。
    bad = np.zeros(W, dtype=bool)
    bad[BAD_RAYS] = True
    active_frame = frame_rate < 0.5

    # 逐帧连续缺失段统计：高覆盖方位列（>=80% 距离门缺）视为方位楔，
    # 高覆盖距离行（>=80% 方位缺）视为距离条；连通块面积单独统计。
    ray_run_len, gate_run_len, block_area = [], [], []
    for t in range(T):
        if not active_frame[t]:
            continue
        m = miss[t].copy()
        m[:, bad] = False
        if m.sum() == 0:
            continue
        # 方位向：列内缺失覆盖 >=80% 距离门记为方位楔
        col_all = m.mean(axis=0) >= 0.8
        ray_run_len += _runs(col_all)
        # 距离向：行内缺失覆盖 >=80% 方位记为距离条
        row_all = m.mean(axis=1) >= 0.8
        gate_run_len += _runs(row_all)
        # 连通块面积（4 连通，逐帧 BFS，H×W 不大）
        block_area += _block_areas(m)

    overall_miss = float(miss.mean())
    active_miss = float(miss[active_frame].mean())

    summary = {
        "overall_missing_rate": round(overall_miss, 4),
        "active_frame_missing_rate": round(active_miss, 4),
        "n_active_frames": int(active_frame.sum()),
        "n_gap_frames": int((~active_frame).sum()),
        "frame_missing_rate": {
            "mean": round(float(frame_rate.mean()), 4),
            "median": round(float(np.median(frame_rate)), 4),
            "p90": round(float(np.percentile(frame_rate, 90)), 4),
            "max": round(float(frame_rate.max()), 4),
        },
        "azimuth_column_missing": {
            "worst_columns": [int(c) for c in np.argsort(az_rate)[-6:][::-1]],
            "worst_rates": [round(float(x), 4) for x in np.sort(az_rate)[-6:][::-1]],
            "bad_rays": BAD_RAYS,
        },
        "range_gate_missing": {
            "worst_gates": [int(r) for r in np.argsort(rg_rate)[:5]],
            "worst_rates": [round(float(x), 4) for x in np.sort(rg_rate)[:5]],
        },
        "continuous_missing": {
            "azimuth_wedge_length_runs": _dist(ray_run_len),
            "range_strip_length_runs": _dist(gate_run_len),
            "block_area_cells": _dist(block_area),
        },
    }

    # 落 CSV：方位列 / 距离门有效率
    with open(os.path.join(out_dir, "radar_missing_summary.csv"), "w", encoding="utf-8") as f:
        f.write("section,index,missing_rate,valid_rate\n")
        for i, r in enumerate(az_rate):
            f.write(f"azimuth,{i},{r:.4f},{1 - r:.4f}\n")
        for i, r in enumerate(rg_rate):
            f.write(f"range_gate,{i},{r:.4f},{1 - r:.4f}\n")

    # 出图：有效率剖面 + 两帧典型缺失形态
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    ax = axes[0]
    ax.plot(range(W), 1 - az_rate, color="#1F77B4", lw=1.6, label="方位列有效率")
    ax.plot(range(H), 1 - rg_rate, color="#D62728", lw=1.6, label="距离门有效率")
    ax.set_xlabel("网格序号（前 125 方位 / 前 85 距离门）")
    ax.set_ylabel("有效观测比例")
    ax.set_title("(a) 各位置有效观测比例")
    ax.set_ylim(0, 1.02)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(frameon=True, edgecolor="#CCCCCC")

    # 挑两帧：一帧点状/零散缺失，一帧结构楔/区域缺失（均为有效观测帧）
    cand = np.where(active_frame & (frame_rate > 0.05))[0]
    frame_ids = []
    if len(cand):
        frame_ids.append(int(cand[np.argmax(frame_rate[cand])]))
    light = np.where(active_frame & (frame_rate > 0.01) & (frame_rate < 0.2))[0]
    if len(light):
        frame_ids.append(int(light[np.argmin(frame_rate[light])]))
    if not frame_ids:
        frame_ids = [int(np.where(active_frame)[0][0])]

    panel_tags = ["(b)", "(c)"]
    for ax, fid, tag in zip(axes[1:], frame_ids[:2], panel_tags):
        m = miss[fid].copy()
        m[:, bad] = False
        ax.imshow(m, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"{tag} 帧 {fid} 缺失形态（缺失率 {frame_rate[fid]:.1%}）")
        ax.set_xlabel("方位"); ax.set_ylabel("距离门")

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out_dir, f"fig5_radar_missing.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    return summary


def _runs(binary):
    """返回一维布尔序列中 True 连续段的长度列表。"""
    out, n = [], 0
    for b in binary:
        if b:
            n += 1
        elif n > 0:
            out.append(n); n = 0
    if n > 0:
        out.append(n)
    return out


def _block_areas(m):
    """4 连通缺失块面积（BFS）。"""
    H, W = m.shape
    seen = np.zeros_like(m, dtype=bool)
    areas = []
    for i in range(H):
        for j in range(W):
            if m[i, j] and not seen[i, j]:
                stack = [(i, j)]
                seen[i, j] = True
                area = 0
                while stack:
                    ci, cj = stack.pop()
                    area += 1
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < H and 0 <= nj < W and m[ni, nj] and not seen[ni, nj]:
                            seen[ni, nj] = True
                            stack.append((ni, nj))
                areas.append(area)
    return areas


def _dist(x):
    if not x:
        return {"count": 0}
    a = np.asarray(x, dtype=float)
    return {
        "count": int(len(a)),
        "mean": round(float(a.mean()), 2),
        "median": round(float(np.median(a)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "max": round(float(a.max()), 2),
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(ROOT, "dataset", "split_32", "train.npy"))
    ap.add_argument("--dt-min", type=float, default=FRAME_INTERVAL_MIN,
                    help="帧间隔（分钟），用于 FFT 周期折算")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    arr, phys, valid, shape = load_train(args.train)
    T, H, W, C = shape
    print(f"[info] 训练集 shape={shape}  整体有效率={valid.mean():.3f}")

    spatial = spatial_analysis(phys, valid, OUT_DIR)
    temporal = temporal_analysis(phys, valid, OUT_DIR, dt_min=args.dt_min)
    missing = missing_analysis(phys, valid, OUT_DIR)

    summary = {
        "dataset": "radar_PPI",
        "train_npy": os.path.relpath(args.train, ROOT).replace("\\", "/"),
        "shape": list(shape),
        "frame_interval_min": args.dt_min,
        "spatial": spatial,
        "temporal": temporal,
        "missing": missing,
    }
    with open(os.path.join(OUT_DIR, "radar_data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== 空间相关性 =====")
    print(f"方位向 lag1 自相关: {spatial['azimuth_autocorr_lag1']}  "
          f"距离向 lag1: {spatial['range_autocorr_lag1']}")
    print(f"方位向 lag4: {spatial['azimuth_autocorr_lag4']}  "
          f"距离向 lag4: {spatial['range_autocorr_lag4']}")
    print("通道相关:", spatial["channel_corr"])

    print("\n===== 时间 FFT =====")
    print(f"连续段数: {temporal['n_continuous_segments']}  段长: {temporal['segment_lengths']}")
    for p in temporal["dominant_peaks"]:
        print(f"  峰: {p['period_h']} h @ {p['freq_h']} h^-1, 功率 {p['power']}")

    print("\n===== 缺失分布 =====")
    print(f"整体缺失率: {missing['overall_missing_rate']}")
    print(f"帧缺失率: {missing['frame_missing_rate']}")
    print(f"方位最差列: {missing['azimuth_column_missing']['worst_columns']} "
          f"{missing['azimuth_column_missing']['worst_rates']}")
    print(f"连续方位楔长度: {missing['continuous_missing']['azimuth_wedge_length_runs']}")
    print(f"缺失块面积: {missing['continuous_missing']['block_area_cells']}")

    print(f"\n[ok] 产物已保存到: {OUT_DIR}")


if __name__ == "__main__":
    main()
