# -*- coding: utf-8 -*-
"""补全 / 预测指标：MAE、RMSE、MAPE、R²、W-HFF、CC。

- MAPE: 平均绝对百分比误差（物理单位、百分数），|truth|<=1e-6 的像素跳过。
- R²  : 决定系数，mask 区域全局计算，真值近零方差返回 nan，可为负。
- W-HFF (Wavelet High-Fidelity): 2D Haar DWT 后，三个高频子带 (LH/HL/HH)
  上 |pred - truth| 的均值。只统计 2x2 块四个像素全部落在 mask 内的子带系数，
  避免边界观测值污染。越低越好。
- CC  (Pearson Correlation Coefficient): mask 区域内 pred 与 truth 的皮尔逊相关；
  零方差（常数填充）返回 nan。
输入均为 [T,H,W]，且应为物理单位（MAPE 依赖物理量纲）。
"""
import numpy as np


def mae_rmse(pred, target, mask):
    m = mask > 0.5
    p = pred[m].astype(np.float64)
    t = target[m].astype(np.float64)
    if p.size == 0:
        return float("nan"), float("nan")
    e = p - t
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))


def _haar2d(x):
    """单层 Haar DWT，x [H,W] -> (LL, LH, HL, HH)，尺寸 ceil(H/2) x ceil(W/2)。

    奇数尺寸最后一行/列被丢弃。
    """
    a = x[0::2, 0::2].astype(np.float64)
    b = x[0::2, 1::2].astype(np.float64)
    c = x[1::2, 0::2].astype(np.float64)
    d = x[1::2, 1::2].astype(np.float64)
    # 对齐到最小偶数尺寸
    h = min(a.shape[0], b.shape[0], c.shape[0], d.shape[0])
    w = min(a.shape[1], b.shape[1], c.shape[1], d.shape[1])
    a, b, c, d = a[:h, :w], b[:h, :w], c[:h, :w], d[:h, :w]
    LL = (a + b + c + d) / 2.0
    LH = (a - b + c - d) / 2.0
    HL = (a + b - c - d) / 2.0
    HH = (a - b - c + d) / 2.0
    return LL, LH, HL, HH


def whff(pred, target, mask):
    """小波高频保真度：Haar DWT 高频子带误差。

    只统计 2x2 块四个像素全部落在 mask 内的子带系数。
    """
    m = mask > 0.5
    errs = []
    for i in range(pred.shape[0]):
        mp = m[i]
        _, Lp_p, Hp_p, HH_p = _haar2d(pred[i])
        _, Lp_t, Hp_t, HH_t = _haar2d(target[i])
        # mask 下采样：要求 2x2 块全在 mask 内
        ma = mp[0::2, 0::2]
        mb = mp[0::2, 1::2]
        mc = mp[1::2, 0::2]
        md = mp[1::2, 1::2]
        h = min(ma.shape[0], mb.shape[0], mc.shape[0], md.shape[0])
        w = min(ma.shape[1], mb.shape[1], mc.shape[1], md.shape[1])
        msub = ma[:h, :w] & mb[:h, :w] & mc[:h, :w] & md[:h, :w]
        if not msub.any():
            continue
        e = (np.abs(Lp_p[:h, :w] - Lp_t[:h, :w])
             + np.abs(Hp_p[:h, :w] - Hp_t[:h, :w])
             + np.abs(HH_p[:h, :w] - HH_t[:h, :w]))[msub]
        errs.append(e)
    if not errs:
        return float("nan")
    errs = np.concatenate(errs)
    return float(np.mean(errs))


def cc(pred, target, mask):
    """Pearson 相关系数（mask 区域内）；零方差返回 nan。"""
    m = mask > 0.5
    p = pred[m].astype(np.float64)
    t = target[m].astype(np.float64)
    if p.size == 0:
        return float("nan")
    p0 = p - p.mean()
    t0 = t - t.mean()
    denom = np.sqrt((p0 ** 2).sum() * (t0 ** 2).sum())
    if denom < 1e-8:
        return float("nan")
    return float((p0 * t0).sum() / denom)


def mape(pred, target, mask):
    """平均绝对百分比误差（百分数）。物理单位输入；|truth|<=1e-6 的像素跳过。"""
    m = mask > 0.5
    p = pred[m].astype(np.float64)
    t = target[m].astype(np.float64)
    if p.size == 0:
        return float("nan")
    safe = np.abs(t) > 1e-6
    if not safe.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(p[safe] - t[safe]) / np.abs(t[safe])))


def r2(pred, target, mask):
    """决定系数 R²（mask 区域全局）；真值近零方差返回 nan，可为负。"""
    m = mask > 0.5
    p = pred[m].astype(np.float64)
    t = target[m].astype(np.float64)
    if p.size == 0:
        return float("nan")
    ss_res = float(((p - t) ** 2).sum())
    ss_tot = float(((t - t.mean()) ** 2).sum())
    if ss_tot < 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def all_metrics(pred, target, mask):
    mae, rmse = mae_rmse(pred, target, mask)
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape(pred, target, mask),
            "R2": r2(pred, target, mask),
            "W-HFF": whff(pred, target, mask),
            "CC": cc(pred, target, mask)}
