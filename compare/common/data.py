# -*- coding: utf-8 -*-
"""数据加载、归一化、构造 (输入窗口, 未来帧) 与人工遮挡。

每个窗口：
    x     : [Tin,H,W,C] 归一化，人工遮挡处置 0（经典补全方法的输入）
    x_cue : [Tin,H,W,C] 归一化，V 通道缺失区=cue 填充、其余通道缺失区=0
            （复现 train.py build_contextual_fusion 评估口径；深度方法/Ours 输入）
    clean : [Tin,H,W,C] 归一化，遮挡前的完整场（补全真值，仅 valid 处有意义）
    art   : [Tin,H,W]   人工结构楔遮挡（1=遮住，真值已知；只 target 帧非零）
    valid : [Tin,H,W]   真实有效区域（obs & rel）
    y     : [Tout,H,W,C] 未来帧原始值（预测目标）
    y_valid: [Tout,H,W]
"""
import numpy as np

from untils.data import make_obs_rel, Normalizer
from . import cfg
from .masks import (
    window_sector, window_seed, window_structural, window_train_structural, window_mixed_structural,
)

_NORM = None


def _load_raw(split):
    path = {
        "train": cfg.TRAIN_NPY,
        "val": cfg.VAL_NPY,
        "test": cfg.TEST_NPY,
    }[split]
    arr = np.load(path).astype(np.float32)
    # [FIX] 数据是 90×125，统一 crop 到 85×125（与 untils.data 的 ORI_H/ORI_W 一致）
    # 取前 85 行距离门；若需保留中间段可改为 arr[:, 3:88]
    if arr.shape[1] > 85:
        arr = arr[:, :85, :, :]
    obs, rel = make_obs_rel(arr, cfg.PHYS_CHANNELS)
    return arr[..., :cfg.PHYS_CHANNELS], obs, rel


def get_normalizer():
    """归一化器只在训练集上拟合一次，全局复用。"""
    global _NORM
    if _NORM is None:
        arr = np.load(cfg.TRAIN_NPY).astype(np.float32)
        # [FIX] 与 _load_raw 一致，crop 到 85×125
        if arr.shape[1] > 85:
            arr = arr[:, :85, :, :]
        obs, _ = make_obs_rel(arr, cfg.PHYS_CHANNELS)
        _NORM = Normalizer("minmax", 99.5, cfg.PHYS_CHANNELS).fit(
            arr, obs)
    return _NORM


def _cue_fill(clean, valid_w, art, target_t):
    """复现 train.py generate_contextual_cue + build_contextual_fusion(z=0)。

    clean [T,H,W,C] 归一化完整场; valid_w [T,H,W] 真实有效; art [T,H,W] 只 target 帧非零。
    - V 通道（通道0）：缺失区 = 时间轴上离 target_t 最近的有效帧 V 值（cue）
    - 其余通道：缺失区 = 0
    返回 [T,H,W,C]。
    """
    T, H, W = clean.shape[0], clean.shape[1], clean.shape[2]
    em = ((valid_w > 0.5) & (art < 0.5)).astype(np.float32)   # [T,H,W] 有效(未遮挡)
    v = clean[..., 0]                                          # [T,H,W] V

    # 每像素：最近有效帧下标 nt / 距离 md
    t_idx = np.arange(T, dtype=np.float32)
    dist = np.abs(t_idx[:, None, None] - float(target_t))
    dist = np.broadcast_to(dist, (T, H, W)).astype(np.float32).copy()
    dist[em < 0.5] = np.inf
    nt = np.argmin(dist, axis=0)                               # [H,W]
    md = np.min(dist, axis=0)                                  # [H,W]
    hc = np.isfinite(md)                                       # [H,W]
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    cue = np.where(hc, v[nt, rows, cols], 0.0)                 # [H,W]

    out = clean.copy()
    out[..., 0] = em * clean[..., 0] + (1.0 - em) * cue[None]  # V: cue 填充
    for c in range(1, clean.shape[-1]):                        # 其余通道缺失区=0
        out[..., c] = em * clean[..., c]
    return out.astype(np.float32)


def iter_windows(split, rate, limit=None):
    """逐窗口生成，避免一次性保留全量 x/x_cue/clean/y/valid。

    每个窗口的字段与 build_windows 完全相同。补全/推理只需要顺序访问时
    应优先使用本函数；训练需要随机访问才用 build_windows。
    """
    # [FIX] NaN 帧判断必须用原始 90 高数据（与主 SlidingWindowDataset 一致），
    # 否则 crop 掉后 5 行 NaN 后，有效窗口数会从 95 虚增到 180。
    _raw_path = {"train": cfg.TRAIN_NPY, "val": cfg.VAL_NPY, "test": cfg.TEST_NPY}[split]
    _raw_arr = np.load(_raw_path).astype(np.float32)
    frame_nan = ~np.isfinite(_raw_arr).all(axis=(1, 2, 3))  # [T] bool，原始 90 高判断
    del _raw_arr

    phys, obs, rel = _load_raw(split)
    valid = (obs * rel).astype(np.float32)

    norm = get_normalizer()
    clean_all = np.nan_to_num(phys, nan=0.0, posinf=0.0, neginf=0.0)
    xn = norm.transform(clean_all)

    t = phys.shape[0]
    n = t - cfg.INPUT_STEPS - cfg.PRED_STEPS + 1
    if limit is not None:
        n = min(n, int(limit))

    # [25d/多步] 剔除"历史帧含 NaN（切分隔离带）"的窗口，与主 SlidingWindowDataset 一致。
    if frame_nan.any():
        k = cfg.INPUT_STEPS
        cum = np.concatenate([[0], np.cumsum(frame_nan.astype(np.int64))])
        hist_nan = cum[k:] - cum[:-k]
        win_idx = np.where(hist_nan[:n] == 0)[0]
    else:
        win_idx = np.arange(n)

    for i in win_idx:
        b = i + cfg.INPUT_STEPS
        clean = xn[i:b].copy()
        if cfg.MASK_TYPE == "structural":
            art = window_train_structural(
                valid[i:b], rate, window_seed(split, rate, i),
                cfg.TARGET_FRAME)
        elif cfg.MASK_TYPE == "mixed":
            art = window_mixed_structural(
                valid[i:b], rate, window_seed(split, rate, i),
                cfg.TARGET_FRAME)
        else:
            art = window_sector(
                valid[i:b], rate, window_seed(split, rate, i))
        # [FIX P1-2] 缺失区与不可靠区统一置零，避免 rel==0 的杂波值泄露进基线输入
        em_w = (valid[i:b] > 0.5) & (art < 0.5)
        x = np.where(em_w[..., None], clean, 0.0).astype(np.float32)
        x_cue = _cue_fill(clean, valid[i:b], art, cfg.TARGET_FRAME)
        yield {
            "x": x,
            "x_cue": x_cue,
            "clean": clean.astype(np.float32),
            "art": art,
            "valid": valid[i:b],
            "y": phys[b:b + cfg.PRED_STEPS],
            "y_valid": valid[b:b + cfg.PRED_STEPS],
        }


def build_windows(split, rate, limit=None):
    return list(iter_windows(split, rate, limit))


def future_norm(window):
    """未来帧 V 的归一化值（预测器训练目标），[Tout,H,W]。"""
    norm = get_normalizer()
    y = np.nan_to_num(window["y"], nan=0.0, posinf=0.0, neginf=0.0)
    return norm.transform(y)[..., cfg.TARGET_CHANNEL].astype(np.float32)


def inverse_v(v_norm):
    """把归一化的 V 还原成物理单位（m/s）。"""
    norm = get_normalizer()
    lo, hi = float(norm.lo[0]), float(norm.hi[0])
    return (v_norm + 1.0) * 0.5 * (hi - lo) + lo