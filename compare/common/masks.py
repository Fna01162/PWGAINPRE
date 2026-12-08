# -*- coding: utf-8 -*-
"""扇区遮挡掩码生成。

扇区 = 一段连续的方位射线（W 维，列），方位向首尾相接，所以射线按循环取。
这对应真实的硬件坏射线（BAD_RAYS），比随机撒像素更贴近实际。
掩码只落在真实有效区域上，按目标缺失率校准，固定随机种子并缓存到 npy。
"""
import numpy as np

from . import cfg


def _wrap_cols(start, n, width):
    return (np.arange(n) + start) % width


def _one_frame(allowed, rate, rng):
    """在单帧 allowed 上生成连续射线扇区，尽量逼近 rate。"""
    h, w = allowed.shape
    ray_counts = allowed.sum(axis=0).astype(np.float64)
    total = ray_counts.sum()
    if total <= 0:
        return np.zeros((h, w), np.float32)

    target = rate * total
    best = None
    for _ in range(40):
        start = int(rng.integers(0, w))
        order = _wrap_cols(start, w, w)
        cum = np.cumsum(ray_counts[order])
        k = int(np.searchsorted(cum, target) + 1)
        k = max(1, min(k, w))
        m = np.zeros((h, w), np.float32)
        m[:, order[:k]] = 1.0
        m *= allowed
        got = float(m.sum())
        if best is None or abs(got - target) < abs(best[1] - target):
            best = (m, got)
        if abs(got - target) <= max(1.0, 0.01 * total):
            break
    return best[0]


def window_sector(valid_window, rate, seed):
    """valid_window [T,H,W]：生成一个固定扇区，窗口内所有帧遮住相同射线。

    只遮挡在窗口所有帧都有效的射线，保证遮挡位置都有真值；固定扇区对应
    硬件物理遮挡（如 BAD_RAYS），而不是每帧随机跳变。
    """
    rng = np.random.default_rng(seed)
    allowed = np.all(valid_window > 0.5, axis=0)
    art0 = _one_frame(allowed, rate, rng)
    return np.repeat(
        art0[None].astype(np.float32), valid_window.shape[0], axis=0)


def window_seed(split, rate, window_index):
    """每个窗口的确定性种子（与 test_joint 验证/测试完全同一公式）。"""
    from untils.data import structural_mask_seed
    return structural_mask_seed(split, rate, window_index, cfg.SEED)


def actual_rate(art, valid):
    """实际遮挡率（相对真实有效区域）。"""
    v = valid > 0.5
    return float(art[v].sum()) / max(v.sum(), 1)


# ==================== 旧版结构楔（薄楔，实际覆盖≈5%，仅历史对照） ====================
# 注意：主口径已改为 window_train_structural（直接调用 untils.data 的校准版，
# 实际覆盖率≈drop_prob）。本节的 window_structural 只保留用于复现旧结果。


def _structural_mask(allowed, drop_prob, rng):
    """allowed [H,W]：生成结构楔掩码，乘有效区。"""
    H, W = allowed.shape
    n_wedge = max(1, int(drop_prob * 10))
    n_far_wedge = max(2, int(drop_prob * 25))
    far_ratio = rng.uniform(0.3, 0.7)

    m = np.zeros((H, W), dtype=np.float32)

    wedge_start = int(rng.integers(0, W))
    wedge_idx = _wrap_cols(wedge_start, n_wedge, W)
    m[:, wedge_idx] = 1.0

    far_start_gate = int(H * (1.0 - far_ratio))
    far_start = int(rng.integers(0, W))
    far_idx = _wrap_cols(far_start, n_far_wedge, W)
    m[far_start_gate:, far_idx] = 1.0

    return m * allowed.astype(np.float32)


def window_structural(valid_window, rate, seed, target_frame):
    """valid_window [T,H,W]：结构楔掩码，只遮 target_frame 一帧，其余帧全 0。

    与 train.py 的"只对帧 t=target_idx 打人工结构缺失"一致。
    """
    rng = np.random.default_rng(seed)
    T, H, W = valid_window.shape
    art = np.zeros((T, H, W), dtype=np.float32)
    allowed = valid_window[target_frame] > 0.5
    art[target_frame] = _structural_mask(allowed, rate, rng)
    return art


def window_train_structural(valid_window, rate, seed, target_frame=None):
    """V2d 结构楔掩码，方案A：同一扇区沿时间持续，打满窗口所有帧。

    物理语义 = 硬件坏射线在时间上持续，每帧缺同一批射线（与 window_sector
    的"固定扇区所有帧遮相同射线"一致）；target_frame 参数仅为兼容旧调用，
    不再只遮单帧。

    允许区域 = 窗口内所有帧都有效的射线，保证每帧该位置都有真值；
    直接复用 untils.data 的 V2d 实现，与 train_joint / test_joint 同源。
    """
    import torch
    from untils.data import generate_v2d_structural_missing_mask, BAD_RAYS, PAD_LEFT, PAD_W

    T, H, W = valid_window.shape
    allowed = np.all(valid_window > 0.5, axis=0).astype(np.float32)  # [H,W]
    # 坏射线列（V=0 占位、无真值）不作为补全目标，与 train_joint/test_joint 的
    # 坏射线清零一致；按 W 判断是否已 padding 来对齐列索引。
    _off = PAD_LEFT if W >= PAD_W else 0
    for ray in BAD_RAYS:
        j = int(ray) + _off
        if 0 <= j < W:
            allowed[:, j] = 0.0
    if allowed.sum() == 0:
        return np.zeros((T, H, W), dtype=np.float32)
    out, _ = generate_v2d_structural_missing_mask(
        1, H, W, torch.device("cpu"), float(rate),
        seed=int(seed), valid_mask=torch.from_numpy(allowed)[None, None])
    art0 = out[0, 0].numpy().astype(np.float32)  # [H,W]
    return np.repeat(art0[None], T, axis=0)


def window_mixed_structural(valid_window, rate, seed, target_frame=None):
    """混合 mask：每帧独立随机 wedges（V2d 形状），原始缺失达标则跳过。

    与 window_train_structural 的区别：
      - 每帧独立 seed，wedges 位置/形状逐帧不同（模拟随机扰动）
      - 若某帧原始缺失率已达 rate，该帧不加人工缺失
      - 若原始缺失 < rate，只补差额（人工缺失数 = 目标 - 原始）

    物理语义 = 随机缺失（雨、云、临时遮挡），每帧位置不同。
    """
    import torch
    from untils.data import generate_v2d_structural_missing_mask, BAD_RAYS, PAD_LEFT, PAD_W

    T, H, W = valid_window.shape
    art = np.zeros((T, H, W), dtype=np.float32)
    _off = PAD_LEFT if W >= PAD_W else 0

    for t in range(T):
        valid_t = (valid_window[t] > 0.5).astype(np.float32)
        total = valid_t.size
        orig_miss = total - valid_t.sum()
        target_miss = rate * total
        need_art = target_miss - orig_miss
        # 原始缺失已达标，或差额太小，跳过
        if need_art < 1.0:
            continue

        allowed = valid_t.copy()
        for ray in BAD_RAYS:
            j = int(ray) + _off
            if 0 <= j < W:
                allowed[:, j] = 0.0
        if allowed.sum() == 0:
            continue

        # 人工 drop_prob 相对有效区域（与 actual_rate 同口径）
        art_drop_prob = float(need_art / allowed.sum())
        art_drop_prob = min(art_drop_prob, 0.95)

        # [FIX P0-3] 帧种子公式统一为 seed + t * 997，与 test_joint.generate_fixed_test_mask 严格一致
        out, _ = generate_v2d_structural_missing_mask(
            1, H, W, torch.device("cpu"), art_drop_prob,
            seed=int(seed + t * 997), valid_mask=torch.from_numpy(allowed)[None, None])
        art[t] = out[0, 0].numpy().astype(np.float32)

    return art