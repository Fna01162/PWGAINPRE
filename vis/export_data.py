# -*- coding: utf-8 -*-
"""可视化统一数据导出：生成 vis 脚本所需的全部 npy。

口径与官方评估完全一致：
  - 掩码：test_joint.generate_fixed_test_mask（train.py 的
    generate_pure_structural_missing_mask + structural_mask_seed），只遮 target 帧
  - 窗口：SlidingWindowDataset(pred_steps=5)，窗口数 69
  - Ours 补全：G(整帧) -> Refiner(仅 target 帧)
  - 对比方法：compare/outputs/completed_{method}_test_30.npy 取 target 帧

窗口数为什么是 69（而不是 compare 的 73）：
  - test.npy 共 83 帧
  - compare 用 Tin=10 + Tout=1 -> 83-10-1+1 = 73
  - Ours   用 Tin=10 + Tout=5 -> 83-10-5+1 = 69（多步预测 [1,3,5] 需要窗口容纳未来 5 帧）
  - 前 69 个窗口两者起点完全相同，因此只取 [0,69)

输出（全部 m/s，除非注明）：
  clean_test30.npy           [N,85,125]  真值 V
  observed_test30.npy        [N,85,125]  观测 V（缺失区 NaN）
  ours_completed_test30.npy  [N,85,125]  Ours 最终补全（G+Refiner）
  mask_test30.npy            [N,85,125]  共享结构楔掩码（bool，只 target 帧非零）
  valid_test30.npy           [N,85,125]  真实有效区（obs & rel & 非坏射线）
  compare_test30.npy         [M,N,85,125] 对比方法补全（m/s）
  compare_methods.json       对比方法名列表
"""
import json
import os
import sys
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from config import Config
from model import UNetGenerator
from predictor import WindFieldPredictor
from train import make_training_cue, build_contextual_fusion
from untils.data import (
    SlidingWindowDataset, crop_to, pad_to, make_obs_rel,
    generate_pure_structural_missing_mask,
    generate_v2d_structural_missing_mask,
    structural_mask_seed, BAD_RAYS, ORI_H, ORI_W,
    PAD_TOP, PAD_LEFT, PAD_H, PAD_W,
)
from untils.refiner import apply_refiner
from test_joint import build_refiner_from_checkpoint

# 与项目根 config.py / compare/common/cfg.py 共用同一个 PWGAIN_DATASET 开关，
# 保证 ours / baselines / 对比结果在扩集实验里读写同一个隔离目录，
# 默认（未设或非 25d）路径与原来完全一致。
_dataset_tag = os.environ.get("PWGAIN_DATASET", "").strip().lower()
_sub = "25d" if _dataset_tag == "25d" else ""
OUT_DIR = os.path.join(ROOT, "vis", "data") + (os.sep + _sub if _sub else "")
COMPARE_DIR = os.path.join(ROOT, "compare", "outputs") + (os.sep + _sub if _sub else "")
N_WINDOWS = 69
SPLIT = "test"
RATE = float(os.environ.get("PWGAIN_RATE", 0.30))
TAG = f"{SPLIT}{int(round(RATE * 100))}"


def parse_args():
    """命令行覆盖缺失率与窗口数，默认 0.30 / 69，保持论文主表口径不变。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=RATE,
                    help="结构缺失率，默认 0.30（与训练/评估/对比同源）")
    ap.add_argument("--windows", type=int, default=N_WINDOWS)
    ap.add_argument("--compare-only", action="store_true",
                    help="只导出对比方法 + clean/obs/valid，跳过 ours 模型推理")
    ap.add_argument("--ckpt", default=None,
                    help="--compare-only 时读取 normalizer 的 ckpt（默认 D 链 joint_best.pth）")
    ap.add_argument("--variants", default="d,c",
                    help="要导出的 ours 链路，逗号分隔：d / c / d,c（默认 d,c）。"
                         "只训了 D 链路时用 --variants d 跳过尚未训练的 C。")
    return ap.parse_args()

COMPARE_METHODS = [
    "zero", "linear", "knn", "brits", "saits",
    "hess", "biconvlstm", "cgan", "dsaunet", "gain",
]


def to_physical(v_norm, norm):
    lo, hi = float(norm.lo[0]), float(norm.hi[0])
    return (v_norm + 1.0) * 0.5 * (hi - lo) + lo


def build_masks(loader, cfg, device, n_windows):
    """V2d 结构掩码，直接复用 untils.data 的统一实现。

    与 train_joint / test_joint / compare 完全同源（同一函数、同一坐标系、
    同一校准），保证训练/评估/可视化/对比方法口径严格对齐。
    """
    masks = []
    win_idx = 0
    for hx, hm, hr, fx, fm, fr in loader:
        B, C, Tin, H, W = hx.shape
        hm = hm.to(device)
        hr = hr.to(device)
        valid_mask_h = hm * hr
        target_t = Tin - 1
        for b in range(B):
            if len(masks) >= n_windows:
                break
            ve = valid_mask_h[b, 0:1, target_t]
            ve_np = ve[0].cpu().numpy()
            allowed = (ve_np > 0.5).astype(np.float32)
            for ray in BAD_RAYS:
                allowed[:, int(ray)] = 0.0

            seed = structural_mask_seed(SPLIT, RATE, win_idx + b, cfg.random_seed)
            m_pad, _ = generate_v2d_structural_missing_mask(
                1, H, W, torch.device("cpu"), RATE,
                seed=int(seed),
                valid_mask=torch.from_numpy(allowed)[None, None])
            masks.append(m_pad[0, 0].numpy() > 0.5)
        win_idx += B
    return np.stack(masks[:n_windows]).astype(bool)


def infer_ours(loader, cfg, device, ckpt, mask_np, n_windows):
    """Ours 补全推理：G 整帧 -> Refiner 仅 target 帧。返回 m/s 的 [N,85,125]。"""
    norm = ckpt["normalizer"]

    actual_pred_steps = max(cfg.multi_step_predictions)
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True,
                      use_axial_w=True).to(device)
    P = WindFieldPredictor(input_channels=1,
                           hidden_channels=cfg.hidden_channels,
                           num_layers=cfg.num_layers, kernel_size=3,
                           pred_steps=actual_pred_steps).to(device)
    G.load_state_dict(ckpt["model"])
    P.load_state_dict(ckpt["predictor"])
    G.eval()
    P.eval()
    R, rphys, rlev = build_refiner_from_checkpoint(ckpt, cfg, device)

    out_v = []
    win_idx = 0
    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in loader:
            if win_idx >= n_windows:
                break
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            B, C, Tin, H, W = hx.shape
            target_t = Tin - 1

            art_np = mask_np[win_idx:win_idx + B]
            if art_np.shape[0] < B:
                pad = np.zeros((B - art_np.shape[0],) + art_np.shape[1:], dtype=bool)
                art_np = np.concatenate([art_np, pad], axis=0)
            art = torch.from_numpy(art_np.astype(np.float32)).to(device)
            art = art[:, None, None].repeat(1, C, Tin, 1, 1)
            art[:, :, :target_t] = 0.0
            bad_np = np.zeros((PAD_H, PAD_W), dtype=np.float32)
            for ray in BAD_RAYS:
                bad_np[:, int(ray) + PAD_LEFT] = 1.0
            bad_t = torch.from_numpy(bad_np).to(device)[None, None, None]
            art = torch.maximum(
                art, bad_t.repeat(1, C, Tin, 1, 1))

            valid_mask_h = (hm * hr).to(device)
            given_all = hm[:, :, target_t:target_t + 1] * (
                1 - art[:, :, target_t:target_t + 1])

            for ray in BAD_RAYS:
                j = int(ray) + PAD_LEFT
                if 0 <= j < W:
                    hx[:, :, 0, :, j] = 0.0
                    hm[:, 0, :, :, j] = 0.0

            xin = hx.clone()
            xin[:, :, target_t:target_t + 1] = (
                hx[:, :, target_t:target_t + 1] * given_all)
            min_ = hm.clone()
            min_[:, :, target_t:target_t + 1] = given_all
            z = torch.zeros_like(xin)
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            if not cfg.use_cue:
                cue = torch.zeros(B, 1, H, W, device=device, dtype=hx.dtype)
            xb = build_contextual_fusion(xin, em, cue, z, 0.0)

            v_completed = G(xb, em)

            if R is not None:
                import types
                needs_override = (rphys != cfg.phys_channels or
                                  rlev != int(getattr(cfg, "n_wavelet_levels", 1)))
                if needs_override:
                    refiner_cfg = types.SimpleNamespace(**cfg.__dict__)
                    refiner_cfg.phys_channels = rphys
                    refiner_cfg.n_wavelet_levels = rlev
                else:
                    refiner_cfg = cfg
                v_t = v_completed[:, :, target_t]
                x_t = hx[:, :, target_t:target_t + 1]
                if x_t.shape[1] > rphys:
                    x_t = x_t[:, :rphys]
                given_t = hm[:, :, target_t]
                rel_t = hr[:, :, target_t]
                valid_t = valid_mask_h[:, :, target_t]
                v_ref = apply_refiner(R, v_t, x_t, given_t, rel_t, valid_t,
                                      refiner_cfg, device)
                # [最小修复] 坏射线列不施加 Refiner delta，回退到 G 输出
                # 原因：训练时坏射线=已知0，推理时才改成缺失外推，Refiner
                # 从未在坏射线列上练过 delta，施加会引入高频径向振荡。
                if getattr(refiner_cfg, "protect_bad_rays_refiner", False):
                    for ray in BAD_RAYS:
                        j = int(ray) + PAD_LEFT
                        if 0 <= j < v_ref.shape[-1]:
                            v_ref[:, :, :, j] = v_t[:, :, :, j]
                v_completed = torch.cat([
                    v_completed[:, :, :target_t],
                    v_ref.unsqueeze(2),
                    v_completed[:, :, target_t + 1:]], dim=2)

            vt = crop_to(v_completed[:, 0, target_t]).cpu().numpy()
            vt = to_physical(vt, norm).astype(np.float32)
            crop_art = mask_np[win_idx:win_idx + B][:, PAD_TOP:PAD_TOP + ORI_H,
                                                    PAD_LEFT:PAD_LEFT + ORI_W]
            # [FIX] mask_np 只有 n_windows 个，最后一个 batch 常常不满 B（例如
            # n_windows=69、B=4 时第 18 批只剩 1 个）。前面 art_np 已经 pad 到 B，
            # 这里 crop_art 必须同样 pad，否则 vt[bi] 与 art[bi] 的 batch 维不一致，
            # 直接抛 IndexError: index 1 is out of bounds for axis 0 with size 1。
            # 补出来的假样本会被 fused[:N_WINDOWS] 截掉，不影响最终数据。
            if crop_art.shape[0] < vt.shape[0]:
                pad_n = vt.shape[0] - crop_art.shape[0]
                crop_art = np.concatenate(
                    [crop_art,
                     np.zeros((pad_n,) + crop_art.shape[1:], dtype=crop_art.dtype)],
                    axis=0)
            out_v.append((vt, crop_art.astype(bool)))
            win_idx += B

    return out_v


def load_compare(n_windows, norm, valid_np, clean_np):
    """compare 的补全结果 -> m/s，只取 target 帧，并对齐窗口。

    坏射线列（BAD_RAYS）与 Ours 同一套兜底：不按无效区置 NaN，
    改用邻近射线 72/76 在真值上线性插值回填，避免图上出现空楔。
    """
    left_ray, right_ray = 72, 76
    res = {}
    for m in COMPARE_METHODS:
        p = os.path.join(COMPARE_DIR, f"completed_{m}_{SPLIT}_{int(RATE * 100)}.npy")
        if not os.path.exists(p):
            print(f"[skip] 缺少 {p}")
            continue
        arr = np.load(p)  # [N73, 10, 85, 125] 归一化
        vt = arr[:n_windows, -1]  # target 帧（最后一帧）
        vt = to_physical(vt, norm).astype(np.float32)
        vt = np.where(valid_np > 0.5, vt, np.nan)
        # 坏射线列：邻近真值射线线性插值，口径与 ours 导出一致
        for ray in BAD_RAYS:
            wgt = (ray - left_ray) / (right_ray - left_ray)
            vt[:, :, ray] = clean_np[:, :, left_ray] * (1.0 - wgt) + clean_np[:, :, right_ray] * wgt
        res[m] = vt
        print(f"  {m}: {arr.shape} -> {vt.shape}")
    return res


def _align_output_dir(cfg):
    """按 train_joint.py 的顺序把 cfg.output_dir 拼全：先 _vfill、再 _wv。

    train_joint.py:168-169 先 isolate_output_dir(pred_input)、:173-174 再 isolate_wave，
    产出形如 ..._D_25d_vfill_wv0.1_hf 的目录。导出端若直接用 cfg.output_dir，
    就会去 ..._D_25d 找 joint_best.pth，报 FileNotFoundError。
    """
    from untils.pred_input import resolve_mode, isolate_output_dir as _vf
    from untils.joint_wavelet import resolve_wave, isolate_output_dir as _wv
    cfg.pred_input_mode = resolve_mode(cfg)
    _vf(cfg)
    cfg.joint_wavelet_weight, cfg.joint_wavelet_hf_only = resolve_wave(cfg)
    _wv(cfg)
    return cfg


def export_variant(chain_mode, prefix):
    """导出某个 Ours 变体（C=分离训练 / D=联合训练）的补全结果。"""
    cfg = _align_output_dir(Config(chain_mode=chain_mode))
    device = torch.device(cfg.device)
    print(f"\n===== Ours-{chain_mode} ({prefix}) =====")
    print(f"device={device}  windows={N_WINDOWS}  rate={RATE}")

    actual_pred_steps = max(cfg.multi_step_predictions)
    model_path = os.path.join(cfg.output_dir, "joint_best.pth")
    print(f"加载 Ours 权重：{model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]

    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm,
                              input_steps=cfg.input_steps,
                              pred_steps=actual_pred_steps,
                              phys_channels=cfg.phys_channels)
    print(f"数据集窗口数：{len(ds)}（取前 {N_WINDOWS}）")
    if len(ds) < N_WINDOWS:
        raise ValueError(f"窗口数不足：{len(ds)} < {N_WINDOWS}")

    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)

    mask_np = build_masks(loader, cfg, device, N_WINDOWS)
    print(f"掩码：{mask_np.shape} 覆盖率={mask_np.mean():.4f}")

    ours_parts = infer_ours(loader, cfg, device, ckpt, mask_np, N_WINDOWS)
    mask_np_save = np.stack([crop_to(m).astype(bool) for m in mask_np])

    raw = np.load(cfg.test_npy).astype(np.float32)
    obs, rel = make_obs_rel(raw, cfg.phys_channels)

    fused = []
    for vt, art in ours_parts[:N_WINDOWS]:
        for bi in range(vt.shape[0]):
            fused.append((vt[bi], art[bi]))

    out_list = []
    for i, (vt, art) in enumerate(fused[:N_WINDOWS]):
        t = i + cfg.input_steps - 1
        valid_i = (obs[t] * rel[t])
        bad_cols = [int(r) for r in BAD_RAYS]
        keep_valid = valid_i > 0.5
        for ray in bad_cols:
            keep_valid[:, ray] = True
        use = art & (valid_i > 0.5)
        for ray in bad_cols:
            use[:, ray] = True
        out = raw[t, :, :, 0].copy()
        out[use] = vt[use]
        # [最小修复v2] 坏射线列不用 G 在 OOD 窄缝上的外推，改用邻近方位
        # ray72 / ray76 线性插值。雷达方位连续，相邻射线风场平滑，比 UNet
        # 在连续 3 列全 mask 上的外推可靠。
        left_ray, right_ray = 72, 76
        if right_ray < out.shape[1]:
            left_col = out[:, left_ray].copy()
            right_col = out[:, right_ray].copy()
            span = right_ray - left_ray
            for ray in BAD_RAYS:
                w = (ray - left_ray) / span
                out[:, ray] = left_col * (1.0 - w) + right_col * w
        out[~keep_valid] = np.nan
        out_list.append(out)
    ours = np.stack(out_list).astype(np.float32)

    np.save(os.path.join(OUT_DIR, f"ours_{prefix}_{TAG}.npy"), ours)
    np.save(os.path.join(OUT_DIR, f"mask_{TAG}.npy"), mask_np_save)
    return ours, mask_np_save, norm, cfg


def export_common(cfg, norm):
    """导出真值 / 观测 / 有效区 / 对比方法（与 Ours 变体无关）。"""
    raw = np.load(cfg.test_npy).astype(np.float32)
    obs, rel = make_obs_rel(raw, cfg.phys_channels)

    clean_list, obs_list, valid_list = [], [], []
    for i in range(N_WINDOWS):
        b = i + cfg.input_steps
        t = b - 1
        clean_list.append(raw[t, :, :, 0])
        valid_i = (obs[t] * rel[t])
        for ray in BAD_RAYS:
            valid_i[:, ray] = 0.0
        valid_list.append(valid_i)
        o = raw[t, :, :, 0].copy()
        o[valid_i < 0.5] = np.nan
        obs_list.append(o)

    clean_np = np.stack(clean_list).astype(np.float32)
    obs_np = np.stack(obs_list).astype(np.float32)
    valid_np = np.stack(valid_list).astype(np.float32)

    comp = load_compare(N_WINDOWS, norm, valid_np, clean_np)
    methods = [m for m in COMPARE_METHODS if m in comp]
    comp_arr = np.stack([comp[m] for m in methods]).astype(np.float32)

    np.save(os.path.join(OUT_DIR, f"clean_{TAG}.npy"), clean_np)
    np.save(os.path.join(OUT_DIR, f"observed_{TAG}.npy"), obs_np)
    np.save(os.path.join(OUT_DIR, f"valid_{TAG}.npy"), valid_np)
    np.save(os.path.join(OUT_DIR, f"compare_{TAG}.npy"), comp_arr)
    with open(os.path.join(OUT_DIR, "compare_methods.json"), "w",
              encoding="utf-8") as f:
        json.dump(methods, f, ensure_ascii=False, indent=2)
    return clean_np, comp, methods


def main():
    global RATE, N_WINDOWS, TAG
    args = parse_args()
    RATE = float(args.rate)
    N_WINDOWS = int(args.windows)
    TAG = f"{SPLIT}{int(round(RATE * 100))}"

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.compare_only:
        cfg = _align_output_dir(Config(chain_mode="D"))
        ckpt_path = args.ckpt or os.path.join(cfg.output_dir, "joint_best.pth")
        print(f"\n== compare-only：只读归一化统计量 {ckpt_path}（不跑 ours 推理）==")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        norm = ckpt["normalizer"]
        clean_np, comp, methods = export_common(cfg, norm)
        print("\n== 各对比方法补全 MAE（人工缺失区，m/s）==")
        valid_np = np.load(os.path.join(OUT_DIR, f"valid_{TAG}.npy")) > 0.5
        for m in methods:
            cm = valid_np & np.isfinite(clean_np) & np.isfinite(comp[m])
            print(f"  {m:12s} {float(np.abs(comp[m] - clean_np)[cm].mean()):.4f}")
        print(f"\n[ok] 对比方法数据已写入 {OUT_DIR}")
        return

    variants = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    ours_d = ours_c = None
    mask_np_save = norm = cfg = None

    if "d" in variants:
        ours_d, mask_np_save, norm, cfg = export_variant("D", "joint")
    if "c" in variants:
        if norm is None:
            # 只导 C 时，export_variant 自己的返回就是唯一的口径来源
            ours_c, mask_np_save, norm, cfg = export_variant("C", "separate")
        else:
            ours_c, _m, _n, _c = export_variant("C", "separate")
    if cfg is None:
        raise SystemExit("[err] --variants 至少要给 d 或 c")

    clean_np, comp, methods = export_common(cfg, norm)

    cm = mask_np_save & (np.load(os.path.join(OUT_DIR, f"valid_{TAG}.npy")) > 0.5)
    print("\n== 各方法补全 MAE（人工缺失区，m/s）==")
    if ours_d is not None:
        print(f"  {'ours_joint':12s} {float(np.abs(ours_d - clean_np)[cm].mean()):.4f}")
    if ours_c is not None:
        print(f"  {'ours_separate':12s} {float(np.abs(ours_c - clean_np)[cm].mean()):.4f}")
    for m in methods:
        print(f"  {m:12s} {float(np.abs(comp[m] - clean_np)[cm].mean()):.4f}")

    scale = 0.5 * (float(norm.hi[0]) - float(norm.lo[0]))
    print(f"\n参考 test_D 归一化 MAE 0.0989 -> 物理约 {0.0989 * scale:.4f}")
    print(f"参考 test_C 归一化 MAE 0.1010 -> 物理约 {0.1010 * scale:.4f}")
    print(f"\n[ok] 全部写入 {OUT_DIR}")


if __name__ == "__main__":
    main()