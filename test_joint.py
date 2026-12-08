# -*- coding: utf-8 -*-
"""联合训练模型的独立测试脚本。

测试相关逻辑（固定mask生成、多步指标评估、链路补全）原本位于 train_joint.py，
现拆分到本文件；train_joint.py 只保留训练流程，并从这里复用评估函数。

用法:
    python test_joint.py              # 默认测试 D 链路
    python test_joint.py C            # 测试 C 链路
    python test_joint.py D --oracle   # 额外计算 Oracle 上界
    python test_joint.py D --no-oracle  # 只测试 D 链路（不计算 Oracle 上界）
    python main.py joint_test D       # 通过统一入口调用（等价写法）

链路模式由 Config 统一管理（Config.CHAIN_MODES），训练与测试只要传入相同的
chain_mode，就会自动定位到同一个输出目录。
"""

import os
import sys
import types
import platform


def _install_safe_stdout():
    """规避 Windows GBK 终端打印 emoji 时抛 UnicodeEncodeError 导致进程崩溃。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        return
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


_install_safe_stdout()


import torch
import numpy as np
from tqdm import tqdm

from config import Config
from untils.circular_pad import set_circular_padding, set_topology
from untils.NAF_Block import set_use_simplegate
from untils.data import (
    SlidingWindowDataset, build_generator_inputs, crop_to,
    generate_pure_structural_missing_mask, structural_mask_seed,
    generate_v2d_structural_missing_mask, BAD_RAYS, PAD_LEFT,
)
from model import UNetGenerator
from predictor import WindFieldPredictor
from untils.losses import compute_prediction_metrics
from untils.refiner import ResidualRefiner, apply_refiner
from untils.pred_input import select_pred_v_series, resolve_mode, adopt_ckpt_mode
from untils.wavelet import wavelet_feature_channels
from train import make_training_cue, build_contextual_fusion


def azimuth_linear_interpolation(v_in, missing_mask):
    """[P1-2 FIX] 方位向（W维）线性插值，用于B链路

    向量化实现：用 cummax/cummin 一次性找到每个缺失像素的左右有效邻居，
    然后通过 gather + 线性插值公式在 GPU 上并行完成整批插值。

    Args:
        v_in: [B, 1, Tin, H, W] 输入数据（缺失处已归零）
        missing_mask: [B, 1, Tin, H, W] 缺失掩码（True=缺失）

    Returns:
        v_out: [B, 1, Tin, H, W] 插值后的数据
    """
    v_out = v_in.clone()

    if not missing_mask.any():
        return v_out

    B, C, Tin, H, W = v_in.shape
    device = v_in.device

    # 沿 W 维度的坐标索引: [1, 1, 1, 1, W]
    w_coords = torch.arange(W, device=device, dtype=torch.float32)
    w_coords = w_coords.view(1, 1, 1, 1, W).expand(B, C, Tin, H, W)

    # ── 左邻居搜索 ──
    # 缺失位置设为 -1（哨兵），cummax 向右传播最近的有效坐标
    left_idx = w_coords.clone()
    left_idx[missing_mask] = -1.0
    left_idx, _ = torch.cummax(left_idx, dim=-1)

    # ── 右邻居搜索 ──
    # 缺失位置设为 W（超出范围的哨兵），从右向左 cummin
    right_idx = w_coords.clone()
    right_idx[missing_mask] = float(W)
    right_idx = torch.flip(right_idx, [-1])
    right_idx, _ = torch.cummin(right_idx, dim=-1)
    right_idx = torch.flip(right_idx, [-1])

    # ── 邻域有效性判断 ──
    has_left = left_idx >= 0
    has_right = right_idx < float(W)
    both = has_left & has_right
    only_left = has_left & (~has_right)
    only_right = (~has_left) & has_right

    # ── 安全 gather ──
    left_idx_safe = left_idx.long().clamp(0, W - 1)
    right_idx_safe = right_idx.long().clamp(0, W - 1)

    left_vals = torch.gather(v_out, dim=-1, index=left_idx_safe)
    right_vals = torch.gather(v_out, dim=-1, index=right_idx_safe)

    # ── 线性插值（左右邻居都存在） ──
    eps = torch.tensor(1e-8, device=device, dtype=torch.float32)
    alpha = (w_coords - left_idx) / torch.max(right_idx - left_idx, eps)
    interp_vals = (1.0 - alpha) * left_vals + alpha * right_vals
    v_out = torch.where(missing_mask & both, interp_vals, v_out)

    # ── 仅左邻居（右边界无有效值，外推为左值） ──
    v_out = torch.where(missing_mask & only_left, left_vals, v_out)

    # ── 仅右邻居（左边界无有效值，外推为右值） ──
    v_out = torch.where(missing_mask & only_right, right_vals, v_out)

    return v_out


def generate_fixed_test_mask(test_loader, cfg, device, split="test"):
    """混合 mask：每帧独立随机 wedges + 原始缺失达标跳过。

    返回 [N,Tin,H,W]，每帧独立 seed，wedges 位置/形状逐帧不同；
    若某帧原始缺失率已达 drop_prob，该帧不加人工缺失。
    与 train_joint 的训练掩码同口径。
    """
    all_masks = []
    win_idx = 0
    for hx, hm, hr, fx, fm, fr in test_loader:
        B, C, Tin, H, W = hx.shape
        valid_mask_h = hm * hr
        # 坏射线列（占位无真值）不作为补全目标
        for ray in BAD_RAYS:
            j = int(ray) + PAD_LEFT
            if 0 <= j < W:
                valid_mask_h[:, :, :, :, j] = 0.0

        batch_masks = []
        for b in range(B):
            frame_masks = []
            for t in range(Tin):
                valid_t = valid_mask_h[b, 0, t]  # [H,W]
                orig_rate = (1 - valid_t).float().mean()
                if orig_rate >= cfg.drop_prob:
                    # 原始已达标，不加人工缺失
                    frame_masks.append(np.zeros((H, W), dtype=np.float32))
                    continue
                # 人工缺失率 = 目标总缺失率 - 该样本原始缺失率（补差额）
                art_drop = float(cfg.drop_prob - orig_rate.item())
                allowed = valid_t[None, None]  # [1,1,H,W]
                seed = structural_mask_seed(
                    split, cfg.drop_prob, win_idx + b,
                    getattr(cfg, "random_seed", 42)) + t * 997
                art_t, _r = generate_v2d_structural_missing_mask(
                    1, H, W, "cpu", art_drop,
                    seed=int(seed), valid_mask=allowed)
                art_t = (art_t * allowed)[0, 0].numpy()
                frame_masks.append(np.asarray(art_t))
            batch_masks.append(np.stack(frame_masks))  # [Tin,H,W]
        win_idx += B

        batch_masks_np = np.stack(batch_masks)  # [B,Tin,H,W]
        all_masks.append(batch_masks_np)

    full_masks = np.concatenate(all_masks, axis=0)  # [N,Tin,H,W]
    return torch.from_numpy(full_masks).float()


def evaluate_on_test(G, P, R, refiner_phys_channels, refiner_n_wavelet_levels, test_loader, norm, cfg, device, chain_mode="D", is_oracle=False, return_completion=False, split="test"):
    """在测试集上评估模型，使用预生成的固定mask确保可复现性 (A4)

    改进：
    - C4: 支持多步预测 [1, 3, 5]
    - C5: 计算完整指标 (MAE, RMSE, Corr, W-HFF)
    - D1: 报告有效像素占比
    - C6: 支持 Oracle 上界模式
    - [FIX] 添加 R, refiner_phys_channels, refiner_n_wavelet_levels 参数用于 Refiner 兼容性处理
    """
    if chain_mode in ["C", "D"]:
        G.eval()
    if R is not None:
        R.eval()
    P.eval()

    # [FIX P1-3] 反归一化辅助函数（计算物理单位 m/s 指标与 R²，同时保留归一化口径供早停选型）
    def _to_phys_t(v_norm_t):
        if norm is not None and hasattr(norm, "lo") and hasattr(norm, "hi"):
            lo0 = float(norm.lo[0])
            hi0 = float(norm.hi[0])
            return (v_norm_t + 1.0) * 0.5 * (hi0 - lo0) + lo0
        return v_norm_t

    # A4: 预生成固定测试mask
    print(f"🔧 Pre-generating fixed test masks for reproducibility... {'(Oracle Mode)' if is_oracle else ''}")
    fixed_masks = generate_fixed_test_mask(test_loader, cfg, device, split=split)
    mask_idx = 0

    # C4: 多步预测结果存储（同时累计归一化与物理单位 m/s，以及全局 R² 所需二阶矩）
    multi_step_results = {step: {
        'mae': [], 'rmse': [], 'corr': [], 'whff': [],
        'mae_phys': [], 'rmse_phys': [], 'whff_phys': [],
        'sum_t_phys': 0.0, 'sum_t2_phys': 0.0,
        'valid_ratio': [], 'valid_pts': [], 'total_pts': [],
    } for step in cfg.multi_step_predictions}

    total_samples = 0
    comp_ae = 0.0
    comp_se = 0.0
    comp_ae_phys = 0.0
    comp_se_phys = 0.0
    comp_sum_t_phys = 0.0
    comp_sum_t2_phys = 0.0
    comp_whff_phys = []
    comp_n = 0

    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in tqdm(test_loader, desc=f"Testing [{chain_mode}{'-Oracle' if is_oracle else ''}]"):
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)

            # [口径对齐 train_joint] 坏射线在评估时同样当缺失：训练把 73/74/75 列
            # 的 V 清零、掩码清零，推理若不清零，hm=1 但 V=0 占位会形成 OOD 红色竖带，
            # 并被算进补全/预测指标（与训练分布不一致）。
            for ray in BAD_RAYS:
                j = int(ray) + PAD_LEFT
                if 0 <= j < hx.shape[-1]:
                    hx[:, 0, :, :, j] = 0.0
                    hm[:, :, :, :, j] = 0.0
                    hr[:, :, :, :, j] = 0.0
                    fx[:, 0, :, :, j] = 0.0
                    fm[:, :, :, :, j] = 0.0
                    fr[:, :, :, :, j] = 0.0

            B, C, Tin, H, W = hx.shape

            # 使用预生成的混合 mask（每帧独立 wedges）
            target_t = Tin - 1
            art_mask = fixed_masks[mask_idx:mask_idx+B].to(device)  # [B,Tin,H,W]
            art_mask = art_mask.unsqueeze(1).expand(B, C, Tin, H, W)  # [B,C,Tin,H,W]
            mask_idx += B

            valid_mask_h = hm * hr
            # 所有帧打人工缺失 + cue 填充（评估口径：无噪声）
            given_all = hm * (1 - art_mask)
            xin = hx * given_all
            min_ = hm * (1 - art_mask)
            z = torch.zeros_like(xin)
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            if not getattr(cfg, "use_cue", True):
                cue = torch.zeros(B, 1, H, W, device=device, dtype=hx.dtype)
            xb = build_contextual_fusion(xin, em, cue, z, 0.0)

            # 根据链路模式补全
            if is_oracle:
                # C6: Oracle 模式 - 使用完整无缺失数据
                v_completed = hx[:, 0:1, :, :, :]  # 完整的真实数据
            elif chain_mode == "A":
                v_completed = xin[:, 0:1, :, :, :]
            elif chain_mode == "B":
                # [FIX] 使用统一的方位向线性插值函数
                missing_mask_b = (given_all[:, 0:1, :, :, :] < 0.5)
                v_completed = azimuth_linear_interpolation(xin[:, 0:1, :, :, :], missing_mask_b)
            else:
                # C/D链路：GAIN 整帧补全（与预训练 time_steps=10 一致）
                v_completed = G(xb, em)  # [B, 1, Tin, H, W]

                # [方案A] Refiner 逐帧 refine（每帧都有人工缺失，与单帧口径一致）
                if R is not None:
                    # [向下兼容] 准备 Refiner 专用的 cfg（可能需要降维/调整小波层数）
                    needs_override = (refiner_phys_channels != cfg.phys_channels or
                                      refiner_n_wavelet_levels != int(getattr(cfg, 'n_wavelet_levels', 1)))
                    if needs_override:
                        refiner_cfg = types.SimpleNamespace(**cfg.__dict__)
                        refiner_cfg.phys_channels = refiner_phys_channels
                        refiner_cfg.n_wavelet_levels = refiner_n_wavelet_levels
                    else:
                        refiner_cfg = cfg

                    refined_frames = []
                    for _t in range(Tin):
                        v_t = v_completed[:, :, _t, :, :]  # [B,1,H,W]
                        # [FIX P0-1 & P1-1] 传入已挖洞的 xin 与 given_all（hm*(1-art_mask)）
                        x_t = xin[:, :, _t:_t + 1, :, :]   # [B,C,1,H,W] 人工洞已清零
                        if x_t.shape[1] > refiner_phys_channels:
                            x_t = x_t[:, :refiner_phys_channels, :, :]
                        given_t = given_all[:, :, _t, :, :]
                        rel_t = hr[:, :, _t, :, :]
                        valid_t = valid_mask_h[:, :, _t, :, :]

                        with torch.no_grad():
                            v_refined_t = apply_refiner(
                                R, v_t, x_t, given_t, rel_t, valid_t,
                                refiner_cfg, device)
                        refined_frames.append(v_refined_t.unsqueeze(2))
                    v_completed = torch.cat(refined_frames, dim=2)

            # 补全质量（人工缺失区，归一化 + 物理单位 m/s）：归一化供早停选型，物理单位供论文制表
            if chain_mode in ["C", "D"] and not is_oracle:
                vc_crop = crop_to(v_completed[:, 0])
                hx_crop = crop_to(hx[:, 0])
                cm = (crop_to(art_mask[:, 0]) > 0.5) & (crop_to(valid_mask_h[:, 0]) > 0.5)  # [B,Tin,H,W]
                diff = vc_crop - hx_crop
                comp_ae += diff.abs()[cm].sum().item()
                comp_se += (diff ** 2)[cm].sum().item()
                vp_c = _to_phys_t(vc_crop)
                tp_c = _to_phys_t(hx_crop)
                dp_c = vp_c - tp_c
                comp_ae_phys += dp_c.abs()[cm].sum().item()
                comp_se_phys += (dp_c ** 2)[cm].sum().item()
                comp_sum_t_phys += tp_c[cm].double().sum().item()
                comp_sum_t2_phys += (tp_c[cm].double() ** 2).sum().item()
                _, _, _, _cw, _cn, _ = compute_prediction_metrics(
                    vp_c.unsqueeze(2), tp_c.unsqueeze(2), cm.float().unsqueeze(2))
                if _cn > 0:
                    comp_whff_phys.append((_cw, int(_cn)))
                comp_n += int(cm.sum().item())

            # 构建预测器输入（只用风速通道 V）
            # [口径] 从 ckpt 内嵌 cfg 恢复；旧 ckpt 缺该字段时按原行为 "recon"
            pred_v = select_pred_v_series(
                v_completed, hx, art_mask, resolve_mode(cfg))
            pred_in = pred_v  # [B, 1, Tin, H, W]

            pred_in_p = pred_in.permute(0, 2, 1, 3, 4).contiguous()
            out_pred = P(pred_in_p)  # [B, Tout, 1, H, W]

            # C4+C5: 对每个预测步长分别计算指标
            # [FIX] fx布局是[B,C,T,H,W]，时间在dim=2，必须在dim=2切+固定通道0
            for pred_step in cfg.multi_step_predictions:
                if pred_step > out_pred.shape[1]:
                    continue

                # 取第 pred_step 步的预测（out_pred是[B,T,1,H,W]，在dim=1切）
                pred_step_pred = out_pred[:, pred_step-1:pred_step, :, :, :]  # [B, 1, H, W]
                # 正确切片：通道0(V) + 时间维pred_step-1:pred_step
                tgt_step = fx[:, 0:1, pred_step-1:pred_step, :, :].permute(0, 2, 1, 3, 4)  # [B, 1, H, W]
                valid_mask_f_step = (fm * fr)[:, 0:1, pred_step-1:pred_step, :, :].permute(0, 2, 1, 3, 4)

                # 只评估真实 85x125 观测区（padding 是 replicate 出来的，不是观测）
                pred_step_pred = crop_to(pred_step_pred)
                tgt_step = crop_to(tgt_step)
                valid_mask_f_step = crop_to(valid_mask_f_step)

                # 使用新的多指标计算函数（归一化域 + 物理单位 m/s）
                mae, rmse, corr, whff_val, valid_pts, valid_ratio = compute_prediction_metrics(
                    pred_step_pred, tgt_step, valid_mask_f_step
                )
                pred_phys_s = _to_phys_t(pred_step_pred)
                tgt_phys_s = _to_phys_t(tgt_step)
                mae_p, rmse_p, _, whff_p, _, _ = compute_prediction_metrics(
                    pred_phys_s, tgt_phys_s, valid_mask_f_step
                )
                vm_b = valid_mask_f_step > 0.5
                t_phys_valid = tgt_phys_s[vm_b].double()

                n_pix = int(valid_pts)
                multi_step_results[pred_step]['mae'].append(mae * n_pix)
                multi_step_results[pred_step]['rmse'].append((rmse ** 2) * n_pix)
                multi_step_results[pred_step]['corr'].append(corr * n_pix)
                multi_step_results[pred_step]['whff'].append(whff_val * n_pix)
                multi_step_results[pred_step]['mae_phys'].append(mae_p * n_pix)
                multi_step_results[pred_step]['rmse_phys'].append((rmse_p ** 2) * n_pix)
                multi_step_results[pred_step]['whff_phys'].append(whff_p * n_pix)
                multi_step_results[pred_step]['sum_t_phys'] += t_phys_valid.sum().item()
                multi_step_results[pred_step]['sum_t2_phys'] += (t_phys_valid ** 2).sum().item()
                multi_step_results[pred_step]['valid_pts'].append(n_pix)
                multi_step_results[pred_step]['total_pts'].append(int(pred_step_pred.numel()))

            total_samples += B

    # 汇总结果并打印
    print(f"\n{'='*70}")
    print(f" 📊 Test Evaluation Results [{chain_mode}{'-Oracle' if is_oracle else ''}]")
    print(f"{'='*70}")
    print(f" Total Samples: {total_samples}")
    print(f"{'-'*70}")

    all_results = {}
    for pred_step in sorted(multi_step_results.keys()):
        results = multi_step_results[pred_step]
        if len(results['mae']) == 0:
            continue

        n_vtot = max(sum(results['valid_pts']), 1)
        avg_mae = sum(results['mae']) / n_vtot
        avg_rmse = (sum(results['rmse']) / n_vtot) ** 0.5
        avg_corr = sum(results['corr']) / n_vtot
        avg_whff = sum(results['whff']) / n_vtot
        avg_mae_phys = sum(results['mae_phys']) / n_vtot
        se_phys_sum = sum(results['rmse_phys'])
        avg_rmse_phys = (se_phys_sum / n_vtot) ** 0.5
        avg_whff_phys = sum(results['whff_phys']) / n_vtot
        ss_tot_phys = results['sum_t2_phys'] - (results['sum_t_phys'] ** 2) / n_vtot
        avg_r2 = 1.0 - se_phys_sum / ss_tot_phys if ss_tot_phys > 1e-12 else float('nan')
        avg_valid_ratio = sum(results['valid_pts']) / max(sum(results['total_pts']), 1)

        frame_min = float(getattr(cfg, "frame_minutes", 9.0))
        time_min = pred_step * frame_min
        print(f"\n ⏱️  Prediction Horizon: {pred_step} step(s) ({time_min:g} min)")
        print(f"    MAE (norm / m/s):   {avg_mae:.6f} / {avg_mae_phys:.4f}")
        print(f"    RMSE (norm / m/s):  {avg_rmse:.6f} / {avg_rmse_phys:.4f}")
        print(f"    R²:                 {avg_r2:.4f}  (↑ 越高越好)")
        print(f"    Correlation:        {avg_corr:.6f}  (↑ 越高越好)")
        print(f"    W-HFF (norm / m/s): {avg_whff:.6f} / {avg_whff_phys:.4f}  (↓ 越低越好)")
        print(f"    Valid Pixels:       {avg_valid_ratio*100:.2f}%  (D1: 有效评估区域占比)")

        all_results[f'step{pred_step}'] = {
            'mae': avg_mae,
            'rmse': avg_rmse,
            'mae_phys': avg_mae_phys,
            'rmse_phys': avg_rmse_phys,
            'r2': avg_r2,
            'corr': avg_corr,
            'whff': avg_whff,
            'whff_phys': avg_whff_phys,
            'valid_ratio': avg_valid_ratio
        }

    print(f"\n{'='*70}")

    comp_mae = comp_ae / max(comp_n, 1)
    comp_rmse = (comp_se / max(comp_n, 1)) ** 0.5
    comp_mae_phys = comp_ae_phys / max(comp_n, 1)
    comp_rmse_phys = (comp_se_phys / max(comp_n, 1)) ** 0.5
    comp_ss_tot = comp_sum_t2_phys - (comp_sum_t_phys ** 2) / max(comp_n, 1)
    comp_r2 = 1.0 - comp_se_phys / comp_ss_tot if (comp_n > 0 and comp_ss_tot > 1e-12) else float('nan')
    comp_whff_p = (sum(w * c for w, c in comp_whff_phys) / max(sum(c for _, c in comp_whff_phys), 1)
                   if comp_whff_phys else float('nan'))
    if comp_n > 0:
        print(f" 🧩 Completion MAE (norm / m/s):   {comp_mae:.6f} / {comp_mae_phys:.4f}")
        print(f" 🧩 Completion RMSE (norm / m/s):  {comp_rmse:.6f} / {comp_rmse_phys:.4f}")
        print(f" 🧩 Completion R² / W-HFF (m/s):   {comp_r2:.4f} / {comp_whff_p:.4f}")

    # 保存完整结果
    test_results = {
        'split': split,
        'chain_mode': chain_mode,
        'is_oracle': is_oracle,
        'total_samples': total_samples,
        'completion_mae': comp_mae,
        'completion_rmse': comp_rmse,
        'completion_mae_phys': comp_mae_phys,
        'completion_rmse_phys': comp_rmse_phys,
        'completion_r2': comp_r2,
        'completion_whff_phys': comp_whff_p,
        **all_results
    }

    # [FIX P0-2] 验证阶段(split='val')绝不能覆写 test_{mode_str}.npy！
    # 否则 run_ablation.py / run_sensitivity.py 会误判测试已完成而静默跳过测试集评估。
    mode_str = f"{chain_mode}_oracle" if is_oracle else chain_mode
    prefix = "test" if str(split).strip().lower() == "test" else f"{split}"
    test_path = os.path.join(cfg.output_dir, f'{prefix}_{mode_str}.npy')
    np.save(test_path, test_results)
    print(f"💾 Results saved to: {test_path}")

    # 返回多步平均MAE，用于early stopping
    multi_step_mae = {step: all_results[f'step{step}']['mae']
                      for step in cfg.multi_step_predictions
                      if f'step{step}' in all_results}
    avg_mae = sum(multi_step_mae.values()) / max(len(multi_step_mae), 1)

    if return_completion:
        return all_results, avg_mae, comp_mae
    return all_results, avg_mae


def parse_args():
    """解析命令行参数。

    链路模式只作为 Config 的输入，不再改写 sys.argv：
    输出目录由 Config(chain_mode=...) 统一决定，训练与测试因此天然一致。
    """
    chain_mode = None
    force_oracle = False
    disable_oracle = False

    for arg in sys.argv[1:]:
        low = arg.lower()
        if low in ("--oracle", "-o"):
            force_oracle = True
        elif low in ("--no-oracle",):
            disable_oracle = True
        elif arg.upper() in Config.CHAIN_MODES:
            chain_mode = arg.upper()
        else:
            print(f"⚠️  忽略未知参数: {arg}")

    return chain_mode, force_oracle, disable_oracle


def build_test_loader(cfg, norm, actual_pred_steps):
    """构建测试集 DataLoader（多步预测取最大步长，与训练时一致）。"""
    # [FIX] Windows 兼容性：num_workers=0 避免 shm.dll 加载失败
    effective_num_workers = 0 if platform.system() == 'Windows' else cfg.num_workers
    if effective_num_workers == 0 and cfg.num_workers > 0:
        print(f"⚠️  Windows 系统检测到，num_workers 从 {cfg.num_workers} 强制设为 0（避免 DLL 加载错误）")

    test_dataset = SlidingWindowDataset(
        cfg.test_npy, normalizer=norm,
        input_steps=cfg.input_steps, pred_steps=actual_pred_steps,
        phys_channels=cfg.phys_channels
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=effective_num_workers
    )
    print(f"✅ Test dataset loaded: {len(test_dataset)} samples")
    return test_loader


def _infer_refiner_config(in_ch, cfg):
    """根据 Refiner 输入通道数反推 (phys_channels, n_wavelet_levels)。

    Refiner 输入 = phys_channels + 5(几何3 + 掩码2) + wavelet_feature_channels(levels)
    """
    default_phys = int(cfg.phys_channels)
    default_levels = int(getattr(cfg, 'n_wavelet_levels', 1))

    if default_phys + 5 + wavelet_feature_channels(default_levels) == in_ch:
        return default_phys, default_levels

    for levels in range(1, 5):
        phys = in_ch - 5 - wavelet_feature_channels(levels)
        if 1 <= phys <= default_phys:
            print(f"ℹ️  Inferred Refiner config from checkpoint: phys_channels={phys}, n_wavelet_levels={levels}")
            return phys, levels

    print(f"⚠️  无法从 in_channels={in_ch} 反推 Refiner 配置，回退到 config 默认值")
    return default_phys, default_levels


def build_refiner_from_checkpoint(ckpt, cfg, device):
    """从 checkpoint 中重建 ResidualRefiner。

    Returns:
        (R, refiner_phys_channels, refiner_n_wavelet_levels)
    """
    refiner_state = ckpt.get('refiner', None)
    if not getattr(cfg, 'use_refiner', True):
        print("ℹ️  Refiner disabled by PWGAIN_REFINER=0, Refiner will be skipped")
        return None, cfg.phys_channels, int(getattr(cfg, 'n_wavelet_levels', 1))
    if refiner_state is None:
        print("ℹ️  No refiner weights in checkpoint, Refiner will be skipped")
        return None, cfg.phys_channels, int(getattr(cfg, 'n_wavelet_levels', 1))

    enc1_weight = refiner_state.get('enc1.0.conv.weight', None)
    if enc1_weight is None:
        print("⚠️  Cannot infer Refiner in_channels from checkpoint, Refiner will be skipped")
        return None, cfg.phys_channels, int(getattr(cfg, 'n_wavelet_levels', 1))

    in_ch = int(enc1_weight.shape[1])
    base_filter = int(enc1_weight.shape[0])
    print(f"📐 Inferring Refiner from checkpoint: in_channels={in_ch}, base_filter={base_filter}")

    R = ResidualRefiner(in_channels=in_ch, base_filter=base_filter).to(device)
    R.load_state_dict(refiner_state)
    R.eval()

    refiner_phys_channels, refiner_n_wavelet_levels = _infer_refiner_config(in_ch, cfg)
    print(f"✅ Refiner loaded: {len(refiner_state)} tensors, "
          f"phys_channels={refiner_phys_channels}, wavelet_levels={refiner_n_wavelet_levels}")
    return R, refiner_phys_channels, refiner_n_wavelet_levels


def test_joint(chain_mode=None, force_oracle=False, disable_oracle=False):
    """加载联合训练权重，在测试集上评估指定链路。"""
    cfg = Config(chain_mode=chain_mode)
    chain_mode = cfg.chain_mode
    device = cfg.device

    # [FIX] 预测器输入口径（fill）也必须切目录：训练端 train_joint.py:168-169 先拼
    # _vfill、再拼 _wv，测试端只拼 _wv 就会去 <out>_25d_wv... 找，而权重实际在
    # <out>_25d_vfill_wv... 下。顺序必须和训练端保持一致，否则后缀顺序对不上。
    from untils.pred_input import isolate_output_dir as isolate_vfill_dir
    cfg.pred_input_mode = resolve_mode(cfg)
    isolate_vfill_dir(cfg)

    # [FIX] 测试端也按 wavelet 变量切目录，和训练端 isolate_output_dir 保持一致；
    # 否则训练开了 PWGAIN_JOINT_WAVE 后，test 会去不带 _wv 后缀的目录找 joint_best.pth。
    from untils.joint_wavelet import resolve_wave, isolate_output_dir
    cfg.joint_wavelet_weight, cfg.joint_wavelet_hf_only = resolve_wave(cfg)
    isolate_output_dir(cfg)

    print(f"\n{'='*60}")
    print(f"Joint Model Testing Configuration:")
    print(f"  Device: {device}")
    print(f"  Chain Mode: {chain_mode}")
    print(f"  Output Dir: {cfg.output_dir}")
    print(f"{'='*60}\n")

    # 1. 加载 checkpoint（包含 normalizer / G / P / R）
    _ckpt_override = os.environ.get("PWGAIN_JOINT_CKPT", "").strip()
    model_path = _ckpt_override or os.path.join(cfg.output_dir, 'joint_best.pth')
    if _ckpt_override:
        print(f"[Info] 使用外部联合权重: {model_path}")
    if not os.path.exists(model_path):
        # 冒烟只跑少数 epoch 时，验证集评估（eval_val_epochs=5）未触发，可能只有 last 没 best
        last_path = os.path.join(cfg.output_dir, 'joint_last.pth')
        if os.path.exists(last_path):
            print("⚠️  joint_best.pth 不存在（早停/冒烟未触发 best 保存），回退用 joint_last.pth")
            model_path = last_path
        else:
            raise FileNotFoundError(
                f"❌ Checkpoint not found: {model_path}\n"
                f"   请先运行: python train_joint.py {chain_mode}"
            )

    print(f"📦 Loading checkpoint from: {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    norm = ckpt['normalizer']

    # 循环填充必须跟训练时一致（消融 False 的权重不能用 True 的边界口径推理）
    _ck_cfg = ckpt.get("cfg", {}) or {}
    def _ck_get(key, default):
        if isinstance(_ck_cfg, dict):
            return _ck_cfg.get(key, default)
        return getattr(_ck_cfg, key, default)
    _use_circ = _ck_get("use_circular_pad", cfg.use_circular_pad)
    _use_topo = _ck_get("use_topology", cfg.use_topology)
    _use_sg = _ck_get("use_simplegate", cfg.use_simplegate)
    set_circular_padding(_use_circ)
    set_topology(_use_topo)
    set_use_simplegate(_use_sg)
    print(f"[Info] circular padding = {_use_circ}, topology = {_use_topo}, simplegate = {_use_sg}")
    # 预测器输入口径同样要跟训练一致（fill/recon），旧 ckpt 缺该字段则按 recon
    print(f"[Info] pred_input_mode = {adopt_ckpt_mode(cfg, ckpt)}")
    # 结构消融开关（NAF/轴向注意力）也要跟训练时一致，否则 load_state_dict 形状不匹配
    _use_naf = _ck_get("use_nafblock", cfg.use_nafblock)
    _use_axial = _ck_get("use_axial_w", cfg.use_axial_w)
    _use_kgpm = _ck_get("use_kgpm", cfg.use_kgpm)
    _use_wavelet = _ck_get("use_wavelet", cfg.use_wavelet)
    _use_cue = _ck_get("use_cue", cfg.use_cue)
    cfg.use_kgpm = bool(_use_kgpm)
    cfg.use_wavelet = bool(_use_wavelet)
    cfg.use_cue = bool(_use_cue)
    from untils.refiner import set_refiner_use_kgpm
    set_refiner_use_kgpm(cfg.use_kgpm)
    print(f"[Info] use_nafblock = {_use_naf}, use_axial_w = {_use_axial}")
    print(f"[Info] use_cue = {cfg.use_cue}, use_kgpm = {cfg.use_kgpm}, use_wavelet = {cfg.use_wavelet}")

    # [FIX] 测试集使用多步预测的最大步长，确保能评估所有配置的步长
    actual_pred_steps = max(cfg.multi_step_predictions) if hasattr(cfg, 'multi_step_predictions') else cfg.pred_steps

    # 2. 构建测试集
    test_loader = build_test_loader(cfg, norm, actual_pred_steps)

    # 3. 构建并加载模型
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter, use_cue=True,
                      use_nafblock=_use_naf, use_axial_w=_use_axial).to(device)
    P = WindFieldPredictor(input_channels=1, hidden_channels=cfg.hidden_channels,
                           num_layers=cfg.num_layers, kernel_size=3,
                           pred_steps=actual_pred_steps).to(device)

    G.load_state_dict(ckpt['model'])
    P.load_state_dict(ckpt['predictor'])
    G.eval()
    P.eval()
    print("✅ G, P loaded")

    R, refiner_phys_channels, refiner_n_wavelet_levels = build_refiner_from_checkpoint(ckpt, cfg, device)

    # 4. 在测试集上评估
    print(f"\n🧪 Evaluating on test set (Chain: {chain_mode})...")
    all_results, avg_mae = evaluate_on_test(
        G, P, R, refiner_phys_channels, refiner_n_wavelet_levels,
        test_loader, norm, cfg, device, chain_mode=chain_mode
    )

    # 5. C6: Oracle 上界评估（D链路默认执行，可用 --no-oracle 关闭）
    run_oracle = force_oracle or (chain_mode == "D" and not disable_oracle)
    if run_oracle:
        print(f"\n🔮 Computing Oracle Upper Bound (complete data, no missing)...")
        evaluate_on_test(
            G, P, R, refiner_phys_channels, refiner_n_wavelet_levels,
            test_loader, norm, cfg, device, chain_mode=chain_mode, is_oracle=True
        )

    print(f"\n{'='*60}")
    print(f"✅ Testing Completed!")
    print(f"   Chain Mode: {chain_mode}")
    print(f"   Multi-step Avg MAE: {avg_mae:.6f}")
    print(f"   Checkpoint: {model_path}")
    print(f"   Output Directory: {cfg.output_dir}")
    print(f"{'='*60}\n")


def main():
    chain_mode, force_oracle, disable_oracle = parse_args()
    test_joint(chain_mode=chain_mode, force_oracle=force_oracle, disable_oracle=disable_oracle)


if __name__ == "__main__":
    main()