# -*- coding: utf-8 -*-
"""ERA5 跨域泛化评估（只推理，不训练）。

用已经训练好的雷达 checkpoint（joint_best.pth）直接在 dataset/era5_split 上
做前向推理，评估补全（以及可选的 1 步预测）在 ERA5 上的表现。

评估口径（口径 A：人工挖洞 + 观测区真值）：
  ERA5 自身的缺失像素真值是填充的 0（物理上"没有这个格点的数据"），
  与雷达"观测不到但有真值"的语义不同，直接用缺失区算 MAE 没有可比 ground truth。
  因此本脚本只在 ERA5 的**有效观测区**（obs*rel=1）随机挖洞，用遮挡前的观测值
  作为真值，评估补全精度。真实缺失区另行统计"鲁棒性"副指标（真值为填充 0，
  仅作参考，不用于结论）。

归一化口径（--norm-mode）：
  ckpt : 沿用 checkpoint 的 minmax 统计量（雷达径向速度域）—— 严格零样本迁移。
         注意 ERA5 的 w 有约 10% 像素超过 hi=7.84，模型输出被 tanh 限制在
         [-1,1]，换算后物理上不可能超过 hi，这部分像素注定错，会拉高 MAE。
  era5 : 用 ERA5 观测区重新 fit 同一套 minmax（只换线性映射，网络权重不变）。
         这测的是「网络结构迁移能力」，不再算零样本。
  both : 两种口径都跑并分别成表（推荐，论文里两种数值都要能自洽解释）。

其他设计：
  1. 不训练、不改 config.py、不改任何已有权重，只加载 checkpoint 推理。
  2. input_steps 显式可控（--input-steps），因为 ERA5 的时间步长与雷达 6min
     完全不同，窗口长度必须由使用者按物理时间口径自己决定。
  3. 指标先换算回物理单位再统计，并保留 Zero / Nearest 两个基线做相对比较。
  4. 只评估 target 帧，不做整段历史的平均。
  5. 指标集为 MAE/RMSE/MAPE/R²/W-HFF/CC，全部在物理单位、mask 区域内统计；
     MAPE 跳过近零真值，R² 全局计算且可为负。

用法示例：
    python eval_era5.py                              # 两种归一化口径都跑
    python eval_era5.py --norm-mode ckpt             # 只看零样本迁移
    python eval_era5.py --norm-mode era5             # 只看换归一化后的上限
    python eval_era5.py --range-filter               # 额外报告值域内子集
    python eval_era5.py --mask-ratio 0.3             # 挖洞比例 30%
    python eval_era5.py --input-steps 1              # 单帧上下文
    python eval_era5.py --input-steps 3 --limit 20   # 冒烟
    python eval_era5.py --with-predict               # 额外评估 1 步预测
"""

import os
import argparse
import sys

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import Config
from untils.data import (
    SlidingWindowDataset, crop_to, build_generator_inputs, Normalizer,
    ORI_H, ORI_W, PAD_TOP, PAD_LEFT, PAD_H, PAD_W,
)
from untils.refiner import apply_refiner, ResidualRefiner
from untils.pred_input import (select_pred_v_series, resolve_mode,
                               adopt_ckpt_mode)
from model import UNetGenerator
from predictor import WindFieldPredictor
from train import make_training_cue, build_contextual_fusion
from compare.common import metrics


def parse_args():
    p = argparse.ArgumentParser(description="ERA5 跨域评估（推理 only）")
    p.add_argument("--split", default="test", choices=["train", "val", "test"],
                   help="使用 era5_split 的哪一份划分（默认 test）")
    p.add_argument("--input-steps", type=int, default=None,
                   help="显式指定历史窗口长度；缺省用 checkpoint 内嵌 cfg.input_steps")
    p.add_argument("--chain", default="D", choices=list(Config.CHAIN_MODES),
                   help="checkpoint 来源链路（默认 D = 联合训练）")
    p.add_argument("--ckpt", default=None,
                   help="checkpoint 路径；缺省用 Config(chain_mode) 的 output_dir/joint_best.pth")
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 个窗口（冒烟）")
    p.add_argument("--mask-ratio", type=float, default=0.3,
                   help="在 ERA5 观测区人工挖洞的总比例（默认 0.3）")
    p.add_argument("--scatter-ratio", type=float, default=0.05,
                   help="散点占挖洞总量的比例（默认 0.05，其余为块状）")
    p.add_argument("--seed", type=int, default=2026, help="挖洞随机种子")
    p.add_argument("--norm-mode", default="both",
                   choices=["ckpt", "era5", "both"],
                   help="归一化统计量来源：ckpt=沿用 checkpoint（零样本迁移），"
                        "era5=用 ERA5 观测区重新 fit（只换线性映射），both=两种都跑")
    p.add_argument("--range-filter", action="store_true",
                   help="额外只统计真值落在 [lo,hi] 内的像素"
                        "（排除模型结构上不可能预测对的样本）")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--with-predict", action="store_true",
                   help="同时评估 1 步预测（时间口径与雷达不同，结论仅供参考）")
    p.add_argument("--no-refiner", action="store_true",
                   help="只用 GAIN 主干，跳过 Refiner")
    p.add_argument("--out-csv", default="era5_eval.csv",
                   help="结果 CSV 路径（默认 era5_eval.csv；传空字符串可关闭导出）")
    p.add_argument("--grid", default="real", choices=["real", "padded"],
                   help="指标统计网格：real=只用 ERA5 真实 H×W 区域（默认，与基线同口径）；"
                        "padded=用 replicate 补齐后的 85×125（旧口径，会稀释误差，与基线不可比）")
    return p.parse_args()


def to_physical(v_norm, lo, hi):
    """归一化 [-1,1] -> 物理单位；输入/输出均为 numpy。"""
    return (v_norm + 1.0) * 0.5 * (hi - lo) + lo


def crop_hw(x, h=ORI_H, w=ORI_W):
    """按 H, W 最后两维裁剪（crop_to 只适用于 H/W 在末尾的张量）。"""
    if isinstance(x, torch.Tensor):
        return x[..., PAD_TOP:PAD_TOP + h, PAD_LEFT:PAD_LEFT + w]
    x = np.asarray(x)
    return x[..., PAD_TOP:PAD_TOP + h, PAD_LEFT:PAD_LEFT + w]


def _first_value_shift(x, mask):
    """径向最近邻基线：沿 H（门距/纬度）方向取最近的有效样本。

    支持 [B, T, H, W] 与 [B, H, W]（内部统一插成带 T 维）。

    Args:
        x:    已裁剪到 85*125 的数值场
        mask: 同形状，>0.5 表示该像素有观测
    """
    squeeze = x.ndim == 3
    if squeeze:
        x = x[:, None]
        mask = mask[:, None]
    B, T, H, W = x.shape
    valid = mask > 0.5
    idx = np.arange(H).reshape(1, 1, H, 1)
    big = np.where(valid, idx, 10 ** 6)
    nearest = np.minimum.accumulate(big, axis=2)
    nearest = np.where(nearest >= 10 ** 6,
                       np.full_like(nearest, H - 1), nearest)
    out = np.take_along_axis(x, nearest.astype(np.int64), axis=2)
    out = np.where(valid, x, out)
    return out[:, 0] if squeeze else out


def load_refiner_from_checkpoint(ckpt, device):
    """从 checkpoint 的 'refiner' 键直接重建 ResidualRefiner。

    结构与通道数完全由权重形状决定，不依赖 Config 默认值：
      refiner['enc1.0.conv.weight'] -> [base_filter, in_channels, k, k, k]

    Returns:
        R: 已加载权重的 ResidualRefiner（eval 模式）；checkpoint 无 Refiner 时返回 None
    """
    state = ckpt.get("refiner", None)
    if state is None:
        print("[WARN] checkpoint 中不含 'refiner' 权重，仅评估 GAIN 主干")
        return None

    enc1 = state.get("enc1.0.conv.weight", None)
    if enc1 is None:
        raise KeyError("checkpoint['refiner'] 缺少 enc1.0.conv.weight，无法确定 Refiner 结构")

    base_filter = int(enc1.shape[0])
    in_channels = int(enc1.shape[1])
    print(f"[Refiner] from .pth: in_channels={in_channels}, base_filter={base_filter}")

    R = ResidualRefiner(in_channels=in_channels, base_filter=base_filter).to(device)
    R.load_state_dict(state, strict=True)
    print(f"[OK] Refiner 权重已加载: {len(state)} tensors, strict=True")
    R.eval()
    return R


def build_models(ckpt, cfg, device, pred_steps):
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True, use_axial_w=True).to(device)
    P = WindFieldPredictor(input_channels=1,
                           hidden_channels=cfg.hidden_channels,
                           num_layers=cfg.num_layers, kernel_size=3,
                           pred_steps=pred_steps).to(device)
    G.load_state_dict(ckpt["model"])
    P.load_state_dict(ckpt["predictor"])
    G.eval()
    P.eval()
    return G, P


def build_block_hole(obs, rng, mask_ratio, scatter_ratio):
    """ERA5 格点场专用人工挖洞：多块状为主 + 少量散点。

    为什么不用雷达的结构楔掩码（generate_pure_structural_missing_mask /
    generate_v2d_structural_missing_mask）：
      ERA5 是规则经纬网格的再分析产品，没有雷达的方位角/波束几何，
      实测 test.npy 为 61x61、观测率恒 0.951、仅第 0/5/46 列恒定缺失，
      与雷达"逐帧随机的楔形遮挡"性质完全不同，硬套楔形掩码等于人为
      引入雷达伪影，评估结果既不代表 ERA5 也不代表雷达场景。
    改用什么：格点场的真实退化通常是成片区域坏值（仪器故障、轨道缺口），
    因此以随机矩形块为主，再补少量散点，使其占满目标比例。

    Args:
        obs:         [H, W] 观测掩膜（>0.5 表示该像素有观测）
        rng:         numpy Generator
        mask_ratio:  目标遮挡比例（相对观测像素数）
        scatter_ratio: 散点占总遮挡量的比例（少量）

    Returns:
        hole: [H, W] float32，1.0 表示被挖掉
    """
    H, W = obs.shape
    valid = obs > 0.5
    n_valid = int(valid.sum())
    if n_valid == 0:
        return np.zeros((H, W), dtype=np.float32)

    target_n = max(1, int(round(n_valid * float(mask_ratio)))
                   ) if mask_ratio > 0 else 0
    if target_n == 0:
        return np.zeros((H, W), dtype=np.float32)

    n_scatter = int(round(target_n * float(scatter_ratio)))
    n_block = target_n - n_scatter

    hole = np.zeros((H, W), dtype=np.float32)

    def _count():
        return int(((hole > 0.5) & valid).sum())

    n_block = target_n - n_scatter

    # 多块状覆盖：块尺寸相对网格比例随机，逐块累加直到达到目标量。
    # 块只增不回收——若最后一块略超目标，保持整块（宁可略超也不打碎形态）。
    guard = 0
    while _count() < n_block and guard < 64:
        guard += 1
        bh = max(2, int(round(rng.uniform(0.10, 0.28) * H)))
        bw = max(2, int(round(rng.uniform(0.10, 0.28) * W)))
        bh = min(bh, H)
        bw = min(bw, W)
        sh = int(rng.integers(0, max(1, H - bh + 1)))
        sw = int(rng.integers(0, max(1, W - bw + 1)))
        hole[sh:sh + bh, sw:sw + bw] = 1.0

    # 少量散点补足剩余量（散点占总量 scatter_ratio）
    still = target_n - _count()
    if still > 0:
        idx = np.flatnonzero(valid & ~(hole > 0.5))
        if idx.size > 0:
            pick = rng.choice(idx, size=min(still, idx.size), replace=False)
            flat = hole.reshape(-1)
            flat[pick] = 1.0
            hole = flat.reshape(H, W)

    # [FIX P0-3] 仅在有效观测格点上挖洞，防止无效格点混入评估
    return (hole * valid.astype(np.float32)).astype(np.float32)


def accumulate(acc, pred, target, mask, data_range):
    """累加 MAE / RMSE / MAPE / R² / W-HFF / CC；pred/target/mask 均为 [B, H, W]。"""
    m = mask > 0.5
    if not m.any():
        return 0
    p = pred[m].astype(np.float64)
    t = target[m].astype(np.float64)
    diff = p - t
    acc["ae"] += float(np.abs(diff).sum())
    acc["se"] += float((diff ** 2).sum())
    acc["n"] += int(m.sum())
    # W-HFF / CC 逐 batch 记录，最后平均
    acc["whff"].append(metrics.whff(pred, target, mask))
    acc["cc"].append(metrics.cc(pred, target, mask))
    # MAPE：近零真值跳过
    safe = np.abs(t) > 1e-6
    if safe.any():
        acc["mape_sum"] += float(np.sum(np.abs(diff[safe]) / np.abs(t[safe])))
        acc["mape_n"] += int(safe.sum())
    # R² 用真值一阶/二阶矩
    acc["sum_t"] += float(t.sum())
    acc["sum_t2"] += float((t ** 2).sum())
    return int(m.sum())


def new_acc():
    return {"ae": 0.0, "se": 0.0, "n": 0, "whff": [], "cc": [],
            "mape_sum": 0.0, "mape_n": 0, "sum_t": 0.0, "sum_t2": 0.0}


def finish(acc):
    n = max(acc["n"], 1)
    def _avg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")
    ss_tot = acc["sum_t2"] - acc["sum_t"] ** 2 / n
    r2 = 1.0 - acc["se"] / ss_tot if ss_tot > 1e-12 else float("nan")
    mape = (100.0 * acc["mape_sum"] / acc["mape_n"]
            if acc["mape_n"] else float("nan"))
    return {
        "MAE": acc["ae"] / n,
        "RMSE": float(np.sqrt(acc["se"] / n)),
        "MAPE(%)": mape,
        "R2": r2,
        "W-HFF": _avg(acc["whff"]),
        "CC": _avg(acc["cc"]),
        "pixels": acc["n"],
    }


def print_table(title, rows):
    print(f"\n{title}")
    print("-" * 112)
    print(f"{'方法':<22}{'MAE':>10}{'RMSE':>10}{'MAPE(%)':>10}{'R2':>10}"
          f"{'W-HFF':>10}{'CC':>10}{'有效像素':>14}")
    print("-" * 112)
    for name, r in rows:
        print(f"{name:<22}{r['MAE']:>10.4f}{r['RMSE']:>10.4f}"
              f"{r['MAPE(%)']:>10.2f}{r['R2']:>10.4f}"
              f"{r['W-HFF']:>10.4f}{r['CC']:>10.4f}{r['pixels']:>14d}")
    print("-" * 112)


def build_loader(npy, normalizer, in_steps, cfg, limit, batch_size):
    ds = SlidingWindowDataset(npy, normalizer=normalizer, input_steps=in_steps,
                              pred_steps=1, phys_channels=cfg.phys_channels)
    if limit is not None:
        ds.length = min(ds.length, limit)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size,
                                         shuffle=False, num_workers=0)
    return ds, loader


def eval_pass(args, cfg, G, P, R, npy, in_steps, loader, device, normalizer,
              target_t, ssim_range, real_mask=None):
    """按给定归一化口径跑一遍评估，返回 (rows, pred_rows)。

    Args:
        normalizer: 决定输入/输出的线性映射；网络权重不变
    """
    lo = float(normalizer.lo[0])
    hi = float(normalizer.hi[0])

    acc_model = new_acc()
    acc_zero = new_acc()
    acc_nn = new_acc()
    acc_pred = new_acc()
    acc_pred_zero = new_acc()

    acc_model_r = new_acc()
    acc_zero_r = new_acc()
    acc_nn_r = new_acc()

    rng = np.random.default_rng(args.seed)

    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in tqdm(loader, desc="ERA5 eval", leave=False):
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)

            valid_h = hm * hr

            # 只在 target 帧的观测区挖洞（多块状为主 + 少量散点），
            # 被挖掉的观测值作为真值
            obs_np = valid_h[:, 0, target_t].cpu().numpy()
            hole = np.zeros_like(obs_np, dtype=np.float32)
            for b in range(obs_np.shape[0]):
                hole[b] = build_block_hole(
                    obs_np[b], rng,
                    float(args.mask_ratio), float(args.scatter_ratio))

            hole_t = torch.from_numpy(hole).to(device)[:, None, None]
            hm_eff = hm.clone()
            hm_eff[:, :, target_t:target_t + 1] = (
                hm[:, :, target_t:target_t + 1] * (1.0 - hole_t))
            valid_eff = hm_eff * hr

            cue, em = make_training_cue(hx, hm_eff, hr, hm_eff, target_t)
            if not getattr(cfg, "use_cue", True):
                cue = torch.zeros_like(cue)
            xb = build_contextual_fusion(hx, em, cue, torch.zeros_like(hx), 0.)
            xb, em = build_generator_inputs(xb, em)

            vcomp = G(xb, em)

            if R is not None:
                # [FIX P1-1] 传入已挖洞的 hx * hm_eff，阻断人工缺失区内辅助气象变量泄露
                xin_t = hx[:, :, target_t:target_t + 1] * hm_eff[:, :, target_t:target_t + 1]
                v_refined = apply_refiner(
                    R, vcomp[:, :, target_t],
                    xin_t,
                    hm_eff[:, :, target_t],
                    hr[:, :, target_t],
                    valid_eff[:, :, target_t],
                    cfg, device)
                vcomp = vcomp.clone()
                vcomp[:, :, target_t:target_t + 1] = v_refined.unsqueeze(2)

            # 只在 target 帧、且被人工挖掉的观测像素上评估
            eval_mask = crop_hw((valid_h[:, :, target_t:target_t + 1]
                                 * hole_t))[:, 0, 0].cpu().numpy()
            if real_mask is not None:
                # 去掉 replicate 补齐带：只保留 ERA5 真实网格，才能与基线同口径比较
                eval_mask = eval_mask * real_mask.astype(np.float32)

            vphys = to_physical(crop_hw(vcomp[:, :, target_t:target_t + 1])[:, 0, 0]
                                .cpu().numpy(), lo, hi)
            gt_phys = to_physical(crop_hw(hx[:, 0:1, target_t:target_t + 1])[:, 0, 0]
                                  .cpu().numpy(), lo, hi)

            accumulate(acc_model, vphys, gt_phys, eval_mask, ssim_range)
            accumulate(acc_zero, np.zeros_like(gt_phys), gt_phys, eval_mask,
                       ssim_range)

            obs_in = crop_hw(xb[:, 0:1, target_t:target_t + 1])[:, 0, 0].cpu().numpy()
            gmask = crop_hw(hm_eff[:, :, target_t:target_t + 1])[:, 0, 0].cpu().numpy()
            gmask = gmask * crop_hw(hr[:, :, target_t:target_t + 1])[:, 0, 0].cpu().numpy()
            nn_v = _first_value_shift(obs_in, gmask)
            accumulate(acc_nn, to_physical(nn_v, lo, hi), gt_phys, eval_mask,
                       ssim_range)

            # 值域内子集：真值落在 [lo,hi] 的像素（模型理论上可以预测对）
            if args.range_filter:
                in_range = (gt_phys >= lo) & (gt_phys <= hi)
                sub = eval_mask * in_range.astype(np.float32)
                accumulate(acc_model_r, vphys, gt_phys, sub, ssim_range)
                accumulate(acc_zero_r, np.zeros_like(gt_phys), gt_phys, sub,
                           ssim_range)
                accumulate(acc_nn_r, to_physical(nn_v, lo, hi), gt_phys, sub,
                           ssim_range)

            if args.with_predict:
                # 人工洞掩码扩成整窗（只有 target 帧有洞），供 fill 口径使用
                art_full = torch.zeros_like(hm_eff)
                art_full[:, :, target_t:target_t + 1] = hole_t
                pred_v = select_pred_v_series(vcomp, hx, art_full,
                                              resolve_mode(cfg))
                pin = pred_v  # 只用风速通道 V
                out = P(pin.permute(0, 2, 1, 3, 4))[:, 0:1]

                pred_phys = to_physical(crop_to(out)[:, 0, 0].cpu().numpy(), lo, hi)
                fut_phys = to_physical(crop_to(fx[:, 0:1])[:, 0, 0].cpu().numpy(), lo, hi)
                fmask = crop_to((fm * fr)[:, 0:1])[:, 0, 0].cpu().numpy()
                if real_mask is not None:
                    fmask = fmask * real_mask.astype(np.float32)
                accumulate(acc_pred, pred_phys, fut_phys, fmask, ssim_range)
                accumulate(acc_pred_zero, np.zeros_like(fut_phys),
                           fut_phys, fmask, ssim_range)

    model_name = "Ours"
    rows = [
        ("zero", finish(acc_zero)),
        ("nearest", finish(acc_nn)),
        (model_name, finish(acc_model)),
    ]
    rows_r = []
    if args.range_filter and acc_model_r["n"] > 0:
        rows_r = [
            ("zero (值域内)", finish(acc_zero_r)),
            ("nearest (值域内)", finish(acc_nn_r)),
            (model_name + " (值域内)", finish(acc_model_r)),
        ]

    pred_rows = []
    if args.with_predict and acc_pred["n"] > 0:
        pred_rows = [
            ("zero (预测填 0)", finish(acc_pred_zero)),
            ("Ours (1步预测)", finish(acc_pred)),
        ]
    return rows, rows_r, pred_rows


def main():
    args = parse_args()
    cfg = Config(chain_mode=args.chain)
    device = torch.device(cfg.device)

    ckpt_path = args.ckpt or os.path.join(cfg.output_dir, "joint_best.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]
    # [口径] 与雷达侧一致：vfill 权重的 P 吃的是"只填孔、其余保持观测"。
    # 旧 ckpt 没有 pred_input_mode 字段 → 自动按 recon，历史 ERA5 结果照旧可复现。
    pred_input_mode = adopt_ckpt_mode(cfg, ckpt)
    ckpt_cfg = ckpt.get("cfg", {}) or {}
    if isinstance(ckpt_cfg, dict):
        ccfg = ckpt_cfg
    elif hasattr(ckpt_cfg, "to_dict"):
        ccfg = ckpt_cfg.to_dict()
    else:
        ccfg = {}

    pred_steps_ckpt = int(ccfg.get("pred_steps", cfg.pred_steps))
    in_steps = int(args.input_steps if args.input_steps is not None
                   else ccfg.get("input_steps", cfg.input_steps))

    npy = os.path.join(ROOT, "dataset", "era5_split", f"{args.split}.npy")
    if not os.path.exists(npy):
        raise FileNotFoundError(f"ERA5 数据不存在: {npy}")

    print("=" * 78)
    print("ERA5 跨域泛化评估（推理 only）")
    print(f"  checkpoint   : {ckpt_path}  (epoch={ckpt.get('epoch')})")
    print(f"  链路         : {cfg.chain_mode}")
    print(f"  ERA5 split   : {args.split}  ->  {npy}")
    print(f"  input_steps  : {in_steps}"
          f"{'  (来自 checkpoint cfg)' if args.input_steps is None else '  (命令行显式指定)'}")
    print(f"  预测步长     : {pred_steps_ckpt}")
    print(f"  预测器输入口径: {pred_input_mode}"
          f" ({'G 整窗重建' if pred_input_mode == 'recon' else '只填孔、其余用观测'})")
    print(f"  归一化口径   : {args.norm_mode}")
    print(f"  checkpoint 归一化: lo={norm.lo[0]:.4f} hi={norm.hi[0]:.4f}")
    print("=" * 78)

    # ERA5 观测区 V 极差（保留变量，仅用于历史签名，指标计算不再依赖）
    raw = np.load(npy)
    obs_all = raw[..., 7]
    vv = raw[..., 0].astype(np.float64)[obs_all > 0.5]
    vv = vv[np.isfinite(vv)]
    ssim_range = max(float(vv.max() - vv.min()), 1e-6)
    print(f"人工挖洞比例           : {args.mask_ratio:.2f}（块状 {1-args.scatter_ratio:.0%}"
          f" + 散点 {args.scatter_ratio:.0%}，仅在 obs*rel=1 的观测区）")

    # 真实网格掩膜：ERA5 为 H0×W0，dataset 会 replicate 补齐到 91×128 再裁 85×125，
    # 补齐带不是真实数据（复制了边缘值），必须排除，否则误差被稀释、与基线口径不一致。
    real_mask = None
    if args.grid == "real":
        h0, w0 = int(raw.shape[1]), int(raw.shape[2])
        canvas = np.zeros((PAD_H, PAD_W), dtype=np.float32)
        pt = max(0, (PAD_H - h0) // 2)
        pl = max(0, (PAD_W - w0) // 2)
        canvas[pt:pt + h0, pl:pl + w0] = 1.0
        real_mask = (crop_hw(canvas) > 0.5).astype(np.float32)
        print(f"指标统计网格           : 仅 ERA5 真实 {h0}x{w0} 区"
              f"（crop 后 {int(real_mask.sum())} 像素/帧，与基线同口径）")
    else:
        print("指标统计网格           : replicate 补齐的 85x125（旧口径，误差被稀释，与基线不可比）")

    norm_era5 = None
    if args.norm_mode in ("era5", "both"):
        norm_era5 = Normalizer(method="minmax", clip_percentile=99.5,
                               num_channels=cfg.phys_channels)
        norm_era5.fit(raw[..., :cfg.phys_channels], obs_all > 0.5)
        print(f"ERA5 归一化统计量      : lo={norm_era5.lo[0]:.4f} "
              f"hi={norm_era5.hi[0]:.4f}  (观测区 99.5% 分位)")
        over = float((vv > float(norm.hi[0])).mean())
        print(f"真值超出 ckpt hi 比例  : {over:.2%}（这部分模型结构上无法预测对）")
    del raw, obs_all, vv

    G, P = build_models(ckpt, cfg, device, pred_steps_ckpt)
    R = None
    if not args.no_refiner:
        R = load_refiner_from_checkpoint(ckpt, device)

    target_t = min(int(getattr(cfg, "target_idx", 0)), in_steps - 1)

    modes = ["ckpt", "era5"] if args.norm_mode == "both" else [args.norm_mode]
    out = []
    for mode in modes:
        use_norm = norm if mode == "ckpt" else norm_era5
        ds, loader = build_loader(npy, use_norm, in_steps, cfg,
                                  args.limit, args.batch_size)
        print(f"\n样本窗口数 [{mode}] : {len(ds)}")
        rows, rows_r, pred_rows = eval_pass(
            args, cfg, G, P, R, npy, in_steps, loader, device, use_norm,
            target_t, ssim_range, real_mask)
        tag = "ckpt 归一化(零样本)" if mode == "ckpt" else "ERA5 归一化(换线性映射)"
        print_table(
            f"表 A[{tag}]：观测区人工挖洞补全（ERA5 {args.split}，"
            f"挖洞 {args.mask_ratio:.0%}，物理单位）", rows)
        if rows_r:
            print_table(f"表 A'[{tag}]：仅真值落在 [lo,hi] 内的像素", rows_r)
        if pred_rows:
            print_table(f"表 B[{tag}]：1 步预测（时间口径与雷达不同，仅供参考）",
                        pred_rows)
        out.append((mode, rows, rows_r, pred_rows))

    print("\n[说明] ckpt 归一化是严格零样本迁移，但 ERA5 有约 10% 像素超出 hi，"
          "这部分误差来自输出 tanh 上限而非补全能力；era5 归一化只换线性映射、"
          "网络权重不变，衡量网络结构迁移能力。两者请分别引用，不要混为一谈。")

    if args.out_csv:
        write_csv(args.out_csv, out, args, ckpt_path, ckpt, cfg,
                  in_steps, pred_steps_ckpt, ssim_range)


def _mode_label(mode):
    return "ckpt(零样本)" if mode == "ckpt" else "era5(换线性映射)"


def _table_rows(mode, rows, rows_r, pred_rows):
    """把一次口径的三类表展开成统一的 (table, method, metrics) 行。"""
    items = [("完成_全观测区", rows),
             ("完成_值域内", rows_r),
             ("预测_1步", pred_rows)]
    for tbl, rs in items:
        for name, r in rs:
            yield tbl, name, r


def write_csv(path, out, args, ckpt_path, ckpt, cfg, in_steps,
              pred_steps, ssim_range):
    """导出评估结果 CSV，格式对齐 compare/outputs/table4X、table4Y。

    输出一张平铺表（无 meta/long/wide 分区），只保留有数值的行：
      归一化口径, 补全方法, 遮挡率, MAE, RMSE
    其中"遮挡率"取自 --mask-ratio，"归一化口径"用 ckpt / era5 区分。

    说明：参考文件里同一张表只含一种口径，这里把两种口径都放进同一张表，
    用"归一化口径"列区分，方便直接对照，也不破坏平铺结构。
    """
    import csv
    fieldnames = ["归一化口径", "实验类型", "补全方法", "遮挡率",
                  "MAE", "RMSE", "MAPE(%)", "R2", "W-HFF", "CC"]
    rows_out = []
    for mode, rows, rows_r, pred_rows in out:
        for name, r in rows:
            rows_out.append({
                "归一化口径": mode,
                "实验类型": "补全",
                "补全方法": name,
                "遮挡率": args.mask_ratio,
                "MAE": round(r["MAE"], 4),
                "RMSE": round(r["RMSE"], 4),
                "MAPE(%)": round(r["MAPE(%)"], 4),
                "R2": round(r["R2"], 4),
                "W-HFF": round(r["W-HFF"], 4),
                "CC": round(r["CC"], 4),
            })
        for name, r in pred_rows:
            rows_out.append({
                "归一化口径": mode,
                "实验类型": "1步预测",
                "补全方法": name,
                "遮挡率": args.mask_ratio,
                "MAE": round(r["MAE"], 4),
                "RMSE": round(r["RMSE"], 4),
                "MAPE(%)": round(r["MAPE(%)"], 4),
                "R2": round(r["R2"], 4),
                "W-HFF": round(r["W-HFF"], 4),
                "CC": round(r["CC"], 4),
            })

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print(f"结果已写入: {path}（{len(rows_out)} 行）")
    print(f"  配置: ckpt={os.path.basename(ckpt_path)} epoch={ckpt.get('epoch')} "
          f"chain={cfg.chain_mode} input_steps={in_steps} "
          f"mask={args.mask_ratio} scatter={args.scatter_ratio}")


if __name__ == "__main__":
    main()