# -*- coding: utf-8 -*-
"""多步预测序列导出（服务器侧用）：给 Fig 5（t+1 / t+3 / t+5 时序演变）供数。

做什么
------
对每个窗口跑一次完整链路：G 补全 -> Refiner -> 冻结的 ConvLSTM P -> 多步预测，
把 t+1、t+3、t+5 三步的预测场换算成物理单位存下来。

预测器输入口径严格照 test_joint.py：
    pred_in = cat([v_completed, x[:,1:phys], mask, rel], dim=1)
    out     = P(pred_in.permute(0,2,1,3,4))   -> [B, Tout, 1, H, W]（归一化）
真值取窗口内 future 帧（fx），与 test_joint 的评估目标同源。

基线怎么进
------
基线（biconvlstm / dsaunet / gain ...）本身只有 Tout=1，没有多步头。
本脚本按论文框架走"同一预测器、只换补全"的口径：把基线的补全结果（
compare/outputs/completed_{m}_test{rate}.npy，[73,10,85,125]，归一化）
喂给**同一个冻结的 P**。这样三行对比只差补全质量，不受预测器差异污染。

用法（项目根目录）
----
  # 只要 Ours（默认步骤 1/3/5）
  python vis/export_seq.py

  # 同时把基线灌进同一个 P
  python vis/export_seq.py --baselines biconvlstm,dsaunet,gain,cgan

  # 换缺失率
  python vis/export_seq.py --rate 0.50

输出（vis/data/）
----
  predseq_{name}_test{rate}.npy   [N, 3, 85, 125] float32  m/s
  gtseq_test{rate}.npy            [N, 3, 85, 125] float32  m/s
  第 1 维顺序固定 t+1 / t+3 / t+5；真实无效区与真实缺失区为 NaN。
"""
import argparse
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIS = os.path.join(ROOT, "vis")
for p in (ROOT, VIS):
    if p not in sys.path:
        sys.path.insert(0, p)

import export_data as ed
from config import Config
from model import UNetGenerator
from predictor import WindFieldPredictor
from train import make_training_cue, build_contextual_fusion
from test_joint import build_refiner_from_checkpoint
from untils.data import (
    SlidingWindowDataset, crop_to, pad_to, BAD_RAYS, PAD_LEFT,
)
from untils.refiner import apply_refiner

STEPS = [1, 3, 5]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="Ours 的 joint_best.pth；默认取 Config(D) 的")
    ap.add_argument("--name", default="ours_joint")
    ap.add_argument("--rate", type=float, default=0.30)
    ap.add_argument("--windows", type=int, default=ed.N_WINDOWS)
    ap.add_argument("--baselines", default="", help="逗号分隔的 compare 方法名")
    return ap.parse_args()


def build_models(cfg, ckpt, device):
    actual = max(cfg.multi_step_predictions)
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True, use_axial_w=True).to(device)
    P = WindFieldPredictor(input_channels=1,
                           hidden_channels=cfg.hidden_channels,
                           num_layers=cfg.num_layers, kernel_size=3,
                           pred_steps=actual).to(device)
    G.load_state_dict(ckpt["model"])
    P.load_state_dict(ckpt["predictor"])
    G.eval(); P.eval()
    R, rphys, rlev = build_refiner_from_checkpoint(ckpt, cfg, device)
    return G, P, R, rphys, rlev, actual


def load_baseline_frames(name, rate, n_windows, tag):
    p = os.path.join(ed.COMPARE_DIR, "completed_%s_test_%d.npy" % (name, int(round(rate * 100))))
    if not os.path.exists(p):
        print("[skip] 缺少基线文件", p)
        return None
    arr = np.load(p).astype(np.float32)   # [N73,10,85,125] 归一化，整段保留避免折批错位
    if arr.shape[0] < n_windows:
        print("[skip] 基线窗口数不足 %s: %d < %d" % (name, arr.shape[0], n_windows))
        return None
    out = np.empty((arr.shape[0], arr.shape[1], 91, 128), dtype=np.float32)
    for i in range(arr.shape[0]):
        out[i] = pad_to(arr[i])
    print("[base] %s %s -> %s" % (name, arr.shape, out.shape))
    return out


def main():
    args = parse_args()
    n_windows = int(args.windows)
    ed.RATE = float(args.rate)
    ed.SPLIT = "test"
    ed.TAG = "test%d" % int(round(args.rate * 100))

    cfg = ed._align_output_dir(Config())
    device = torch.device(cfg.device)
    ckpt_path = args.ckpt or os.path.join(cfg.output_dir, "joint_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]
    print("=== 多步预测序列导出 ===")
    print("ckpt:", ckpt_path)
    print("device=%s windows=%d rate=%.2f steps=%s" % (device, n_windows, ed.RATE, STEPS))

    G, P, R, rphys, rlev, actual = build_models(cfg, ckpt, device)
    refiner_cfg = cfg
    if R is not None and (rphys != cfg.phys_channels or
                          rlev != int(getattr(cfg, "n_wavelet_levels", 1))):
        refiner_cfg = types.SimpleNamespace(**cfg.__dict__)
        refiner_cfg.phys_channels = rphys
        refiner_cfg.n_wavelet_levels = rlev

    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm,
                              input_steps=cfg.input_steps, pred_steps=actual,
                              phys_channels=cfg.phys_channels)
    if len(ds) < n_windows:
        raise ValueError("窗口数不足：%d < %d" % (len(ds), n_windows))
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)
    print("数据集窗口数：%d（取前 %d）" % (len(ds), n_windows))

    mask_np = ed.build_masks(loader, cfg, device, n_windows)
    print("掩码：%s 覆盖率=%.4f" % (mask_np.shape, mask_np.mean()))

    methods = [args.name]
    bases = [m.strip() for m in args.baselines.split(",") if m.strip()]
    base_frames = {}
    for m in bases:
        f = load_baseline_frames(m, ed.RATE, n_windows, ed.TAG)
        if f is not None:
            base_frames[m] = f
            methods.append(m)

    pred = {m: np.full((n_windows, len(STEPS), 85, 125), np.nan, dtype=np.float32)
            for m in methods}
    gt = np.full((n_windows, len(STEPS), 85, 125), np.nan, dtype=np.float32)

    # 坏射线列在真值里本就无效，画图时按"可显示"处理
    bad_cols = [int(r) for r in BAD_RAYS]

    win_base = 0
    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in loader:
            if win_base >= n_windows:
                break
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)
            B, C, Tin, H, W = hx.shape
            target_t = Tin - 1

            art_np = mask_np[win_base:win_base + B]
            if art_np.shape[0] < B:
                pad = np.zeros((B - art_np.shape[0],) + art_np.shape[1:], dtype=bool)
                art_np = np.concatenate([art_np, pad], axis=0)
            art = torch.from_numpy(art_np.astype(np.float32)).to(device)
            art = art[:, None, None].repeat(1, C, Tin, 1, 1)
            art[:, :, :target_t] = 0.0
            bad_np = np.zeros((91, 128), dtype=np.float32)
            for ray in BAD_RAYS:
                bad_np[:, int(ray) + PAD_LEFT] = 1.0
            bad_t = torch.from_numpy(bad_np).to(device)[None, None, None]
            art = torch.maximum(art, bad_t.repeat(1, C, Tin, 1, 1))

            given_all = hm[:, :, target_t:target_t + 1] * (1 - art[:, :, target_t:target_t + 1])
            for ray in BAD_RAYS:
                j = int(ray) + PAD_LEFT
                if 0 <= j < W:
                    hx[:, :, 0, :, j] = 0.0
                    hm[:, 0, :, :, j] = 0.0

            xin = hx.clone()
            xin[:, :, target_t:target_t + 1] = hx[:, :, target_t:target_t + 1] * given_all
            min_ = hm.clone()
            min_[:, :, target_t:target_t + 1] = given_all
            z = torch.zeros_like(xin)
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            if not cfg.use_cue:
                cue = torch.zeros(B, 1, H, W, device=device, dtype=hx.dtype)
            xb = build_contextual_fusion(xin, em, cue, z, 0.0)
            v_completed = G(xb, em)

            if R is not None:
                v_t = v_completed[:, :, target_t]
                x_t = hx[:, :, target_t:target_t + 1]
                if x_t.shape[1] > rphys:
                    x_t = x_t[:, :rphys]
                v_ref = apply_refiner(R, v_t, x_t, hm[:, :, target_t], hr[:, :, target_t],
                                      (hm * hr)[:, :, target_t], refiner_cfg, device)
                if getattr(refiner_cfg, "protect_bad_rays_refiner", False):
                    for ray in BAD_RAYS:
                        j = int(ray) + PAD_LEFT
                        if 0 <= j < v_ref.shape[-1]:
                            v_ref[:, :, :, j] = v_t[:, :, :, j]
                v_completed = torch.cat([
                    v_completed[:, :, :target_t],
                    v_ref.unsqueeze(2),
                    v_completed[:, :, target_t + 1:]], dim=2)

            rows = min(B, n_windows - win_base)
            # 统一裁到本批实际需要的行数，避免末批/限量时形状错位
            v_ours = v_completed[:rows]
            m_h = hm[:rows]
            f_x, f_m, f_r = fx[:rows], fm[:rows], fr[:rows]

            fields = {"__ours__": v_ours}
            for m in base_frames:
                vc = torch.from_numpy(
                    base_frames[m][win_base:win_base + rows]).to(device)[:, None]  # [B,1,T,H,W]
                if vc.shape[2] < Tin:
                    raise ValueError("基线帧数不足：%d < %d" % (vc.shape[2], Tin))
                vc = vc[:, :, :Tin]
                # 与 Dataset 同口径：观测无效处填 0
                vc = torch.where(m_h[:, 0:1] > 0.5, vc, torch.zeros_like(vc))
                fields[m] = vc

            for m, vc in fields.items():
                name = args.name if m == "__ours__" else m
                pred_in = vc  # 只用风速通道 V
                out_pred = P(pred_in.permute(0, 2, 1, 3, 4))   # [B,Tout,1,H,W]

                for k, step in enumerate(STEPS):
                    if step > out_pred.shape[1]:
                        continue
                    p_np = ed.to_physical(
                        crop_to(out_pred[:, step - 1:step]).cpu().numpy(), norm)[:, 0, 0]  # [B,85,125]
                    fut_v = crop_to((f_m * f_r)[:, 0:1, step - 1:step].permute(0, 2, 1, 3, 4)
                                    .cpu().numpy())[:, 0, 0] > 0.5
                    keep = fut_v.copy()
                    for ray in bad_cols:
                        keep[:, :, ray] = True
                    p_np = np.where(keep, p_np, np.nan)
                    pred[name][win_base:win_base + rows, k] = p_np

                    gt_np = ed.to_physical(
                        crop_to(f_x[:, 0:1, step - 1:step].cpu().numpy()), norm)[:, 0, 0]
                    gt[win_base:win_base + rows, k] = np.where(keep, gt_np, np.nan)

            win_base += B
            print("  windows %d/%d" % (min(win_base, n_windows), n_windows), end="\r")

    print("")
    for m in methods:
        out = pred[m][:n_windows]
        p = os.path.join(ed.OUT_DIR, "predseq_%s_%s.npy" % (m, ed.TAG))
        np.save(p, out)
        print("[ok] %s %s  finite=%.1f%%" % (m, p, 100.0 * np.isfinite(out).mean()))
    p = os.path.join(ed.OUT_DIR, "gtseq_%s.npy" % ed.TAG)
    np.save(p, gt[:n_windows])
    print("[ok] GT %s" % p)


if __name__ == "__main__":
    main()
