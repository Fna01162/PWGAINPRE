# -*- coding: utf-8 -*-
"""导出 Ours（联合训练 D 链路）的 t+1/t+3/t+5 预测序列，给 Fig 5 用。

## 为什么不需要重训 Ours 的 5 步预测器

`train_joint.py:194` 用 `actual_pred_steps = max(cfg.multi_step_predictions) = 5`
建数据集和预测器，`predictor.forward` 的 decoder 按 `pred_steps` 自回归出 5 帧，
`train_joint.py:626` 的预测损失对 [1,3,5] 三步都算。也就是说 **joint_best.pth 里
的 P 本来就是 5 步预测器**，`cfg.pred_steps=1` 只是主配置文件里的单步标记，不代
表 P 的输出步数（`run_ours_eval.py:90` 也是按 5 步构建 P）。

所以 Fig 5 的 Ours 行只要做一次推理导出，不需要重训 C/D 链路。

## 与基线对齐的口径

- 窗口：`SlidingWindowDataset(test.npy, input_steps=10, pred_steps=5)` → 69 窗，
  与 `compare/common/data.build_windows` 的 69 窗一一对应。
- 掩码：`common.masks.window_train_structural`，seed = `window_seed("test", rate, i)`，
  只遮 target 帧（第 10 帧），与 `run_ours_eval.py:127` 完全一致。
- 预测输入：v_completed(10 帧) + 物理特征 + hm + hr，与 `train_joint.py:613` 同构。
- 取步：P 一次前向出 5 帧，取第 1/3/5 帧；物理单位；有效区外置 NaN。

## 用法（服务器，项目根下）

```powershell
python vis/export_seq_ours.py --ckpt outputs_single_v/joint_pred_Tin10_Tout1_lp0.1_D/joint_best.pth
python vis/export_seq_ours.py --ckpt <...> --rate 0.5 --out-name predseq_ours_joint_test50_5step.npy
```

输出 `vis/data/predseq_ours_joint_test30_5step.npy`，形状 `[69,3,85,125]`，
本地 `python vis/sequeue_pre.py --suffix _5step --window 5` 直接读。
"""
import argparse
import os
import sys

import numpy as np                      # 必须在 torch 之前，避免 OMP #15

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "compare")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch                                                            # noqa: E402

from config import Config                                               # noqa: E402
from train import (                                                     # noqa: E402
    generate_contextual_cue, build_contextual_fusion, make_training_cue,
)
from common import cfg as ccfg                                          # noqa: E402
from common.masks import window_seed, window_train_structural           # noqa: E402
from common.data import inverse_v                                       # noqa: E402
from untils.data import (                                               # noqa: E402
    SlidingWindowDataset, crop_to,
)
from untils.refiner import apply_refiner                                # noqa: E402
from untils.pred_input import (select_pred_v_series, resolve_mode,        # noqa: E402
                               resolve_ckpt_dir, adopt_ckpt_mode)
from model import UNetGenerator                                         # noqa: E402
from predictor import WindFieldPredictor                                # noqa: E402
from test_joint import build_refiner_from_checkpoint                    # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="默认按当前口径自动定位 <output_dir>[_vfill]/joint_best.pth")
    ap.add_argument("--rate", type=float, default=ccfg.MAIN_RATE)
    ap.add_argument("--split", default="test")
    ap.add_argument("--chain", default="D", help="C=补全固定 / D=联合训练")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "vis", "data"))
    ap.add_argument("--out-name", default=None,
                    help="默认 predseq_ours_joint_test{rate}_5step.npy")
    ap.add_argument("--windows", type=int, default=0,
                    help="<=0 全部（test 应为 69）")
    ap.add_argument("--save-gt", action="store_true",
                    help="同时写出同口径 GT 序列，便于核对对齐")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def to_physical(v_norm, norm):
    """归一化 V（[-1,1]）→ 物理单位 m/s。"""
    if isinstance(v_norm, torch.Tensor):
        v_norm = v_norm.detach().cpu().numpy()
    lo, hi = float(norm.lo[0]), float(norm.hi[0])
    return (v_norm + 1.0) * 0.5 * (hi - lo) + lo


def main():
    args = parse_args()
    ccfg.set_seed()
    print("[ver] export_seq_ours v1 | 只推理，不训练")
    cfg = Config(chain_mode=args.chain)
    device = torch.device(args.device or cfg.device)
    if args.ckpt is None:
        args.ckpt = os.path.join(resolve_ckpt_dir(cfg), "joint_best.pth")
    if not os.path.exists(args.ckpt):
        raise SystemExit(
            f"[err] 找不到权重：{args.ckpt}\n"
            f"      当前口径 = {resolve_mode(cfg)}；fill 口径的权重在 *_vfill 目录下，"
            f"请确认已重训或用 --ckpt 指定。")
    tag = "test%d" % int(round(args.rate * 100))
    steps = list(cfg.multi_step_predictions)          # [1,3,5]

    print(f"加载 {cfg.chain_mode} 链路权重：{args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]
    # 口径以 ckpt 内嵌 cfg 为准（新 ckpt 会记着 fill；旧 ckpt 无该字段 → recon）
    mode = adopt_ckpt_mode(cfg, ckpt)
    print(f"  [ckpt] 预测器输入口径 = {mode}")

    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True, use_axial_w=True).to(device)
    # P 的 pred_steps 必须 = max(steps)，与 train_joint 的 actual_pred_steps 一致
    P = WindFieldPredictor(1, cfg.hidden_channels,
                           cfg.num_layers, 3, max(steps)).to(device)
    G.load_state_dict(ckpt["model"])
    P.load_state_dict(ckpt["predictor"])
    G.eval()
    P.eval()
    R, rphys, rlev = build_refiner_from_checkpoint(ckpt, cfg, device)
    print(f"  G/P/Refiner 就绪；Refiner={'有' if R is not None else '无'}，"
          f"P 输出 {max(steps)} 步")

    # 预测步数取 5：窗口数 = 帧数 - 10 - 5 + 1 = 69，与 compare 口径一致
    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm,
                              input_steps=cfg.input_steps,
                              pred_steps=max(steps),
                              phys_channels=cfg.phys_channels)
    n = len(ds) if args.windows <= 0 else min(args.windows, len(ds))
    if args.windows > 0:
        ds.length = n                    # 冒烟时只跑前 N 窗
    print(f"窗口 {n}/{len(ds)}（pred_steps={max(steps)}）")

    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)

    seq_by_step = {j: [] for j in steps}
    gt_by_step = {j: [] for j in steps}
    win_idx = 0
    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in loader:
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)
            B = hx.shape[0]
            Tin = hx.shape[2]
            target_t = min(int(ccfg.TARGET_FRAME), Tin - 1)

            art_l = [window_train_structural(
                (hm * hr)[b, 0].cpu().numpy(), args.rate,
                window_seed(args.split, args.rate, win_idx + b), target_t)
                for b in range(B)]
            win_idx += B
            art = torch.tensor(np.stack(art_l), device=device)
            art5 = art[:, None].repeat(1, cfg.phys_channels, 1, 1, 1)

            valid_h = hm * hr
            given_all = hm * (1 - art5)
            xin = hx.clone()
            xin[:, :, target_t:target_t + 1] = (
                hx[:, :, target_t:target_t + 1] * given_all[:, :, target_t:target_t + 1])
            min_ = hm.clone()
            min_[:, :, target_t:target_t + 1] = given_all[:, :, target_t:target_t + 1]
            z = torch.zeros_like(xin)
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            xb = build_contextual_fusion(xin, em, cue, z, 0.)

            vcomp = G(xb, em)                        # [B,1,Tin,H,W]
            if R is not None:
                v_t = vcomp[:, :, target_t]
                x_t = hx[:, :, target_t:target_t + 1]
                g_t, r_t = hm[:, :, target_t], hr[:, :, target_t]
                v_t2 = valid_h[:, :, target_t]
                vcomp[:, :, target_t:target_t + 1] = apply_refiner(
                    R, v_t, x_t, g_t, r_t, v_t2, cfg, device).unsqueeze(2)

            # 与 train_joint.py 同构的预测器输入；口径随 ckpt 内嵌 cfg；只用风速通道 V
            pred_v = select_pred_v_series(vcomp, hx, art, resolve_mode(cfg))
            pred_in = pred_v
            out = P(pred_in.permute(0, 2, 1, 3, 4).contiguous())   # [B,Tout,1,H,W]

            for j in steps:
                pr = to_physical(crop_to(out[:, j - 1:j])[:, 0, 0], norm)   # [B,85,125]
                vv = crop_to((fm * fr)[:, 0:1, j - 1:j].permute(0, 2, 1, 3, 4))[:, 0, 0]
                vv = vv.cpu().numpy()
                gt = to_physical(
                    crop_to(fx[:, 0:1, j - 1:j].permute(0, 2, 1, 3, 4))[:, 0, 0], norm)
                ok = (vv > 0.5) & np.isfinite(pr) & np.isfinite(gt)
                seq_by_step[j].append(np.where(vv > 0.5, pr, np.nan))
                gt_by_step[j].append(np.where(vv > 0.5, gt, np.nan))
                _a, _b = pr[ok], gt[ok]
                print(f"  t+{j}: MAE={float(np.abs(_a - _b).mean()):.4f} m/s "
                      f"(n={ok.sum()})")

    # 按步拼批再裁到前 n 窗：[N, step, H, W]
    seq = np.stack([np.concatenate(seq_by_step[j], 0)[:n] for j in steps],
                   axis=1).astype(np.float32)
    gt = np.stack([np.concatenate(gt_by_step[j], 0)[:n] for j in steps],
                  axis=1).astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    name = args.out_name or f"predseq_ours_joint_{tag}_5step.npy"
    out_path = os.path.join(args.out_dir, name)
    np.save(out_path, seq)
    print(f"[ok] 写出 {out_path}  {seq.shape}  "
          f"NaN {np.isnan(seq).mean() * 100:.2f}%")

    if args.save_gt:
        gt_path = os.path.join(args.out_dir, f"gtseq_ours_{tag}_5step.npy")
        np.save(gt_path, gt)
        print(f"[ok] 同口径 GT 写出 {gt_path}  {gt.shape}")

    # 与既有基线 GT 对齐自检：窗口错位或归一化不一致都会在这里露出来
    ref = os.path.join(args.out_dir, f"gtseq_{tag}.npy")
    if os.path.exists(ref):
        r = np.load(ref)
        if r.shape == gt.shape:
            vr, vm = np.isfinite(r), np.isfinite(gt)
            both = vr & vm
            only_ref = (vr & ~vm).mean()
            only_mine = (vm & ~vr).mean()
            dmax = float(np.abs(r[both] - gt[both]).max()) if both.any() else float("nan")
            print(f"[check] 与 {os.path.basename(ref)} 对齐："
                  f"共同有效区 max|Δ|={dmax:.6f} m/s；"
                  f"仅参考有效={only_ref*100:.2f}%，仅本脚本有效={only_mine*100:.2f}%")
            # 只在"共同有效区"判错；一侧独有的百分数来自真实缺测的 valid 标记口径
            if (dmax > 0.05) if both.any() else True:
                print("[warn] GT 对不上，窗口索引或归一化口径可能不一致，先别用这版出图")
        else:
            print(f"[warn] GT 形状不同：本脚本 {gt.shape} vs 参考 {r.shape}")


if __name__ == "__main__":
    main()
