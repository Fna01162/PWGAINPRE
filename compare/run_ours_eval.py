# -*- coding: utf-8 -*-
"""Ours 真实模型评估（只推理，不训练）。

加载主程序训练好的联合 checkpoint（joint_best.pth），用 compare 的固定扇区
mask、同样的物理单位，产出与基线同一口径的两行：
    表4-X：Ours 遮挡区补全 MAE/RMSE/W-HFF/CC
    表4-Y：Ours 未来帧（1步）预测 MAE/RMSE/W-HFF/CC

掩码（window_sector）、数据窗口、物理单位换算与基线完全一致，可直接对比。

用法：
    python run_ours_eval.py                 # 全量 test，30% 扇区
    python run_ours_eval.py --limit 10      # 冒烟
    python run_ours_eval.py --rate 0.5
    python run_ours_eval.py --no-append     # 只写独立 CSV，不追加到基线表
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

# 主程序模块（config/model/untils）在父目录，加入路径
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import Config
from train import (
    generate_contextual_cue, build_contextual_fusion, make_training_cue,
)
from common import cfg as ccfg
from common import metrics
from common.masks import (
    window_sector, window_seed, window_structural, window_train_structural,
    window_mixed_structural,
)
import types
from untils.data import (
    SlidingWindowDataset, build_generator_inputs, crop_to, Normalizer,
    BAD_RAYS, PAD_LEFT,
)
from untils.refiner import apply_refiner
from untils.pred_input import (select_pred_v_series, resolve_mode,
                               resolve_ckpt_dir, adopt_ckpt_mode)
from model import UNetGenerator
from predictor import WindFieldPredictor
from test_joint import build_refiner_from_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--rate", type=float, default=ccfg.MAIN_RATE)
    p.add_argument("--split", default="test")
    p.add_argument("--no-append", action="store_true",
                   help="不追加到基线表，只写独立 CSV")
    p.add_argument("--chain", default="D",
                   help="链路模式：C=补全固定 / D=联合训练（默认 D）")
    p.add_argument("--label", default=None,
                   help="追加到表里的方法名（默认按链路自动命名）")
    # [FIX P1-2] 默认跟随 ccfg.MASK_TYPE（当前主口径 mixed），保证与基线严格同掩码对比
    _default_mask = ccfg.MASK_TYPE if ccfg.MASK_TYPE in ("train", "compare", "mixed") else "mixed"
    p.add_argument("--mask", choices=["train", "compare", "mixed"], default=_default_mask,
                   help=f"遮挡生成器（默认跟随 compare/common/cfg.py: {_default_mask}）："
                        "mixed=每帧独立随机wedges / train=全帧同位置遮 / compare=单帧遮")
    p.add_argument("--ckpt", default=None,
                   help="权重路径；默认按当前口径自动定位 <output_dir>[_vfill]/joint_best.pth")
    p.add_argument("--norm-from", default=None,
                   help="仅诊断：从指定 checkpoint 覆盖 normalizer（用于验证冻结 G 的归一化是否匹配）")
    return p.parse_args()


def to_physical(v_norm, norm):
    """归一化 V（[-1,1]）→ 物理单位（m/s），返回 numpy。"""
    if isinstance(v_norm, torch.Tensor):
        v_norm = v_norm.detach().cpu().numpy()
    lo, hi = float(norm.lo[0]), float(norm.hi[0])
    return (v_norm + 1.0) * 0.5 * (hi - lo) + lo


def main():
    args = parse_args()
    ccfg.set_seed()
    cfg = Config(chain_mode=args.chain)
    device = torch.device(cfg.device)

    # [FIX] 顺序必须和训练端 train_joint.py:168-169 一致：先 _vfill、再 _wv。
    # 只拼 _wv 的话，下面 resolve_ckpt_dir() 会把 _vfill 追加到末尾，
    # 拼出 <out>_25d_wv0.1_hf_vfill，而权重实际在 <out>_25d_vfill_wv0.1_hf → 找不到。
    from untils.pred_input import isolate_output_dir as isolate_vfill_dir
    cfg.pred_input_mode = resolve_mode(cfg)
    isolate_vfill_dir(cfg)

    # [FIX] eval 端也按 wavelet 变量切目录，和训练端 isolate_output_dir 保持一致，
    # 否则训练开了 PWGAIN_JOINT_WAVE 后 eval 会去不带 _wv 后缀的目录找 joint_best.pth。
    from untils.joint_wavelet import resolve_wave, isolate_output_dir as isolate_wave_dir
    cfg.joint_wavelet_weight, cfg.joint_wavelet_hf_only = resolve_wave(cfg)
    isolate_wave_dir(cfg)

    label = args.label or ("Ours (补全固定)" if args.chain.upper() == "C"
                           else "Ours (联合训练)")

    model_path = args.ckpt or os.path.join(resolve_ckpt_dir(cfg), "joint_best.pth")
    if not os.path.exists(model_path):
        last_path = os.path.join(resolve_ckpt_dir(cfg), "joint_last.pth")
        if os.path.exists(last_path):
            print("[warn] joint_best.pth 不存在（早停/冒烟未触发 best 保存），回退用 joint_last.pth")
            model_path = last_path
        else:
            raise SystemExit(
                f"[err] 找不到权重：{model_path}\n"
                f"      当前预测器输入口径 = {resolve_mode(cfg)}。fill 口径的权重在 *_vfill 目录，\n"
                f"      确认已按 fill 口径重训，或用 --ckpt 显式指定，别让它静默回落到旧权重。")
    print(f"加载真实模型（链路 {cfg.chain_mode}，口径 {resolve_mode(cfg)}）：{model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]
    if args.norm_from:
        _nck = torch.load(args.norm_from, map_location=device, weights_only=False)
        _raw = _nck.get("normalizer", _nck) if isinstance(_nck, dict) else _nck
        if isinstance(_raw, dict):
            _obj = Normalizer(cfg.normalize, cfg.clip_percentile, cfg.phys_channels)
            for _k, _v in _raw.items():
                setattr(_obj, _k, _v)
            norm = _obj
        else:
            norm = _raw
        print(f"⚠️  诊断：normalizer 已覆盖为 {args.norm_from}")
        print(f"    lo={norm.lo}, hi={norm.hi}")
    print(f"  [ckpt] 预测器输入口径 = {adopt_ckpt_mode(cfg, ckpt)}")
    _ck_cfg = ckpt.get("cfg", {}) or {}
    _ck_get = (lambda k, d: _ck_cfg.get(k, d) if isinstance(_ck_cfg, dict)
               else getattr(_ck_cfg, k, d))
    _use_naf = _ck_get("use_nafblock", True)
    _use_axial = _ck_get("use_axial_w", True)
    _use_cue = _ck_get("use_cue", True)
    _use_kgpm = _ck_get("use_kgpm", cfg.use_kgpm)
    _use_wavelet = _ck_get("use_wavelet", cfg.use_wavelet)
    _use_topo = _ck_get("use_topology", cfg.use_topology)
    _use_sg = _ck_get("use_simplegate", cfg.use_simplegate)
    cfg.use_cue = bool(_use_cue)
    cfg.use_kgpm = bool(_use_kgpm)
    cfg.use_wavelet = bool(_use_wavelet)
    # [FIX P1-4] 恢复全部结构/消融开关，确保推理与训练拓扑严格一致
    from untils.circular_pad import set_circular_padding, set_topology
    from untils.NAF_Block import set_use_simplegate
    from untils.refiner import set_refiner_use_kgpm
    set_circular_padding(_ck_get("use_circular_pad", cfg.use_circular_pad))
    set_topology(_use_topo)
    set_use_simplegate(_use_sg)
    set_refiner_use_kgpm(cfg.use_kgpm)

    # G：8 通道（4 物理 + 4 掩码），输出 1 通道 V；结构开关从 ckpt 内嵌 cfg 恢复
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=_use_cue, use_nafblock=_use_naf,
                      use_axial_w=_use_axial).to(device)
    # P：只用风速通道 V；按多步（max multi_step）构建以匹配权重
    P = WindFieldPredictor(1, cfg.hidden_channels,
                           cfg.num_layers, 3,
                           max(cfg.multi_step_predictions)).to(device)
    G.load_state_dict(ckpt["model"])
    P.load_state_dict(ckpt["predictor"])
    G.eval(); P.eval()
    R, rphys, rlev = build_refiner_from_checkpoint(ckpt, cfg, device)

    data_path = cfg.val_npy if args.split == "val" else cfg.test_npy
    print(f"评估数据：split={args.split} -> {data_path}")
    ds = SlidingWindowDataset(data_path, normalizer=norm,
                              input_steps=cfg.input_steps,
                              pred_steps=max(cfg.multi_step_predictions),
                              phys_channels=cfg.phys_channels)
    if args.limit is not None:
        ds.length = min(ds.length, args.limit)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                        shuffle=False, num_workers=0)

    # 累积（物理单位）；用工厂函数各自新建，避免 dict() 浅拷贝让
    # comp/pred 的 whff、cc 列表指向同一对象（否则两段 append 互相污染）
    def _zero():
        return {"ae": 0.0, "se": 0.0, "whff": [], "cc": [],
                "mape_sum": 0.0, "mape_n": 0, "sum_t": 0.0, "sum_t2": 0.0}
    comp = _zero()
    # 多步预测：每个目标步长各自累加（1h/2h/4h/6h/8h/10h）
    preds = {s: _zero() for s in cfg.multi_step_predictions}
    npreds = {s: 0 for s in cfg.multi_step_predictions}
    ncomp = 0
    win_idx = 0

    with torch.no_grad():
        for hx, hm, hr, fx, fm, fr in loader:
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            fx, fm, fr = fx.to(device), fm.to(device), fr.to(device)
            # [FIX P1-2] 坏射线清零口径与 train_joint.py / test_joint.py 对齐
            for ray in BAD_RAYS:
                j = int(ray) + PAD_LEFT
                if 0 <= j < hx.shape[-1]:
                    hx[:, 0, :, :, j] = 0.0
                    hm[:, :, :, :, j] = 0.0
                    hr[:, :, :, :, j] = 0.0
                    fx[:, 0, :, :, j] = 0.0
                    fm[:, :, :, :, j] = 0.0
                    fr[:, :, :, :, j] = 0.0
            B = hx.shape[0]; Tin = hx.shape[2]
            target_t = min(int(ccfg.TARGET_FRAME), Tin - 1)

            # 结构楔掩码（只遮 target 帧）
            art_l = []
            for b in range(B):
                seed = window_seed(args.split, args.rate, win_idx + b)
                if args.mask == "train":
                    art_l.append(window_train_structural(
                        (hm * hr)[b, 0].cpu().numpy(), args.rate, seed,
                        target_t))
                elif args.mask == "mixed":
                    art_l.append(window_mixed_structural(
                        (hm * hr)[b, 0].cpu().numpy(), args.rate, seed,
                        target_t))
                else:
                    vw = (hm * hr)[b, 0].cpu().numpy()
                    art_l.append(window_structural(vw, args.rate, seed, target_t))
            win_idx += B
            art = torch.tensor(np.stack(art_l), device=device)   # [B,Tin,H,W]
            art5 = art[:, None].repeat(1, cfg.phys_channels, 1, 1, 1)

            valid_h = hm * hr
            # ---- [方案A] 所有帧打人工结构缺失（与 train_joint / test_joint 同口径）----
            given_all = hm * (1 - art5)
            xin = hx * given_all
            min_ = hm * (1 - art5)
            z = torch.zeros_like(xin)
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            if not _use_cue:
                cue = torch.zeros(B, 1, *hx.shape[-2:], device=device,
                                  dtype=hx.dtype)
            xb = build_contextual_fusion(xin, em, cue, z, 0.)

            # ---- G 整帧前向（与预训练 time_steps=10 一致）----
            vcomp = G(xb, em)  # [B, 1, Tin, H, W]

            # ---- [FIX P0-1 & P1-1] Refiner 逐帧 refine：传入已挖洞 xin 与 given_all ----
            if R is not None:
                needs_ov = (rphys != cfg.phys_channels or
                            rlev != int(getattr(cfg, "n_wavelet_levels", 1)))
                if needs_ov:
                    rcfg = types.SimpleNamespace(**cfg.__dict__)
                    rcfg.phys_channels = rphys
                    rcfg.n_wavelet_levels = rlev
                else:
                    rcfg = cfg
                for _t in range(Tin):
                    v_t = vcomp[:, :, _t]                # [B,1,H,W] 4D
                    x_t = xin[:, :, _t:_t + 1]           # [B,4,1,H,W] 人工洞已清零
                    if x_t.shape[1] > rphys:
                        x_t = x_t[:, :rphys]
                    g_t = given_all[:, :, _t]            # [B,4,H,W] 扣除人工洞后的已知掩码
                    r_t = hr[:, :, _t]                   # [B,4,H,W]
                    v_t2 = valid_h[:, :, _t]             # [B,4,H,W]
                    v_refined = apply_refiner(
                        R, v_t, x_t, g_t, r_t, v_t2, rcfg, device)
                    vcomp[:, :, _t:_t + 1] = v_refined.unsqueeze(2)

            # ===== 表4-X：补全（物理单位）=====
            cp = to_physical(crop_to(vcomp)[:, 0], norm)
            ct = to_physical(crop_to(hx[:, 0:1])[:, 0], norm)
            cmask = crop_to(art).cpu().numpy()
            cp = cp.reshape(-1, *cp.shape[-2:])
            ct = ct.reshape(-1, *ct.shape[-2:])
            cmask = cmask.reshape(-1, *cmask.shape[-2:])
            m = cmask > 0.5
            _p = cp[m].astype(np.float64)
            _t = ct[m].astype(np.float64)
            _d = _p - _t
            comp["ae"] += float(np.abs(_d).sum())
            comp["se"] += float((_d ** 2).sum())
            _mm = metrics.all_metrics(cp, ct, cmask)
            comp["whff"].append(_mm["W-HFF"])
            comp["cc"].append(_mm["CC"])
            _safe = np.abs(_t) > 1e-6
            if _safe.any():
                comp["mape_sum"] += float(np.sum(np.abs(_d[_safe]) / np.abs(_t[_safe])))
                comp["mape_n"] += int(_safe.sum())
            comp["sum_t"] += float(_t.sum())
            comp["sum_t2"] += float((_t ** 2).sum())
            ncomp += m.sum()

            # ===== 表4-Y：未来多步预测（端到端，只用风速通道 V）=====
            pred_v = select_pred_v_series(vcomp, hx, art, resolve_mode(cfg))
            pin = pred_v  # [B, 1, Tin, H, W]
            out = P(pin.permute(0, 2, 1, 3, 4))  # [B, Tout, 1, H, W]

            for s in cfg.multi_step_predictions:
                if s > out.shape[1] or s > fx.shape[2]:
                    continue
                pp = to_physical(crop_to(out[:, s - 1:s])[:, 0, 0], norm)
                tt = to_physical(crop_to(fx[:, 0:1, s - 1:s])[:, 0, 0], norm)
                vv = crop_to((fm * fr)[:, 0:1, s - 1:s])[:, 0, 0].cpu().numpy()
                mv = vv > 0.5
                _pp = pp[mv].astype(np.float64)
                _tt = tt[mv].astype(np.float64)
                _dd = _pp - _tt
                acc = preds[s]
                acc["ae"] += float(np.abs(_dd).sum())
                acc["se"] += float((_dd ** 2).sum())
                _mm = metrics.all_metrics(pp, tt, vv)
                acc["whff"].append(_mm["W-HFF"])
                acc["cc"].append(_mm["CC"])
                _safe = np.abs(_tt) > 1e-6
                if _safe.any():
                    acc["mape_sum"] += float(np.sum(np.abs(_dd[_safe]) / np.abs(_tt[_safe])))
                    acc["mape_n"] += int(_safe.sum())
                acc["sum_t"] += float(_tt.sum())
                acc["sum_t2"] += float((_tt ** 2).sum())
                npreds[s] += int(mv.sum())

    def finish(acc, n):
        n = max(n, 1)
        s = [v for v in acc["whff"] if not np.isnan(v)]
        c = [v for v in acc["cc"] if not np.isnan(v)]
        ss_tot = acc["sum_t2"] - acc["sum_t"] ** 2 / n
        r2 = 1.0 - acc["se"] / ss_tot if ss_tot > 1e-12 else float("nan")
        mape = (100.0 * acc["mape_sum"] / acc["mape_n"]
                if acc["mape_n"] else float("nan"))
        return {
            "MAE": acc["ae"] / n,
            "RMSE": np.sqrt(acc["se"] / n),
            "MAPE(%)": mape,
            "R2": r2,
            "W-HFF": float(np.mean(s)) if s else float("nan"),
            "CC": float(np.mean(c)) if c else float("nan"),
        }

    crow = finish(comp, ncomp)
    prows = {s: finish(preds[s], npreds[s]) for s in preds}

    print("\n" + "=" * 60)
    print(f"Ours（{int(args.rate*100)}% 扇区 / mask={args.mask}，{win_idx} 窗口）")
    print("=" * 60)
    print(f"表4-X 补全：MAE={crow['MAE']:.4f} RMSE={crow['RMSE']:.4f} "
          f"MAPE={crow['MAPE(%)']:.2f}% R2={crow['R2']:.4f} "
          f"W-HFF={crow['W-HFF']:.4f} CC={crow['CC']:.4f}")
    for s, prow in prows.items():
        step_lab = ccfg.step_label(step_frame=s)
        print(f"表4-Y 预测 {step_lab}：MAE={prow['MAE']:.4f} RMSE={prow['RMSE']:.4f} "
              f"MAPE={prow['MAPE(%)']:.2f}% R2={prow['R2']:.4f} "
              f"W-HFF={prow['W-HFF']:.4f} CC={prow['CC']:.4f}")

    # 独立 CSV（始终写）
    standalone = ccfg.OUT_DIR / \
        f"ours_real_{args.chain.upper()}_{args.split}_{int(args.rate*100)}.csv"
    with open(standalone, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["表", "预测步长", "MAE", "RMSE", "MAPE(%)", "R2", "W-HFF", "CC"])
        w.writerow(["表4-X 补全", "-", round(crow["MAE"], 4),
                    round(crow["RMSE"], 4), round(crow["MAPE(%)"], 4),
                    round(crow["R2"], 4), round(crow["W-HFF"], 4),
                    round(crow["CC"], 4)])
        for s, prow in prows.items():
            w.writerow(["表4-Y 预测", ccfg.step_label(step_frame=s),
                        round(prow["MAE"], 4),
                        round(prow["RMSE"], 4), round(prow["MAPE(%)"], 4),
                        round(prow["R2"], 4), round(prow["W-HFF"], 4),
                        round(prow["CC"], 4)])
    print(f"\n独立结果：{standalone}")

    # 追加到基线表（若存在）
    if not args.no_append:
        _append_rows(args, crow, prows, label)


def _read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = rows[0].keys() if rows else []
    return rows, list(fieldnames)


def _append_rows(args, crow, prows, label):
    rate = int(args.rate * 100)
    t4x = ccfg.OUT_DIR / f"table4X_completion_{args.split}_{rate}.csv"
    t4y = ccfg.OUT_DIR / f"table4Y_downstream_{args.split}_{rate}.csv"
    # 清理旧版标签覆盖 bug 留下的 9min/36min/1h/... 行，以及本次要更新的 Ours 行。
    stale_labels = {ccfg.step_label(step_frame=s)
                    for s in ccfg.MULTI_STEP_PREDICTIONS}
    stale_labels.add(label)
    # 兼容旧版 D 链简写标签 "Ours"：用 canonical 标签重跑时一并清掉，避免同一张表留两行 Ours。
    if args.chain.upper() == "D":
        stale_labels.add("Ours")

    if t4x.exists():
        rows, fn = _read_csv(t4x)
        rows = [r for r in rows if r.get("补全方法") not in stale_labels]
        row = {
            "补全方法": label, "遮挡率": args.rate,
            "MAE": round(crow["MAE"], 4),
            "RMSE": round(crow["RMSE"], 4),
            "MAPE(%)": round(crow["MAPE(%)"], 4),
            "R2": round(crow["R2"], 4),
            "W-HFF": round(crow["W-HFF"], 4),
            "CC": round(crow["CC"], 4),
        }
        # 只写基线表实际存在的列，兼容旧表头（无 MAPE/R2）
        row = {k: v for k, v in row.items() if k in fn}
        rows.append(row)
        with open(t4x, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fn)
            w.writeheader(); w.writerows(rows)
        print(f"已追加到：{t4x}")
    else:
        print(f"未找到基线表 {t4x}，跳过追加（独立 CSV 已写）")

    if t4y.exists():
        rows, fn = _read_csv(t4y)
        # 多步：每个目标步长一行，去掉本方法旧行后按步长追加
        rows = [r for r in rows if r.get("补全方法") not in stale_labels]
        for s, prow in prows.items():
            row = {
                "补全方法": label, "遮挡率": args.rate,
                "MAE": round(prow["MAE"], 4),
                "RMSE": round(prow["RMSE"], 4),
                "MAPE(%)": round(prow["MAPE(%)"], 4),
                "R2": round(prow["R2"], 4),
                "W-HFF": round(prow["W-HFF"], 4),
                "CC": round(prow["CC"], 4),
            }
            if "下游预测器" in fn:
                row["下游预测器"] = "ConvLSTM"
            if "预测步长" in fn:
                row["预测步长"] = ccfg.step_label(step_frame=s)
            # 只写基线表实际存在的列，兼容旧表头（无 MAPE/R2）
            row = {k: v for k, v in row.items() if k in fn}
            rows.append(row)
        with open(t4y, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fn)
            w.writeheader(); w.writerows(rows)
        print(f"已追加到：{t4y}")
    else:
        print(f"未找到基线表 {t4y}，跳过追加（独立 CSV 已写）")


if __name__ == "__main__":
    main()