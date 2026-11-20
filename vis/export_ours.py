# -*- coding: utf-8 -*-
"""通用补全导出（服务器侧用）：给任意 joint_best.pth -> 补全场 npy + 指标行。

背景
----
`export_data.py` 靠 `Config(chain_mode)` 找权重，只认 D / C 两条固定链，
且 C 链目录 `..._C` 可能就是空的。凡是"换一个权重就要出一版结果"的场景
（C 链、w/o wavelet、w/o physics、将来修的 w/o circular），都用本脚本，
一条命令、一个 ckpt、一份 npy。

用法（在项目根目录执行）
----
  # C 链（单独训练）
  python vis/export_ours.py --ckpt outputs_single_v/joint_pred_Tin10_Tout1_lp0.1_C/joint_best.pth --name separate

  # 消融：去掉小波 + 物理约束
  python vis/export_ours.py --ckpt outputs_single_v/<消融目录>/joint_best.pth --name no_wavelet_physics

  # 换缺失率
  python vis/export_ours.py --ckpt <...> --name separate --rate 0.50

输出
----
  vis/data/ours_{name}_test{rate}.npy      [N,85,125] float32  m/s
  vis/data/ablation_metrics.csv            追加一行 variant,rate,windows,MAE,RMSE

口径与 export_data.py 完全一致：同一 V2d 结构掩码、同一 69 个窗口、
同一 G->Refiner 流程、坏射线 72/76 线性插值。
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIS = os.path.join(ROOT, "vis")
for p in (ROOT, VIS):
    if p not in sys.path:
        sys.path.insert(0, p)

import export_data as ed
from config import Config
from untils.data import (
    SlidingWindowDataset, make_obs_rel, BAD_RAYS, PAD_LEFT,
)

METRIC_CSV = os.path.join(ed.OUT_DIR, "ablation_metrics.csv")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="joint_best.pth 路径")
    ap.add_argument("--name", required=True, help="输出名，如 separate / no_wavelet_physics")
    ap.add_argument("--rate", type=float, default=0.30, help="结构缺失率")
    ap.add_argument("--windows", type=int, default=ed.N_WINDOWS)
    ap.add_argument("--no-circular", action="store_true",
                    help="W 方向改零填充（训 w/o Circular Padding 的权重时必须加）")
    return ap.parse_args()


def override_from_ckpt(cfg, ckpt):
    """用 ckpt 内嵌的 cfg 覆盖网络结构相关字段，避免拿现行 config 硬套老权重。

    注意 ckpt 里存的是 `cfg.to_dict()`（字典），不是 Config 实例；两种形态都认。
    """
    ck = ckpt.get("cfg", None)
    if ck is None:
        print("[warn] ckpt 内没有 cfg，沿用当前 Config")
        return cfg

    def getsrc(k):
        if isinstance(ck, dict):
            return ck.get(k, None)
        return getattr(ck, k, None)

    keys = ("phys_channels", "base_filter", "hidden_channels", "num_layers",
            "input_steps", "pred_steps", "multi_step_predictions",
            "use_cue", "use_wavelet", "use_refiner", "n_wavelet_levels",
            "use_circular_pad", "protect_bad_rays_refiner")
    for k in keys:
        v = getsrc(k)
        if v is not None:
            setattr(cfg, k, v)
    print("[cfg] 由 ckpt 覆盖:", ", ".join(
        "%s=%s" % (k, getattr(cfg, k, None)) for k in ("phys_channels", "base_filter",
                                                      "use_wavelet", "n_wavelet_levels",
                                                      "use_circular_pad", "input_steps",
                                                      "multi_step_predictions")))
    return cfg


def fuse_to_field(parts, mask_np_save, cfg):
    """把 infer_ours 的输出逐窗贴回原始帧，口径同 export_data.export_variant。

    infer_ours 是按 batch 返回 (vt[B,H,W], art[B,H,W])，这里先摊平成逐窗口，
    否则 batch>1 时第 0 维会被当成窗口号，贴错位。
    """
    flat = []
    for vt, art in parts:
        n = min(vt.shape[0], art.shape[0])
        for bi in range(n):
            flat.append((vt[bi], art[bi]))
    flat = flat[:len(mask_np_save)]

    raw = np.load(cfg.test_npy).astype(np.float32)
    obs, rel = make_obs_rel(raw, cfg.phys_channels)

    out_list = []
    for i, (vt, art) in enumerate(flat):
        t = i + cfg.input_steps - 1
        valid_i = (obs[t] * rel[t])
        keep_valid = valid_i > 0.5
        for ray in BAD_RAYS:
            keep_valid[:, int(ray)] = True
        use = art & (valid_i > 0.5)
        for ray in BAD_RAYS:
            use[:, int(ray)] = True

        out = raw[t, :, :, 0].copy()
        out[use] = vt[use]
        # 坏射线列改用邻近方位线性插值（同 export_data 的 v2 修复）
        left_ray, right_ray = 72, 76
        if right_ray < out.shape[1]:
            left_col = out[:, left_ray].copy()
            right_col = out[:, right_ray].copy()
            span = right_ray - left_ray
            for ray in BAD_RAYS:
                w = (int(ray) - left_ray) / span
                out[:, int(ray)] = left_col * (1.0 - w) + right_col * w
        out[~keep_valid] = np.nan
        out_list.append(out)
    return np.stack(out_list).astype(np.float32), raw


def compute_valid(raw, cfg, n):
    obs, rel = make_obs_rel(raw, cfg.phys_channels)
    valid_list = []
    for i in range(n):
        t = i + cfg.input_steps
        v = (obs[t - 1] * rel[t - 1])
        for ray in BAD_RAYS:
            v[:, int(ray)] = 0.0
        valid_list.append(v)
    return np.stack(valid_list).astype(np.float32)


def append_metric(name, rate, windows, mae, rmse):
    rows = []
    key = (name, "%.2f" % rate, str(windows))
    if os.path.exists(METRIC_CSV):
        with open(METRIC_CSV, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    rows = [r for r in rows if (r.get("variant"), r.get("rate"), r.get("windows")) != key]
    rows.append({"variant": name, "rate": "%.2f" % rate,
                 "windows": str(windows), "MAE": "%.4f" % mae, "RMSE": "%.4f" % rmse})
    os.makedirs(os.path.dirname(METRIC_CSV), exist_ok=True)
    with open(METRIC_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "rate", "windows", "MAE", "RMSE"])
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["variant"]):
            w.writerow(r)
    print("[ok] 指标行已写入", METRIC_CSV)


def main():
    args = parse_args()
    n_windows = int(args.windows)
    ed.RATE = float(args.rate)
    ed.SPLIT = "test"
    ed.TAG = "test%d" % int(round(args.rate * 100))

    cfg = Config()
    cfg = override_from_ckpt(cfg, torch.load(args.ckpt, map_location="cpu", weights_only=False))
    if args.no_circular:
        cfg.use_circular_pad = False
    # 覆盖完 cfg 之后必须重新同步一次全局开关（Config() 只在构造时设过一次）
    from untils.circular_pad import set_circular_padding
    set_circular_padding(cfg.use_circular_pad)
    print("[pad] W 方向 %s" % ("circular" if cfg.use_circular_pad else "zero（消融）"))
    device = torch.device(cfg.device)
    print("=== 导出变体 %s ===" % args.name)
    print("ckpt:", args.ckpt)
    print("device=%s windows=%d rate=%.2f" % (device, n_windows, ed.RATE))

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    norm = ckpt["normalizer"]
    actual_pred_steps = max(cfg.multi_step_predictions)

    ds = SlidingWindowDataset(cfg.test_npy, normalizer=norm,
                              input_steps=cfg.input_steps,
                              pred_steps=actual_pred_steps,
                              phys_channels=cfg.phys_channels)
    print("数据集窗口数：%d（取前 %d）" % (len(ds), n_windows))
    if len(ds) < n_windows:
        raise ValueError("窗口数不足：%d < %d" % (len(ds), n_windows))
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)

    mask_np = ed.build_masks(loader, cfg, device, n_windows)
    print("掩码：%s 覆盖率=%.4f" % (mask_np.shape, mask_np.mean()))

    parts = ed.infer_ours(loader, cfg, device, ckpt, mask_np, n_windows)
    from untils.data import crop_to
    mask_save = np.stack([crop_to(m).astype(bool) for m in mask_np])

    ours, raw = fuse_to_field(parts[:n_windows], mask_save, cfg)
    out_path = os.path.join(ed.OUT_DIR, "ours_%s_%s.npy" % (args.name, ed.TAG))
    np.save(out_path, ours)
    print("[ok] 写出", out_path, ours.shape)

    clean = np.stack([raw[i + cfg.input_steps - 1, :, :, 0] for i in range(n_windows)]).astype(np.float32)
    valid = compute_valid(raw, cfg, n_windows)
    cm = mask_save & (valid > 0.5) & np.isfinite(clean) & np.isfinite(ours)
    mae = float(np.abs(ours - clean)[cm].mean())
    rmse = float(np.sqrt(((ours - clean)[cm] ** 2).mean()))
    print("[metric] %s  rate=%.2f  MAE=%.4f  RMSE=%.4f  (mask∩valid, m/s)"
          % (args.name, ed.RATE, mae, rmse))
    append_metric(args.name, ed.RATE, n_windows, mae, rmse)


if __name__ == "__main__":
    main()
