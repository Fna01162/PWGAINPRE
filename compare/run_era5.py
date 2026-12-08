# -*- coding: utf-8 -*-
"""对比算法在 ERA5 上的跨数据集泛化评估（零样本迁移，只推理不训练）。

与 eval_era5.py（ours 专用）对齐口径：
  - 数据：dataset/era5_split/test.npy (113, 61, 61, 9)
    ch0=风速大小(目标), ch1=u, ch2=v, ch3=温度K(条件通道), ch7=obs, ch8=rel
  - 挖洞：build_block_hole（矩形块+散点，30%），不用雷达结构楔
  - 归一化：ckpt（雷达 normalizer，严格零样本）/ era5（ERA5 重新 fit）两种口径
  - 模型：直接加载 compare/outputs/ckpt_{method}_30.pth，全卷积吃 61x61，不 pad/crop
  - 每个方法输出两行：补全（target 帧人工洞）+ 1 步预测（复用雷达
    run_downstream 缓存的 ConvLSTM predictor，零样本迁移，不 pad）
"""
import os, sys, argparse
import numpy as np
import torch
from tqdm import tqdm

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)
for p in (ROOT, PROJ):
    if p not in sys.path:
        sys.path.insert(0, p)

from untils.data import Normalizer, make_obs_rel
from compare.common import cfg as CFG
from compare.baselines import nn_models
from compare.baselines.nn_trainer import patch_infer, patch_grid, _extract_patch, make_delta

# ---- 复用 eval_era5.py 的 build_block_hole ----
from eval_era5 import build_block_hole, to_physical


def wavelet_hf_error(pred, truth, hole):
    """W-HFF: Haar DWT 高频子带 (LH/HL/HH) 误差。

    只统计 2x2 块四个像素全部在 hole 内的子带系数。
    pred/truth/hole 均为 [H,W]。
    """
    def haar(x):
        a = x[0::2, 0::2]; b = x[0::2, 1::2]
        c = x[1::2, 0::2]; d = x[1::2, 1::2]
        h = min(a.shape[0], b.shape[0], c.shape[0], d.shape[0])
        w = min(a.shape[1], b.shape[1], c.shape[1], d.shape[1])
        a, b, c, d = a[:h, :w], b[:h, :w], c[:h, :w], d[:h, :w]
        LH = (a - b + c - d) / 2.0
        HL = (a + b - c - d) / 2.0
        HH = (a - b - c + d) / 2.0
        return LH, HL, HH
    Lp_p, Hp_p, HH_p = haar(pred)
    Lp_t, Hp_t, HH_t = haar(truth)
    ma = hole[0::2, 0::2]; mb = hole[0::2, 1::2]
    mc = hole[1::2, 0::2]; md = hole[1::2, 1::2]
    h = min(ma.shape[0], mb.shape[0], mc.shape[0], md.shape[0])
    w = min(ma.shape[1], mb.shape[1], mc.shape[1], md.shape[1])
    msub = ma[:h, :w] & mb[:h, :w] & mc[:h, :w] & md[:h, :w]
    if not msub.any():
        return float("nan")
    e = (np.abs(Lp_p[:h, :w] - Lp_t[:h, :w])
         + np.abs(Hp_p[:h, :w] - Hp_t[:h, :w])
         + np.abs(HH_p[:h, :w] - HH_t[:h, :w]))[msub]
    return float(e.mean())


def pearson_cc(pred, truth, hole):
    p = pred[hole]; t = truth[hole]
    if p.size < 3 or p.std() < 1e-8 or t.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(p, t)[0, 1])


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="hess,biconvlstm,cgan,dsaunet,brits,saits,zero,mean,linear,knn")
    ap.add_argument("--mask-ratio", type=float, default=0.30)
    ap.add_argument("--scatter-ratio", type=float, default=0.05)
    ap.add_argument("--input-steps", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--norm-mode", default="both", choices=["ckpt", "era5", "both"])
    ap.add_argument("--pred-epochs", type=int, default=CFG.EPOCHS,
                    help="雷达 predictor 缓存文件名中的 epochs（默认 cfg.EPOCHS）")
    ap.add_argument("--no-predict", action="store_true",
                    help="只评估补全，不加载 ConvLSTM predictor")
    ap.add_argument("--out-csv", default=os.path.join(ROOT, "outputs", "era5_baselines.csv"))
    return ap.parse_args()


def load_era5(split):
    path = os.path.join(PROJ, "dataset", "era5_split", f"{split}.npy")
    arr = np.load(path).astype(np.float32)
    phys = arr[..., 0:4].copy()          # ch0=目标, ch1/u, ch2/v, ch3/T
    obs = arr[..., 7].copy()             # ch7=obs
    rel = arr[..., 8].copy()             # ch8=rel
    return phys, obs, rel


def make_norm_ckpt():
    """雷达训练集 fit 的 Normalizer（与 compare/common/data.py get_normalizer 一致）。"""
    arr = np.load(CFG.TRAIN_NPY).astype(np.float32)
    obs, _ = make_obs_rel(arr, CFG.PHYS_CHANNELS)
    n = Normalizer("minmax", 99.5, CFG.PHYS_CHANNELS).fit(arr, obs)
    return n


def make_norm_era5():
    """ERA5 训练集重新 fit。"""
    phys, obs, rel = load_era5("train")
    valid = (obs * rel).astype(np.float32)
    n = Normalizer("minmax", 99.5, 4).fit(phys, valid)
    return n


def cue_fill(clean, valid_w, art, target_t):
    """V 通道缺失区=最近有效帧值，其余通道缺失区=0。与 compare/common/data.py 一致。"""
    T, H, W = clean.shape[:3]
    em = ((valid_w > 0.5) & (art < 0.5)).astype(np.float32)
    v = clean[..., 0]
    t_idx = np.arange(T, dtype=np.float32)
    dist = np.abs(t_idx[:, None, None] - float(target_t))
    dist = np.broadcast_to(dist, (T, H, W)).astype(np.float32).copy()
    dist[em < 0.5] = np.inf
    nt = np.argmin(dist, axis=0)
    md = np.min(dist, axis=0)
    hc = np.isfinite(md)
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    cue = np.where(hc, v[nt, rows, cols], 0.0)
    out = clean.copy()
    out[..., 0] = em * clean[..., 0] + (1.0 - em) * cue[None]
    for c in range(1, clean.shape[-1]):
        out[..., c] = em * clean[..., c]
    return out.astype(np.float32)


def build_windows_era5(phys, obs, rel, norm, in_steps, mask_ratio, scatter_ratio, seed, limit=None):
    valid = (obs * rel).astype(np.float32)
    clean_all = np.nan_to_num(phys, nan=0.0, posinf=0.0, neginf=0.0)
    xn = norm.transform(clean_all)
    T = phys.shape[0]
    n_win = T - in_steps
    if limit:
        n_win = min(n_win, limit)
    rng = np.random.default_rng(seed)
    wins = []
    target_t = in_steps - 1
    for i in range(n_win):
        # 多读一帧未来帧（第 in_steps 帧）作为预测真值
        sl = slice(i, i + in_steps + 1)
        clean = xn[sl].copy()
        valid_w = valid[sl]
        # 只在 target 帧挖洞
        art = np.zeros((in_steps + 1, phys.shape[1], phys.shape[2]), dtype=np.float32)
        art[target_t] = build_block_hole(valid_w[target_t], rng, mask_ratio, scatter_ratio)
        x = np.where(art[..., None] > 0.5, 0.0, clean).astype(np.float32)
        x_cue = cue_fill(clean, valid_w, art, target_t)
        wins.append({
            "x": x[:in_steps], "x_cue": x_cue[:in_steps],
            "clean": clean[:in_steps],
            "art": art[:in_steps], "valid": valid_w[:in_steps],
            "future": clean[in_steps, ..., 0],
            "future_valid": valid_w[in_steps],
        })
    return wins


def load_model(method, device):
    p = os.path.join(CFG.OUT_DIR, f"ckpt_{method}_30.pth")
    if CFG.USE_CUE and os.path.exists(os.path.join(CFG.OUT_DIR, f"ckpt_{method}_30_cue.pth")):
        p = os.path.join(CFG.OUT_DIR, f"ckpt_{method}_30_cue.pth")
    ckpt = torch.load(p, map_location=device, weights_only=True)
    if method in ("hess", "biconvlstm"):
        m = nn_models.MemoryUNet(base=16, partial=(method == "hess"))
        m.load_state_dict(ckpt)
        return m.to(device).eval()
    if method == "cgan":
        m = nn_models.NestedUNet()
        m.load_state_dict(ckpt)
        return m.to(device).eval()
    if method == "dsaunet":
        m = nn_models.DSAUNet()
        m.load_state_dict(ckpt)
        return m.to(device).eval()
    if method == "brits":
        n_v = CFG.PATCH ** 2
        n_in = CFG.PHYS_CHANNELS * n_v
        m = nn_models.BRITS(n_v, n_in, 64)
        m.load_state_dict(ckpt)
        return m.to(device).eval()
    if method == "saits":
        n_v = CFG.PATCH ** 2
        n_in = CFG.PHYS_CHANNELS * n_v
        m = nn_models.SAITS(n_v, n_in)
        m.load_state_dict(ckpt)
        return m.to(device).eval()
    raise ValueError(method)


def infer_grid_temp(model, win, device):
    """hess/biconvlstm: 整幅时序，吃 [1,T,C,H,W]。"""
    mobs = win["valid"] * (1.0 - win["art"])
    src = win["x_cue"] if CFG.USE_CUE else win["x"]
    xt = np.transpose(src, (3, 0, 1, 2))[None]            # [1,C,T,H,W] -> 模型要 [B,T,C,H,W]
    xt = np.transpose(xt, (0, 2, 1, 3, 4))                  # [1,T,C,H,W]
    mt = mobs[None, :, None]                                # [1,T,1,H,W]
    with torch.no_grad():
        x = torch.tensor(xt, device=device, dtype=torch.float32)
        m = torch.tensor(mt, device=device, dtype=torch.float32)
        pred = model(x, m)[0, :, 0].cpu().numpy()           # [T,H,W]
    return mobs * win["x"][..., 0] + (1.0 - mobs) * pred


def infer_frame(model, win, device):
    """cgan/dsaunet: 逐帧，只推 target 帧。"""
    src = win["x_cue"] if CFG.USE_CUE else win["x"]
    target_t = src.shape[0] - 1
    mobs = win["valid"] * (1.0 - win["art"])
    xt = np.transpose(src[target_t], (2, 0, 1))[None]     # [1,C,H,W]
    mt = mobs[target_t][None, None]                               # [1,1,H,W]
    with torch.no_grad():
        x = torch.tensor(xt, device=device, dtype=torch.float32)
        m = torch.tensor(mt, device=device, dtype=torch.float32)
        pred = model(x, m)[0, 0].cpu().numpy()                 # [H,W]
    comp_t = mobs[target_t] * win["x"][target_t, ..., 0] + (1.0 - mobs[target_t]) * pred
    return comp_t


def infer_patch(model, win, device):
    """brits/saits: 补丁式重叠推理，复用 nn_trainer.patch_infer。"""
    return patch_infer(model, win, device)[-1]   # 只取 target 帧


def infer_baseline(win, method):
    """经典基线：zero / linear / knn，只在 target 帧上操作。"""
    target_t = win["x"].shape[0] - 1
    mobs = win["valid"] * (1.0 - win["art"])
    observed = win["x"][target_t, ..., 0]   # 归一化空间
    H, W = observed.shape
    hole = (1.0 - mobs[target_t]) > 0.5

    if method == "zero":
        pred = np.zeros_like(observed)
    elif method == "mean":
        obs_vals = observed[mobs[target_t] > 0.5]
        pred = np.full_like(observed, float(obs_vals.mean()) if obs_vals.size else 0.0)
    elif method in ("linear", "knn"):
        from scipy.interpolate import griddata
        obs_mask = mobs[target_t] > 0.5
        pts = np.argwhere(obs_mask)
        vals = observed[obs_mask]
        grid = np.array(np.meshgrid(np.arange(H), np.arange(W), indexing="ij")).reshape(2, -1).T
        kind = "linear" if method == "linear" else "nearest"
        pred_flat = griddata(pts, vals, grid, method=kind, fill_value=0.0)
        pred = pred_flat.reshape(H, W)
    else:
        raise ValueError(method)

    comp_t = mobs[target_t] * observed + (1.0 - mobs[target_t]) * pred
    return comp_t


def load_predictor(method, pred_epochs, device):
    """加载雷达 run_downstream 缓存的 ConvLSTM predictor（零样本迁移，优先新 _mae.pth）。"""
    ckpt_mae = CFG.OUT_DIR / f"pred_ckpt_{method}_r30_e{pred_epochs}_mae.pth"
    ckpt_old = CFG.OUT_DIR / f"pred_ckpt_{method}_r30_e{pred_epochs}.pth"
    ckpt_path = ckpt_mae if ckpt_mae.exists() else ckpt_old
    if not ckpt_path.exists():
        print(f"  [warn] 无 predictor 缓存: {ckpt_mae.name}，跳过预测")
        return None
    p = nn_models.build_predictor().to(device)
    p.load_state_dict(torch.load(ckpt_path, map_location=device,
                                 weights_only=True))
    return p.eval()


def predict_future(p, comp_seq, device):
    """[FIX P0-3] 补全序列（[T,H,W,C]，只取 V 通道0）→ ConvLSTM(1ch) 未来 1 步，返回归一化预测 [H,W]。"""
    v_only = comp_seq[..., 0:1]                       # [T,H,W,1] 对齐 build_predictor(input_channels=1)
    xt = np.transpose(v_only, (0, 3, 1, 2))[None]     # [1,T,1,H,W]
    with torch.no_grad():
        x = torch.tensor(xt, device=device, dtype=torch.float32)
        out = p(x)[0, 0, 0].cpu().numpy()             # [H,W]
    return out


def run_method(method, wins, norm, device, data_range, predictor=None):
    is_baseline = method in ("zero", "mean", "linear", "knn")
    model = None if is_baseline else load_model(method, device)
    target_t_idx = wins[0]["x"].shape[0] - 1
    ae, se, n = 0.0, 0.0, 0
    whff_vals, cc_vals = [], []
    mape_sum, mape_n, sum_t, sum_t2 = 0.0, 0, 0.0, 0.0
    pae, pse, pn = 0.0, 0.0, 0
    pwhff_vals, pcc_vals = [], []
    pmape_sum, pmape_n, psum_t, psum_t2 = 0.0, 0, 0.0, 0.0
    for w in tqdm(wins, desc=method):
        if is_baseline:
            comp_t = infer_baseline(w, method)
        elif method in ("hess", "biconvlstm"):
            comp_t = infer_grid_temp(model, w, device)[target_t_idx]
        elif method in ("brits", "saits"):
            comp_t = infer_patch(model, w, device)
        else:
            comp_t = infer_frame(model, w, device)
        # 只在 art 位置评估
        hole = w["art"][target_t_idx] > 0.5
        truth = w["clean"][target_t_idx, ..., 0]   # 归一化真值
        pred_norm = comp_t
        # 换算回物理单位
        lo, hi = float(norm.lo[0]), float(norm.hi[0])
        truth_phys = to_physical(truth, lo, hi)
        pred_phys = to_physical(pred_norm, lo, hi)
        if hole.any():
            t_h = truth_phys[hole]
            diff = pred_phys[hole] - t_h
            ae += float(np.abs(diff).sum())
            se += float((diff ** 2).sum())
            n += int(hole.sum())
            whff_vals.append(wavelet_hf_error(pred_phys, truth_phys, hole))
            cc_vals.append(pearson_cc(pred_phys, truth_phys, hole))
            # MAPE：跳过 |truth| 接近 0 的像素，防止除爆
            safe = np.abs(t_h) > 1e-6
            if safe.any():
                mape_sum += float(np.sum(np.abs(diff[safe]) / np.abs(t_h[safe])))
                mape_n += int(safe.sum())
            # R² 用的真值一阶/二阶矩
            sum_t += float(t_h.sum())
            sum_t2 += float((t_h ** 2).sum())

        # ---- 未来 1 步预测（零样本迁移的雷达 predictor）----
        if predictor is not None:
            comp_seq = w["clean"].copy()
            comp_seq[target_t_idx, ..., 0] = comp_t
            fut_pred_norm = predict_future(predictor, comp_seq, device)
            fut_mask = w["future_valid"] > 0.5
            if fut_mask.any():
                fut_pred_phys = to_physical(fut_pred_norm, lo, hi)
                fut_truth_phys = to_physical(w["future"], lo, hi)
                ft_h = fut_truth_phys[fut_mask]
                fdiff = fut_pred_phys[fut_mask] - ft_h
                pae += float(np.abs(fdiff).sum())
                pse += float((fdiff ** 2).sum())
                pn += int(fut_mask.sum())
                pwhff_vals.append(
                    wavelet_hf_error(fut_pred_phys, fut_truth_phys, fut_mask))
                pcc_vals.append(
                    pearson_cc(fut_pred_phys, fut_truth_phys, fut_mask))
                fsafe = np.abs(ft_h) > 1e-6
                if fsafe.any():
                    pmape_sum += float(np.sum(
                        np.abs(fdiff[fsafe]) / np.abs(ft_h[fsafe])))
                    pmape_n += int(fsafe.sum())
                psum_t += float(ft_h.sum())
                psum_t2 += float((ft_h ** 2).sum())

    whff_vals = [s for s in whff_vals if not np.isnan(s)]
    cc_vals = [c for c in cc_vals if not np.isnan(c)]
    ss_tot = sum_t2 - sum_t ** 2 / max(n, 1)
    r2 = 1.0 - se / ss_tot if ss_tot > 1e-12 else float("nan")
    comp_result = {
        "MAE": ae / max(n, 1),
        "RMSE": float(np.sqrt(se / max(n, 1))),
        "MAPE(%)": 100.0 * mape_sum / mape_n if mape_n else float("nan"),
        "R2": r2,
        "W-HFF": float(np.mean(whff_vals)) if whff_vals else float("nan"),
        "CC": float(np.mean(cc_vals)) if cc_vals else float("nan"),
        "pixels": n,
    }
    pred_result = None
    if predictor is not None and pn > 0:
        pwhff_vals = [s for s in pwhff_vals if not np.isnan(s)]
        pcc_vals = [c for c in pcc_vals if not np.isnan(c)]
        pss_tot = psum_t2 - psum_t ** 2 / pn
        pr2 = 1.0 - pse / pss_tot if pss_tot > 1e-12 else float("nan")
        pred_result = {
            "MAE": pae / pn,
            "RMSE": float(np.sqrt(pse / pn)),
            "MAPE(%)": 100.0 * pmape_sum / pmape_n if pmape_n else float("nan"),
            "R2": pr2,
            "W-HFF": float(np.mean(pwhff_vals)) if pwhff_vals else float("nan"),
            "CC": float(np.mean(pcc_vals)) if pcc_vals else float("nan"),
            "pixels": pn,
        }
    return comp_result, pred_result


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    phys, obs, rel = load_era5("test")
    print(f"[ERA5 test] {phys.shape}")

    # data_range = 全样本真值极差（物理单位）
    all_clean = np.nan_to_num(phys[..., 0], nan=0.0)
    data_range = float(all_clean.max() - all_clean.min())
    print(f"[data_range] {data_range:.3f}")

    norms = {}
    if args.norm_mode in ("ckpt", "both"):
        norms["ckpt"] = make_norm_ckpt()
        print(f"[norm=ckpt] V lo={norms['ckpt'].lo[0]:.3f} hi={norms['ckpt'].hi[0]:.3f}")
    if args.norm_mode in ("era5", "both"):
        norms["era5"] = make_norm_era5()
        print(f"[norm=era5] V lo={norms['era5'].lo[0]:.3f} hi={norms['era5'].hi[0]:.3f}")

    methods = args.methods.split(",")
    rows = []
    for mode_name, norm in norms.items():
        wins = build_windows_era5(
            phys, obs, rel, norm, args.input_steps,
            args.mask_ratio, args.scatter_ratio, args.seed, args.limit)
        print(f"\n=== norm={mode_name}, {len(wins)} windows ===")
        for m in methods:
            predictor = None
            if not args.no_predict:
                predictor = load_predictor(m, args.pred_epochs, device)
            comp_r, pred_r = run_method(
                m, wins, norm, device, data_range, predictor=predictor)
            rows.append((mode_name, "补全", m, comp_r))
            print(f"  {m:12s} [补全]   MAE={comp_r['MAE']:.4f} RMSE={comp_r['RMSE']:.4f} "
                  f"MAPE={comp_r['MAPE(%)']:.2f}% R2={comp_r['R2']:.4f} "
                  f"W-HFF={comp_r['W-HFF']:.4f} CC={comp_r['CC']:.4f}")
            if pred_r is not None:
                rows.append((mode_name, "1步预测", m, pred_r))
                print(f"  {m:12s} [1步预测] MAE={pred_r['MAE']:.4f} RMSE={pred_r['RMSE']:.4f} "
                      f"MAPE={pred_r['MAPE(%)']:.2f}% R2={pred_r['R2']:.4f} "
                      f"W-HFF={pred_r['W-HFF']:.4f} CC={pred_r['CC']:.4f}")

    # 写 CSV
    import csv
    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["norm_mode", "实验类型", "method", "MAE", "RMSE",
                    "MAPE(%)", "R2", "W-HFF", "CC", "pixels"])
        for mode_name, exp_type, m, r in rows:
            w.writerow([mode_name, exp_type, m, f"{r['MAE']:.5f}", f"{r['RMSE']:.5f}",
                        f"{r['MAPE(%)']:.5f}", f"{r['R2']:.5f}",
                        f"{r['W-HFF']:.5f}", f"{r['CC']:.5f}", r["pixels"]])
    print(f"\n[saved] {args.out_csv}")


if __name__ == "__main__":
    main()
