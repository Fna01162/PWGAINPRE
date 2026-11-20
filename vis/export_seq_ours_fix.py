# -*- coding: utf-8 -*-
"""附录消融 C 链：补全冻结 + 专用 5 步预测器，与 D 链（联合训练）对照。

## 定位（2026-11-13 更新，别按旧注释理解）

这是 **C 链（补全固定 + 预测）**，对应 `run_ours_eval --chain C` 的 5 步版本：
冻结 Ours 的补全（G + Refiner），只训一个 5 步 P，架构 / loss / epochs / val 选模
全与 `export_seq_official.py` 一致，唯一变量是喂进去的补全质量。

**它不是主结果。** 主结果是 D 链联合训练：vfill 重训后单步 1.0620、
5 步 1.0501/1.1583/1.2329，已经优于 C 链旧值 1.1013，不需要靠专用 P 挽尊。
这份脚本只用于附录里"开框架联合 vs 拆开分步"的对照。

历史动机（已过时）：当初联合（recon 口径）与 gain 打平在 1.16，
一度怀疑是 `lambda_pred=0.1` 让预测头欠训。后来探针证明真凶是
**预测器输入口径**（G 把未遮挡历史帧也重建了一遍），不是权重分配，见清单第十二节。

## 用法（服务器，项目根下）

```powershell
# 必须显式给 vfill 权重；默认路径是旧 recon 权重，仅为兼容保留
python vis/export_seq_ours_fix.py `
  --ckpt outputs_single_v/joint_pred_Tin10_Tout1_lp0.1_D_vfill/joint_best.pth

python vis/export_seq_ours_fix.py --ckpt <...> --epochs 3 --train-limit 8 --val-limit 4   # 冒烟
```

补全前向比较贵（train 266 + val 68 + test 69 窗，每窗 10 帧过 G），会缓存到
`vis/data/comp_ours_{split}_{ckpttag}_p5.npy`（**缓存名带权重标签**，换权重不会串用旧缓存，
ckpttag 取权重目录名去掉 `joint_pred_` 前缀）；`--no-cache-comp` 强制重算。

P 的输入口径 = **fill**（`predictor_input_fill`，与 D 链 vfill 一致），
不用 `run_downstream._predictor_input`（那个整窗换补全场，是已定位的缺陷口径）。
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
from train import build_contextual_fusion, make_training_cue            # noqa: E402
from common import cfg as ccfg                                          # noqa: E402
from common.masks import window_seed, window_train_structural           # noqa: E402
from common.data import build_windows, future_norm, inverse_v           # noqa: E402
from untils.data import SlidingWindowDataset, crop_to                   # noqa: E402
from untils.refiner import apply_refiner                                # noqa: E402
from model import UNetGenerator                                         # noqa: E402
from predictor import WindFieldPredictor                                # noqa: E402
from test_joint import build_refiner_from_checkpoint                    # noqa: E402
from run_downstream import _future                                          # noqa: E402
from run_downstream import pad_to, crop_to                                  # noqa: E402
from untils.pred_input import select_pred_v_series                          # noqa: E402

DATA = os.path.join(ROOT, "vis", "data")


def predictor_input_fill(win, comp_v):
    """P 的输入，与 untils/pred_input.py 的 fill 口径一致。

    不能直接用 run_downstream._predictor_input：那个把 10 帧的 V 整窗换成补全场，
    正是清单第十二节定位的缺陷（G 改写未遮挡历史帧）。这里历史帧保留原观测，
    只有 target 帧的孔用补全值。只改本脚本，不动 run_downstream（基线口径不变）。
    """
    v = select_pred_v_series(win["x"], comp_v, win.get("art"), "fill")
    comp4 = win["x"].copy()
    comp4[..., 0] = v
    return pad_to(np.transpose(comp4, (3, 0, 1, 2)))


def predict_pred_fill(p, win, comp_v, device):
    x = torch.tensor(predictor_input_fill(win, comp_v)[None], device=device)
    x = x.permute(0, 2, 1, 3, 4)
    pred = p(x)[0, :, 0]
    return crop_to(pred).cpu().numpy()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(
        ROOT, "outputs_single_v", "joint_pred_Tin10_Tout1_lp0.1_D", "joint_best.pth"))
    ap.add_argument("--mode", default="all", choices=["train", "eval", "all"])
    ap.add_argument("--rate", type=float, default=ccfg.MAIN_RATE)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--val-batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--train-limit", type=int, default=None, help="冒烟用，限制 train 窗口数")
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--out-dir", default=DATA)
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--no-cache-comp", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="强制重训 P")
    return ap.parse_args()


# ---------------------------------------------------------------- 补全前向（冻结）
def build_models(ckpt_path, chain, device):
    cfg = Config(chain_mode=chain)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    G = UNetGenerator(cfg.phys_channels * 2, 1, cfg.base_filter,
                      use_cue=True, use_nafblock=True, use_axial_w=True).to(device)
    G.load_state_dict(ckpt["model"])
    G.eval()
    R, _, _ = build_refiner_from_checkpoint(ckpt, cfg, device)
    return cfg, ckpt, G, R


def ours_completion(split, rate, cfg, ckpt, G, R, device, limit=None,
                    max_steps=5, force=False, ckpt_tag=""):
    """返回 Ours 的补全 V [N,Tin,H,W]（归一化）。口径 = 官方 run_ours_eval。"""
    tag = f"comp_ours_{split}_{ckpt_tag}_p{max_steps}" if ckpt_tag \
        else f"comp_ours_{split}_p{max_steps}"
    cache = os.path.join(DATA, tag + ".npy")
    nw = os.path.join(DATA, tag + ".nwin")
    if os.path.exists(cache) and os.path.exists(nw) and not force:
        n = int(open(nw).read().strip())
        arr = np.load(cache)
        if limit is None or limit >= n:
            print(f"  [comp] 复用缓存 {tag}.npy  {arr.shape}")
            return arr
        return arr[:limit]

    norm = ckpt["normalizer"]
    npy = {"train": cfg.train_npy, "val": cfg.val_npy, "test": cfg.test_npy}[split]
    ds = SlidingWindowDataset(npy, normalizer=norm, input_steps=cfg.input_steps,
                              pred_steps=max_steps, phys_channels=cfg.phys_channels)
    n = len(ds) if limit is None else min(limit, len(ds))
    ds.length = n
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size,
                                         shuffle=False, num_workers=0)
    print(f"  [comp] {split}: {n} 窗过 G/Refiner（补全冻结，只前向）")

    out, win_idx = [], 0
    with torch.no_grad():
        for hx, hm, hr, _fx, _fm, _fr in loader:
            hx, hm, hr = hx.to(device), hm.to(device), hr.to(device)
            B, Tin = hx.shape[0], hx.shape[2]
            target_t = min(int(ccfg.TARGET_FRAME), Tin - 1)
            art = torch.tensor(np.stack([
                window_train_structural(
                    (hm * hr)[b, 0].cpu().numpy(), rate,
                    window_seed(split, rate, win_idx + b), target_t)
                for b in range(B)]), device=device)
            win_idx += B
            art5 = art[:, None].repeat(1, cfg.phys_channels, 1, 1, 1)

            valid_h = hm * hr
            given = hm * (1 - art5)
            xin = hx.clone()
            xin[:, :, target_t:target_t + 1] = (
                hx[:, :, target_t:target_t + 1] * given[:, :, target_t:target_t + 1])
            min_ = hm.clone()
            min_[:, :, target_t:target_t + 1] = given[:, :, target_t:target_t + 1]
            cue, em = make_training_cue(xin, min_, hr, hm, target_t)
            xb = build_contextual_fusion(xin, em, cue, torch.zeros_like(xin), 0.)

            vcomp = G(xb, em)                                   # [B,1,Tin,H,W]
            if R is not None:
                v_t = vcomp[:, :, target_t]
                x_t = hx[:, :, target_t:target_t + 1]
                vcomp[:, :, target_t:target_t + 1] = apply_refiner(
                    R, v_t, x_t, hm[:, :, target_t], hr[:, :, target_t],
                    valid_h[:, :, target_t], cfg, device).unsqueeze(2)
            out.append(vcomp[:, 0].cpu().numpy().astype(np.float32))

    arr = np.concatenate(out, 0)[:n]
    np.save(cache, arr)
    with open(nw, "w") as f:
        f.write(str(arr.shape[0]))
    print(f"  [comp] {split} 补全完成 {arr.shape} -> {tag}.npy")
    return arr


# ---------------------------------------------------------------- P 训练（与基线同协议）
def train_p(args, train_w, comp_train, val_w, comp_val, device, batch_size,
            ckpt_tag=""):
    tag = f"oursfix_{ckpt_tag}" if ckpt_tag else "oursfix"
    ck = os.path.join(ccfg.OUT_DIR,
                      f"pred_ckpt5_{tag}_r{int(args.rate * 100)}_e{args.epochs}.pth")
    done = ck + ".done"
    if os.path.exists(ck) and os.path.exists(done) and not args.no_cache:
        print(f"  [p5] 复用已训完的专用 P {os.path.basename(ck)}")
        p = WindFieldPredictor(4 + 2, 64, 2, 3, 5).to(device)
        p.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
        p.eval()
        return p
    if os.path.exists(ck) and not os.path.exists(done):
        print(f"  [p5] {os.path.basename(ck)} 无 .done（残件），重训")

    p = WindFieldPredictor(4 + 2, 64, 2, 3, 5).to(device)
    val_x = torch.tensor(np.stack([
        predictor_input_fill(val_w[i], comp_val[i]) for i in range(len(val_w))
    ]), device=device).permute(0, 2, 1, 3, 4)
    val_y = torch.tensor(np.stack([
        _future(val_w[i])[0] for i in range(len(val_w))
    ]), device=device)[:, :, None]
    val_v = torch.tensor(np.stack([
        _future(val_w[i])[1] for i in range(len(val_w))
    ]), device=device)[:, :, None]

    opt = torch.optim.Adam(p.parameters(), lr=ccfg.LR)
    best = float("inf")
    n = len(train_w)
    vb = max(1, args.val_batch)
    print(f"  [p5] train={n}, val={len(val_w)}, epochs={args.epochs}, "
          f"batch={batch_size}, val_batch={vb}, device={device}")

    for ep in range(args.epochs):
        if str(device) == "cuda":
            torch.cuda.empty_cache()
        p.train()
        order = np.random.permutation(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, batch_size):
            x_l, yt_l, yv_l = [], [], []
            for i in order[s:s + batch_size]:
                x_l.append(predictor_input_fill(train_w[i], comp_train[i]))
                yt, yv = _future(train_w[i])
                yt_l.append(yt)
                yv_l.append(yv)
            x = torch.tensor(np.stack(x_l), device=device).permute(0, 2, 1, 3, 4)
            yt = torch.tensor(np.stack(yt_l), device=device)[:, :, None]
            yv = torch.tensor(np.stack(yv_l), device=device)[:, :, None]
            pred = p(x)
            loss = (((pred - yt) ** 2) * yv).sum() / yv.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            cnt += 1
            del x, yt, yv, pred, loss

        p.eval()
        with torch.no_grad():
            tot_v, cnt_v = 0.0, 0
            for _s in range(0, val_x.shape[0], vb):
                gx, gy, gv = (val_x[_s:_s + vb], val_y[_s:_s + vb], val_v[_s:_s + vb])
                vp = p(gx)
                tot_v += float((((vp - gy) ** 2) * gv).sum()
                               / gv.sum().clamp_min(1.0)) * gx.shape[0]
                cnt_v += gx.shape[0]
                del gx, gy, gv, vp
        v = tot_v / max(cnt_v, 1)
        mark = ""
        if v < best:
            best = v
            torch.save(p.state_dict(), ck)
            mark = "  <- best"
        if (ep + 1) % 10 == 0 or mark:
            print(f"  [p5] epoch {ep+1}/{args.epochs} "
                  f"train={tot/max(1,cnt):.5f} val={v:.5f}{mark}")

    p.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
    p.eval()
    with open(done, "w") as f:
        f.write("ok")
    print(f"  [p5] best val={best:.5f} -> {os.path.basename(ck)}")
    return p


def main():
    args = parse_args()
    ccfg.set_seed()
    print("[ver] export_seq_ours_fix v2 | C 链（补全冻结 + 专用 5 步 P），"
          "P 输入 = fill 口径，缓存带 ckpt 标签")
    ccfg.PRED_STEPS = 5
    if args.batch_size is not None:
        ccfg.BATCH_SIZE = args.batch_size
    device = torch.device(args.device or ccfg.DEVICE)
    batch_size = int(ccfg.BATCH_SIZE)
    tag = "test%d" % int(round(args.rate * 100))
    steps = [1, 3, 5]

    cfg, ckpt, G, R = build_models(args.ckpt, "D", device)
    ckpt_tag = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    ckpt_tag = ckpt_tag.replace("joint_pred_", "") or "default"
    print(f"  G/Refiner 就绪；Refiner={'有' if R is not None else '无'}；"
          f"ckpt_tag={ckpt_tag}")

    comp_train = comp_val = None
    p = None
    if args.mode in ("train", "all"):
        comp_train = ours_completion("train", args.rate, cfg, ckpt, G, R, device,
                                     args.train_limit, force=args.no_cache_comp,
                                     ckpt_tag=ckpt_tag)
        comp_val = ours_completion("val", args.rate, cfg, ckpt, G, R, device,
                                   args.val_limit, force=args.no_cache_comp,
                                   ckpt_tag=ckpt_tag)
        train_w = build_windows("train", args.rate, args.train_limit)
        val_w = build_windows("val", args.rate, args.val_limit)
        p = train_p(args, train_w[:len(comp_train)], comp_train,
                    val_w[:len(comp_val)], comp_val, device, batch_size,
                    ckpt_tag=ckpt_tag)

    if args.mode in ("eval", "all"):
        if p is None:
            tag_p = f"oursfix_{ckpt_tag}" if ckpt_tag else "oursfix"
            ck = os.path.join(ccfg.OUT_DIR,
                              f"pred_ckpt5_{tag_p}_r{int(args.rate * 100)}_e{args.epochs}.pth")
            if not os.path.exists(ck) or not os.path.exists(ck + ".done"):
                print("[skip] 没有训完的专用 P，先跑 --mode train")
                return
            p = WindFieldPredictor(4 + 2, 64, 2, 3, 5).to(device)
            p.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            p.eval()

        comp_test = ours_completion("test", args.rate, cfg, ckpt, G, R, device,
                                    None, force=args.no_cache_comp,
                                    ckpt_tag=ckpt_tag)
        test_w = build_windows("test", args.rate)
        n = min(len(test_w), len(comp_test))
        seq = np.stack([predict_pred_fill(p, test_w[i], comp_test[i], device)
                        for i in range(n)])
        seq = inverse_v(seq.reshape(-1, *seq.shape[-2:])).reshape(seq.shape)
        yv = np.stack([w["y_valid"] for w in test_w[:n]])
        gt = np.stack([future_norm(w) for w in test_w[:n]]).astype(np.float32)
        gt = inverse_v(gt.reshape(-1, *gt.shape[-2:])).reshape(gt.shape)
        seq = np.where(yv > 0.5, seq, np.nan).astype(np.float32)
        gt = np.where(yv > 0.5, gt, np.nan)

        # 与基线同一像素集：以 gtseq_test30.npy 为基准裁交集
        ref_path = os.path.join(DATA, f"gtseq_{tag}.npy")
        ref = np.load(ref_path) if os.path.exists(ref_path) else None

        name = args.out_name or f"predseq_ours_fix_{tag}_5step.npy"
        out_path = os.path.join(args.out_dir, name)
        np.save(out_path, seq[:, [s - 1 for s in steps]])
        print(f"[ok] 写出 {out_path}  {seq.shape}")

        for s in steps:
            a, b = seq[:, s - 1], (ref[:, s - 1] if ref is not None else gt[:, s - 1])
            reg = np.isfinite(a) & np.isfinite(b)
            print(f"  t+{s}: MAE={float(np.abs(a - b)[reg].mean()):.4f} m/s"
                  f"  （基线同像素集，n={int(reg.sum())}）")


if __name__ == "__main__":
    main()
