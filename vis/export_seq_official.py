# -*- coding: utf-8 -*-
"""给每个补全方法训一个 5 步 ConvLSTM 预测器，并导出多步预测序列（Fig 5 用）。

## 为什么需要这个脚本

官方表 4-Y（`compare/run_downstream.py`）的配置是 `PRED_STEPS = 1`，即**只预测下一帧**；
而 Fig 5 要画 t+1/t+3/t+5，Ours 那边用的是联合训练 ckpt 里 `pred_steps=5` 的 P
（`config.multi_step_predictions`）。两者不是同一个任务，所以

    表 4-Y（单步）  Ours 1.1407  <  biconvlstm 1.2276   → Ours 最好
    export_seq（5 步，共享 Ours 的 P） Ours 1.174 > 基线 1.138 → Ours 更差

并不互相否定：后者的问题在于**基线被喂进了 Ours 的 P**，P 是跟 Ours 的补全一起训的，
不是公平对照。所以要在同一预测步数下给每个方法各训一个 P，再比。

## 用法（服务器，项目根下）

```powershell
# 显存被别的任务占着时（nvidia-smi 只剩几个 G），压小 batch
python vis/export_seq_official.py --mode all --pred-steps 5 `
    --methods biconvlstm,cgan,dsaunet,gain --batch-size 2 --val-batch 2
# 显存够就直接跑
python vis/export_seq_official.py --mode all --pred-steps 5 --methods biconvlstm,cgan,dsaunet,gain
```

显存相关：`--batch-size` 覆盖 `compare/common/cfg.py` 的 BATCH_SIZE，`--val-batch`
控制验证分块（Tout=5 时一次性喂 68 窗会到 GB 级激活，必 OOM），`--device cpu` 可整体退回 CPU。
脚本启动会先打印 GPU 名和 free/total，**free 明显小于 total 说明卡被别的进程占着**，
这时要么等，要么 `CUDA_VISIBLE_DEVICES=1` 换个空卡，要么压 batch。

断点续训：训完写 `pred_ckpt5_*_e100.done`。**只有 .pth 没有 .done = 上次中断的残件**
（可能只训到 epoch 1 就被 OOM 打断），本脚本会判为无效并重训，避免拿半成品出图。

输出：`vis/data/predseq_{method}_test30_5step.npy`，形状 `[69,3,85,125]`（t+1/t+3/t+5，m/s，无效处 NaN）。
文件名带 `_5step` 是为了不覆盖共享 P 口径的旧文件；`vis/sequeue_pre.py --suffix _5step` 可读它。

Ours 的行不需要这里：用 `vis/export_seq.py` 即可（它读的是联合训练 ckpt 内嵌的 5 步 P，
与官方 `run_ours_eval.py` 同一来源）。
"""
import argparse
import os
import sys

# 缓解显存碎片。expandable_segments 只有 Linux 版 Torch 支持，Windows 上会打
# "expandable_segments not supported on this platform" 的 UserWarning，所以按平台开关。
if not sys.platform.startswith("win"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np                      # 必须在 torch 之前，避免 OMP #15
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "compare"))

from common import cfg as ccfg                                    # noqa: E402
from common.data import build_windows, future_norm, inverse_v     # noqa: E402
from baselines import api, nn_models                              # noqa: E402
from run_downstream import _predictor_input, _future, predict_pred  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["train", "eval", "all"])
    ap.add_argument("--rate", type=float, default=0.30)
    ap.add_argument("--pred-steps", type=int, default=5,
                    help="预测步数；官方 compare 默认 1，Fig 5 需要 5")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--methods", default="biconvlstm,cgan,dsaunet,gain")
    ap.add_argument("--windows", type=int, default=69,
                    help="前 N 个 test 窗口，默认 69 与既有 npy 对齐；<=0 全部")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "vis", "data"))
    ap.add_argument("--batch-size", type=int, default=None,
                    help="覆盖 cfg.BATCH_SIZE；显存紧张时给 4 或 2")
    ap.add_argument("--val-batch", type=int, default=8,
                    help="验证分块大小；给 2 最稳，给 1 最省显存")
    ap.add_argument("--device", default=None, help="默认跟 cfg.DEVICE，可强制 cpu")
    ap.add_argument("--no-cache", action="store_true", help="强制重训")
    return ap.parse_args()


def _ckpt_paths(method, args):
    p = ccfg.OUT_DIR / f"pred_ckpt5_{method}_r{int(args.rate * 100)}_e{args.epochs}.pth"
    return p, p.with_suffix(".done")


def train_one(method, args, train_windows, comp_train, val_windows, comp_val,
              device, batch_size):
    """镜像 compare/run_downstream.py 的 train_pred，只是换个 ckpt 名前缀 + 分块验证。"""
    ck, done = _ckpt_paths(method, args)
    if ck.exists() and done.exists() and not args.no_cache:
        print(f"  [p5] 复用已训完的 5 步预测器 {ck.name}")
        p = nn_models.build_predictor().to(device)
        p.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
        p.eval()
        return p
    if ck.exists() and not done.exists():
        print(f"  [p5] {ck.name} 是中断残件（无 .done，可能只训了几轮），重训")

    p = nn_models.build_predictor().to(device)
    val_x = torch.tensor(np.stack([
        _predictor_input(val_windows[i], comp_val[i]) for i in range(len(val_windows))
    ]), device=device).permute(0, 2, 1, 3, 4)
    val_y = torch.tensor(np.stack([
        _future(val_windows[i])[0] for i in range(len(val_windows))
    ]), device=device)[:, :, None]
    val_v = torch.tensor(np.stack([
        _future(val_windows[i])[1] for i in range(len(val_windows))
    ]), device=device)[:, :, None]

    opt = torch.optim.Adam(p.parameters(), lr=ccfg.LR)
    best = float("inf")
    n = len(train_windows)
    print(f"  [p5] train={n}, val={len(val_windows)}, epochs={args.epochs}, "
          f"batch={batch_size}, val_batch={args.val_batch}, device={device}")

    vb = max(1, args.val_batch)
    for ep in range(args.epochs):
        if str(device) == "cuda":
            torch.cuda.empty_cache()
        p.train()
        order = np.random.permutation(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, batch_size):
            x_l, yt_l, yv_l = [], [], []
            for i in order[s:s + batch_size]:
                x_l.append(_predictor_input(train_windows[i], comp_train[i]))
                yt, yv = _future(train_windows[i])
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
            # [FIX] 验证必须分块前向。val 有 68 个窗口，一次性喂进 GPU 时中间激活会到
            # GB 级（实测请求 5.02 GiB，而当时只剩 4.36 GiB，直接 OOM）。
            # 按 --val-batch 切块（默认 8），并逐块累加 loss，不在显存里堆 vp。
            tot_v, cnt_v = 0.0, 0
            for _s in range(0, val_x.shape[0], vb):
                gx = val_x[_s:_s + vb]
                gy = val_y[_s:_s + vb]
                gv = val_v[_s:_s + vb]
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
            print(f"  [p5] epoch {ep+1}/{args.epochs} train={tot/max(1,cnt):.5f} "
                  f"val={v:.5f}{mark}")

    p.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
    p.eval()
    done.touch()
    print(f"  [p5] best val={best:.5f} -> {ck.name}")
    return p


def main():
    args = parse_args()
    # 版本横幅：跑之前先确认服务器上这份是"分块验证 + 残件检测"版。
    # 若日志里看不到这一行，说明文件没覆盖成功，老版会在验证时一次性喂全部窗口而 OOM。
    print("[ver] export_seq_official v3 | 分块验证 + 残件(.done)检测 + 显存提示")
    ccfg.set_seed()
    ccfg.PRED_STEPS = args.pred_steps        # build_windows 在调用时读它
    if args.batch_size is not None:
        ccfg.BATCH_SIZE = args.batch_size
    device = args.device or ccfg.DEVICE
    batch_size = int(ccfg.BATCH_SIZE)
    tag = f"test{int(round(args.rate * 100))}"
    steps = [s for s in (1, 3, 5) if s <= args.pred_steps]
    os.makedirs(args.out_dir, exist_ok=True)

    if str(device) == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"[info] GPU {torch.cuda.current_device()}: "
              f"{torch.cuda.get_device_name(torch.cuda.current_device())}  "
              f"free {free / 2**30:.1f} / total {total / 2**30:.1f} GiB")
        if free / 2**30 < 6:
            print("[warn] 可用显存 < 6 GiB（可能有别的任务占着卡）。建议 "
                  "--batch-size 2 --val-batch 2，或 CUDA_VISIBLE_DEVICES 换空卡，"
                  "或 --device cpu")

    test_windows_all = build_windows("test", args.rate)
    n = len(test_windows_all) if args.windows <= 0 else min(args.windows, len(test_windows_all))
    test_windows = test_windows_all[:n]
    print(f"[info] pred_steps={args.pred_steps}, test 窗口 {n}/{len(test_windows_all)}, "
          f"取步 {steps}")

    gt_n = np.stack([future_norm(w) for w in test_windows]).astype(np.float32)
    gt = inverse_v(gt_n.reshape(-1, *gt_n.shape[-2:])).reshape(gt_n.shape)
    yv = np.stack([w["y_valid"] for w in test_windows])
    gt = np.where(yv > 0.5, gt, np.nan)

    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        print(f"== {method} ==")
        comp_test = api.completed_v(method, "test", rate=args.rate, epochs=args.epochs)
        if comp_test.shape[0] < n:
            print(f"[skip] {method} 补全只有 {comp_test.shape[0]} 窗 < {n}")
            continue

        p = None
        if args.mode in ("train", "all"):
            comp_train = api.completed_v(method, "train", rate=args.rate, epochs=args.epochs)
            comp_val = api.completed_v(method, "val", rate=args.rate, epochs=args.epochs)
            p = train_one(method, args,
                          build_windows("train", args.rate),
                          comp_train,
                          build_windows("val", args.rate),
                          comp_val,
                          device, batch_size)

        if args.mode in ("eval", "all"):
            if p is None:
                ck, done = _ckpt_paths(method, args)
                if not ck.exists():
                    print(f"[skip] {method}: 没有 {ck.name}，先跑 --mode train")
                    continue
                if not done.exists():
                    print(f"[skip] {method}: {ck.name} 是中断残件（无 .done），"
                          "用 --mode train --no-cache 重训")
                    continue
                p = nn_models.build_predictor().to(device)
                p.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
                p.eval()

            seq = np.stack([predict_pred(p, w, comp_test[i], device)
                            for i, w in enumerate(test_windows)])
            seq = inverse_v(seq.reshape(-1, *seq.shape[-2:])).reshape(seq.shape).astype(np.float32)
            seq = np.where(yv > 0.5, seq, np.nan)

            out = os.path.join(args.out_dir, f"predseq_{method}_{tag}_{args.pred_steps}step.npy")
            np.save(out, seq[:, [s - 1 for s in steps]])
            maes = []
            for s in steps:
                a, b = seq[:, s - 1], gt[:, s - 1]
                reg = np.isfinite(a) & np.isfinite(b)
                maes.append(float(np.abs(a - b)[reg].mean()) if reg.any() else float("nan"))
            print(f"[ok] {method:<10} -> {os.path.basename(out)}  MAE = "
                  + " / ".join(f"t+{s}:{v:.3f}" for s, v in zip(steps, maes)))

    if args.mode == "train":
        print("[done] 5 步预测器已训好，接着跑 --mode eval 导出序列")


if __name__ == "__main__":
    main()
