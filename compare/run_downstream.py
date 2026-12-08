# -*- coding: utf-8 -*-
"""表 4-Y：下游预测对比。

各补全方法（分离训练）的结果统一送入 ConvLSTM 预测器，比较未来帧预测指标。
用法：
    python run_downstream.py
    python run_downstream.py --methods zero,linear --limit 20 --epochs 20
"""
import argparse
import csv
import gc

import numpy as np
import torch

from common import cfg
from common.data import build_windows, future_norm, inverse_v
from common import metrics
from baselines import api, nn_models
from untils.data import pad_to, crop_to

# [FIX P1-2] 补齐论文表 6-8 所需的全部基线（加入 knn、brits）
DEFAULT_METHODS = [
    "zero", "linear", "knn", "gain", "brits", "saits", "hess", "biconvlstm",
    "cgan", "dsaunet",
]
DISPLAY = {
    "cgan": "CGAN (U-Net++, TGRS'23)",
    "dsaunet": "DSA-UNet (RS'23)",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    p.add_argument("--rate", type=float, default=cfg.MAIN_RATE)
    p.add_argument("--ckpt-rate", type=float, default=None,
                   help="加载的模型权重训练遮挡率（默认=--rate；缺失率扫描固定用 "
                        "主场景 0.3 权重评估各率时传 0.3）")
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--no-cache", action="store_true",
                   help="强制重训 predictor（口径/epochs 变更时用）")
    return p.parse_args()


def _predictor_input(win, comp_v):
    # predictor 只用风速通道 V（1 通道），不喂物理通道/掩码
    arr = np.asarray(comp_v, dtype=np.float32)[None]  # [1, Tin, H, W]
    return pad_to(arr)


def _future(win):
    # 未来帧 V（归一化）与有效掩码：[Tout, 1, PAD_H, PAD_W]，stack 后 [B,Tout,1,H,W] 与 P 输出对齐
    yt = pad_to(future_norm(win))[:, None]
    yv = pad_to(win["y_valid"])[:, None]
    return yt, yv


def train_pred(train_windows, comp_train, val_windows, comp_val, epochs,
               method, rate, device=cfg.DEVICE, use_cache=True):
    """训练 ConvLSTM predictor，带 best-checkpoint 磁盘缓存。

    用官方 val.npy（split_32/val.npy，30 样本）选 best epoch；
    缓存 key = pred_ckpt_{method}_r{rate}_e{epochs}.pth + .done 标记。
    """
    # [FIX P1-2] 统一改为 MAE 损失与 Ours 对齐，缓存名加 _mae 后缀避免误加载旧 MSE 权重
    ckpt_path = cfg.OUT_DIR / f"pred_ckpt_{method}_r{int(rate*100)}_e{epochs}_mae.pth"
    done_path = cfg.OUT_DIR / f"pred_ckpt_{method}_r{int(rate*100)}_e{epochs}_mae.done"
    p = nn_models.build_predictor().to(device)

    if use_cache and done_path.exists():
        print(f"  [convlstm] 加载缓存 predictor: {ckpt_path.name}")
        p.load_state_dict(torch.load(ckpt_path, map_location=device,
                                     weights_only=True))
        p.eval()
        return p
    if use_cache:
        print(f"  [convlstm] 缓存未命中：需要 {done_path.name}，"
              f"当前 --epochs={epochs}")
        siblings = sorted(cfg.OUT_DIR.glob(
            f"pred_ckpt_{method}_r{int(rate*100)}_e*.done"))
        if siblings:
            names = ", ".join(x.stem for x in siblings)
            print(f"  [convlstm] 同率已有缓存：{names}；"
                  "若需复用，请显式传对应的 --epochs")

    n = len(train_windows)
    print(f"  [convlstm] train={n}, val={len(val_windows)}")

    # 预生成 val 输入（只做一次）
    val_x = torch.tensor(np.stack([
        _predictor_input(val_windows[i], comp_val[i])
        for i in range(len(val_windows))
    ]), device=device).permute(0, 2, 1, 3, 4)
    val_y = torch.tensor(np.stack([_future(val_windows[i])[0]
                                   for i in range(len(val_windows))]),
                         device=device)
    val_v = torch.tensor(np.stack([_future(val_windows[i])[1]
                                   for i in range(len(val_windows))]),
                         device=device)

    opt = torch.optim.Adam(p.parameters(), lr=cfg.LR)
    best_val = float("inf")

    for ep in range(epochs):
        p.train()
        order = np.random.permutation(n)
        tot = 0.0
        cnt = 0
        for s in range(0, n, cfg.BATCH_SIZE):
            x_l, yt_l, yv_l = [], [], []
            for i in order[s:s + cfg.BATCH_SIZE]:
                x_l.append(_predictor_input(train_windows[i], comp_train[i]))
                yt, yv = _future(train_windows[i])
                yt_l.append(yt)
                yv_l.append(yv)
            x = torch.tensor(np.stack(x_l), device=device).permute(0, 2, 1, 3, 4)
            yt = torch.tensor(np.stack(yt_l), device=device)
            yv = torch.tensor(np.stack(yv_l), device=device)

            pred = p(x)
            # [FIX P1-2] 统一用 masked MAE 损失（与 train_joint.py 的 masked_prediction_loss 严格对齐）
            step_idx = [s - 1 for s in cfg.MULTI_STEP_PREDICTIONS
                        if s <= pred.shape[1]]
            loss = ((pred[:, step_idx] - yt[:, step_idx]).abs()
                    * yv[:, step_idx]).sum() / yv[:, step_idx].sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            cnt += 1

        # val
        p.eval()
        with torch.no_grad():
            # [FIX] 验证逐批前向：整批 val 一次性进 GPU 时，biconvlstm 的多时间步
            # 双向中间激活会到 GB 级，实测触发 5 GiB 分配请求而 OOM。切块后与训练同量级。
            vps = []
            for _s in range(0, val_x.shape[0], cfg.BATCH_SIZE):
                vps.append(p(val_x[_s:_s + cfg.BATCH_SIZE]))
            vp = torch.cat(vps, dim=0) if len(vps) > 1 else vps[0]
            step_idx = [s - 1 for s in cfg.MULTI_STEP_PREDICTIONS
                        if s <= vp.shape[1]]
            vloss = ((vp[:, step_idx] - val_y[:, step_idx]).abs()
                     * val_v[:, step_idx]).sum() / val_v[:, step_idx].sum().clamp_min(1.0)
            v = vloss.item()
        mark = ""
        if v < best_val:
            best_val = v
            torch.save(p.state_dict(), ckpt_path)
            mark = "  <- best, saved"
        print(f"  [convlstm] epoch {ep+1}/{epochs} "
              f"train={tot/max(1,cnt):.5f} val={v:.5f}{mark}")

    # load best
    p.load_state_dict(torch.load(ckpt_path, map_location=device,
                                 weights_only=True))
    p.eval()
    done_path.touch()
    print(f"  [convlstm] best val={best_val:.5f}, predictor 已缓存: {ckpt_path.name}")
    return p


@torch.no_grad()
def predict_pred(p, win, comp_v, device=cfg.DEVICE):
    x = torch.tensor(_predictor_input(win, comp_v)[None], device=device)
    x = x.permute(0, 2, 1, 3, 4)
    pred = p(x)[0, :, 0]
    return crop_to(pred).cpu().numpy()


def main():
    args = parse_args()
    cfg.set_seed()
    methods = [m.strip() for m in args.methods.split(",")]

    # predictor 训练口径：固定权重扫描时跟 ckpt_rate，默认跟 rate
    pred_rate = args.ckpt_rate if args.ckpt_rate is not None else args.rate

    test_windows = build_windows(args.split, args.rate, args.limit)
    # 未来帧原始 V（物理单位）与有效掩码：[N, Tout, H, W]
    yt_raw = np.stack([w["y"][..., 0] for w in test_windows])
    yv = np.stack([w["y_valid"] for w in test_windows])

    rows = []
    for method in methods:
        print(f"== 下游方法: {method} ==")
        # predictor 训练/验证数据按 pred_rate 口径（固定权重时复用主场景）
        comp_train = api.completed_v(
            method, "train", rate=pred_rate, epochs=args.epochs,
            limit=args.train_limit, train_limit=args.train_limit,
            ckpt_rate=pred_rate)
        comp_test = api.completed_v(
            method, args.split, rate=args.rate, epochs=args.epochs,
            limit=args.limit, train_limit=args.train_limit,
            ckpt_rate=args.ckpt_rate)
        train_windows = build_windows(
            "train", pred_rate,
            args.train_limit if args.train_limit is not None else args.limit)
        _val_lim = args.train_limit if args.train_limit is not None else args.limit
        val_windows = build_windows("val", pred_rate, _val_lim)
        comp_val = api.completed_v(
            method, "val", rate=pred_rate, epochs=args.epochs,
            limit=_val_lim, train_limit=args.train_limit,
            ckpt_rate=pred_rate)
        p = train_pred(train_windows, comp_train, val_windows, comp_val,
                       args.epochs, method, pred_rate,
                       use_cache=not args.no_cache)
        # 预测器训练完成后立即释放训练/验证大数组；否则下一方法开始时会同时
        # 保留上一方法的 train_windows 和新方法的补全数据，容易内存爆掉并无 traceback 退出。
        del comp_train, comp_val, train_windows, val_windows
        gc.collect()

        # 自回归预测未来 40 帧：[N, Tout, 85, 125]（归一化）
        pred = np.stack([
            predict_pred(p, w, comp_test[i])
            for i, w in enumerate(test_windows)])

        # 只对目标步长（9min/27min/1h/2h/4h/6h）各报一行
        for step_frame, step_h in zip(cfg.MULTI_STEP_PREDICTIONS,
                                      cfg.MULTI_STEP_HOURS):
            label = cfg.step_label(step_h=step_h)
            idx = step_frame - 1
            if idx >= pred.shape[1] or idx >= yt_raw.shape[1]:
                continue
            pred_step = pred[:, idx].reshape(-1, *pred.shape[-2:])
            yt_step = yt_raw[:, idx].reshape(-1, *yt_raw.shape[-2:])
            yv_step = yv[:, idx].reshape(-1, *yv.shape[-2:])
            pred_phys = inverse_v(pred_step)
            m = metrics.all_metrics(pred_phys, yt_step, yv_step)
            rows.append({
                "补全方法": DISPLAY.get(method, method),
                "下游预测器": "ConvLSTM",
                "预测步长": label,
                "遮挡率": args.rate,
                "MAE": round(m["MAE"], 4),
                "RMSE": round(m["RMSE"], 4),
                "MAPE(%)": round(m["MAPE(%)"], 4),
                "R2": round(m["R2"], 4),
                "W-HFF": round(m["W-HFF"], 4),
                "CC": round(m["CC"], 4),
            })
            print(f"   {label}  MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} "
                  f"MAPE={m['MAPE(%)']:.2f}% R2={m['R2']:.4f} "
                  f"W-HFF={m['W-HFF']:.4f} CC={m['CC']:.4f}")

        # 每个方法结束后释放显存/内存，避免下一方法重复叠加。
        del comp_test, p, pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = cfg.OUT_DIR / f"table4Y_downstream_{args.split}_{int(args.rate*100)}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
