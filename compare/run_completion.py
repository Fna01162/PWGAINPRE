# -*- coding: utf-8 -*-
"""表 4-X：补全质量对比。

在固定扇区遮挡下，比较各方法补全区域的 MAE / RMSE / W-HFF / CC。
用法：
    python run_completion.py
    python run_completion.py --methods zero,linear,knn --limit 20
    python run_completion.py --rate 0.5 --epochs 30
"""
import argparse
import csv
import gc

import numpy as np
import torch

from common import cfg
from common.data import iter_windows, inverse_v
from common import metrics
from baselines import api


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="all")
    p.add_argument("--rate", type=float, default=cfg.MAIN_RATE)
    p.add_argument("--ckpt-rate", type=float, default=None,
                   help="加载的模型权重训练遮挡率（默认=--rate；缺失率扫描固定用 "
                        "主场景 0.3 权重评估各率时传 0.3）")
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--split", default="test")
    return p.parse_args()


def main():
    args = parse_args()
    cfg.set_seed()
    methods = api.ALL if args.methods == "all" else args.methods.split(",")

    # 只保留评估需要的 clean[...,0] 和 art，不保留完整窗口字典。
    truth_parts, art_parts = [], []
    for w in iter_windows(args.split, args.rate, args.limit):
        truth_parts.append(w["clean"][..., 0].copy())
        art_parts.append(w["art"].copy())
    truth = np.stack(truth_parts)
    art = np.stack(art_parts)
    del truth_parts, art_parts
    gc.collect()

    truth_flat = truth.reshape(-1, *truth.shape[-2:])
    art_flat = art.reshape(-1, *art.shape[-2:])
    truth_raw = inverse_v(truth_flat)

    rows = []
    for method in methods:
        method = method.strip()
        print(f"== 补全方法: {method} ==", flush=True)
        comp = api.completed_v(
            method, args.split, rate=args.rate,
            epochs=args.epochs, limit=args.limit,
            train_limit=args.train_limit, ckpt_rate=args.ckpt_rate)
        comp_flat = comp.reshape(-1, *comp.shape[-2:])
        comp_raw = inverse_v(comp_flat)
        m = metrics.all_metrics(comp_raw, truth_raw, art_flat)
        rows.append({
            "补全方法": method,
            "遮挡率": args.rate,
            "MAE": round(m["MAE"], 4),
            "RMSE": round(m["RMSE"], 4),
            "MAPE(%)": round(m["MAPE(%)"], 4),
            "R2": round(m["R2"], 4),
            "W-HFF": round(m["W-HFF"], 4),
            "CC": round(m["CC"], 4),
        })
        print(f"   MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} "
              f"MAPE={m['MAPE(%)']:.2f}% R2={m['R2']:.4f} "
              f"W-HFF={m['W-HFF']:.4f} CC={m['CC']:.4f}", flush=True)
        # 逐个方法释放，防止 numpy 数组与下一方法的补全/训练数组叠加。
        del comp, comp_flat, comp_raw
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = cfg.OUT_DIR / f"table4X_completion_{args.split}_{int(args.rate*100)}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
