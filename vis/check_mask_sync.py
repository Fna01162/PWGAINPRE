# -*- coding: utf-8 -*-
"""核对基线补全与我们的人工掩码是否同源（同一套 mask 生成器）。

背景：vis/data/compare_test30.npy 是"基线补全快照"，mask_test30.npy 是"我们的
结构楔"。若两者由不同版本的 mask 生成器产出（例如 11-03 的旧版 window_structural
vs 11-05 的 V2d 校准版），则在 mask∩valid 上逐像素比较会得出荒谬结论：基线只在
一小块区域真正改写过，其余像素还是真值，MAE 被白送。

判定原理：基线补全场 = 观测场 + 在自己挖的孔里写入预测值，因此
    |comp - observed| > TOL 的像素 ≈ 基线自己的孔。
把该集合与我们 mask∩valid 求交，覆盖率应接近 100%。

用法（base 环境即可，不需要 pyorch/pyart）：
    python vis/check_mask_sync.py
    python vis/check_mask_sync.py --rate 0.1 --tol 1e-6

输出：每个方法的"孔占 valid 比例 / 与我们 mask 的覆盖率"，以及一行 PASS/FAIL。
退出码：全部 PASS 为 0，否则 1（便于脚本串联）。
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "vis", "data")


def load(name):
    p = os.path.join(DATA_DIR, name)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.30)
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="判定“基线改写过的像素”的阈值（m/s），float32 换算噪声量级")
    ap.add_argument("--ok", type=float, default=0.95,
                    help="覆盖率低于此值判为不同源")
    args = ap.parse_args()

    tag = f"test{int(round(args.rate * 100))}"
    trim = lambda p: p[:-4] if p.endswith(".npy") else p
    mask = load(f"mask_{tag}.npy") > 0.5
    valid = load(f"valid_{tag}.npy") > 0.5
    obs = load(f"observed_{tag}.npy")
    comp = load(f"compare_{tag}.npy")
    with open(os.path.join(DATA_DIR, "compare_methods.json"), encoding="utf-8") as f:
        methods = json.load(f)

    reg = mask & valid
    if reg.sum() == 0:
        print("[FAIL] mask∩valid 为空，检查掩码是否属于该缺失率")
        return 1

    print(f"mask∩valid 占 valid 的 {100 * reg[valid].mean():.2f}%"
          f"（{int(reg.sum())} 个像素）")
    print()
    print("%-12s %10s %12s %10s" % ("method", "孔/valid", "覆盖我们孔", "判定"))

    fails = []
    for i, m in enumerate(methods):
        f = comp[i]
        filled = valid & (np.abs(f - obs) > args.tol) & np.isfinite(f)
        cov = float((filled & reg).sum()) / max(int(reg.sum()), 1)
        ratio = float(filled[valid].sum()) / max(int(valid.sum()), 1)
        verdict = "PASS" if cov >= args.ok else "FAIL"
        if cov < args.ok:
            fails.append(m)
        print("%-12s %9.2f%% %11.2f%% %10s" % (m, 100 * ratio, 100 * cov, verdict))

    print()
    if fails:
        print(f"[FAIL] {len(fails)}/{len(methods)} 个基线的挖孔与我们 mask 不同源："
              f"{', '.join(fails)}")
        print("       说明这批 completed_*.npy 是用另一版 mask 生成器跑的，"
              "必须用当前代码（compare/common/cfg.py 的 MASK_TYPE='structural'）重跑基线，")
        print("       再 python vis/export_data.py 重导，才能做逐像素指标和并排图。")
        return 1
    print("[PASS] 全部基线与我们 mask 同源，可以对 compare_test30 做逐像素指标和并排图。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
