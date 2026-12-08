# -*- coding: utf-8 -*-
"""敏感性分析完整性自查：逐组打印 joint / eval 是否已完成。

用法（项目根目录）：
    python sensitivity_experiment/check_sensitivity_status.py --dataset 25d
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sensitivity_experiment.run_sensitivity import (  # noqa: E402
    CHAIN, PARAMS, build_env, output_dir, resolve_gain_pretrain,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["25d", "3d"], default="25d")
    args = ap.parse_args()

    gain = resolve_gain_pretrain(args.dataset)
    print(f"[check] dataset={args.dataset} | gain={gain.name}\n")

    header = f"{'param':22s} {'value':26s} {'joint':>7s} {'eval':>7s}  dir"
    print(header)
    print("-" * len(header))

    missing = []
    for pk, spec in PARAMS.items():
        for v in spec["values"]:
            env = build_env(pk, v, args.dataset, gain)
            out = output_dir(env)
            joint_ok = ((out / "joint_best.pth").exists()
                        or (out / "joint_last.pth").exists())
            eval_ok = (out / f"test_{CHAIN}.npy").exists()
            print(f"{pk:22s} {v:26s} {str(joint_ok):>7s} {str(eval_ok):>7s}  {out.name}")
            if not eval_ok:
                missing.append((pk, v, str(out)))

    print()
    if missing:
        print(f"[!] 未完成 {len(missing)} 组（eval 缺失，需要补跑）：")
        for pk, v, path in missing:
            print(f"    - {pk}={v}  -> {path}")
    else:
        print("[√] 全部组均已完成 joint + eval，可直接汇总。")


if __name__ == "__main__":
    main()