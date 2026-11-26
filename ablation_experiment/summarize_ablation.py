# -*- coding: utf-8 -*-
"""汇总四项消融的 test_<chain>.npy，生成 CSV 与 Markdown 表。"""
import argparse
import csv
from pathlib import Path

import numpy as np

from run_ablation import VARIANTS, joint_dir

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ablation_experiment" / "outputs"


def load_results(dataset, variant):
    chain = VARIANTS[variant]["chain"]
    path = joint_dir(dataset, VARIANTS[variant]["tag"], chain, variant != "woWavelet") / f"test_{chain}.npy"
    if not path.exists():
        return None
    obj = np.load(path, allow_pickle=True)
    if obj.ndim == 0:
        obj = obj.item()
    return obj if isinstance(obj, dict) else dict(obj)


def steps_of(results):
    return sorted(int(k[4:]) for k in results if str(k).startswith("step"))


def fmt(value, digits=4):
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["25d", "era5"], default="25d")
    args = parser.parse_args()

    results = {}
    for variant in VARIANTS:
        results[variant] = load_results(args.dataset, variant)
    if results.get("full") is None:
        raise FileNotFoundError("未找到 Full 的测试结果，无法生成消融汇总。请先完成 Full 的 eval。")

    available_steps = steps_of(results["full"])
    full = results["full"]
    completion = {}
    for variant in VARIANTS:
        r = results[variant]
        completion[variant] = None if r is None else r.get("completion_mae")

    OUT.mkdir(parents=True, exist_ok=True)
    comp_csv = OUT / f"ablation_{args.dataset}_completion.csv"
    pred_csv = OUT / f"ablation_{args.dataset}_prediction.csv"

    with open(comp_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "label", "completion_mae", "delta_vs_full"])
        for variant in VARIANTS:
            r = results[variant]
            val = completion[variant]
            delta = None
            if val is not None and completion["full"] is not None:
                delta = float(val) - float(completion["full"])
            writer.writerow([
                variant, VARIANTS[variant]["label"], "" if val is None else f"{float(val):.6f}",
                "" if delta is None else f"{delta:+.6f}",
            ])

    with open(pred_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "label", "step", "mae", "rmse", "corr", "whff", "delta_mae_vs_full"])
        for variant in VARIANTS:
            r = results[variant]
            if r is None:
                continue
            for step in available_steps:
                key = f"step{step}"
                if key not in r:
                    continue
                cur = r[key]
                base = full.get(key, {})
                delta = float(cur["mae"]) - float(base["mae"]) if base else None
                writer.writerow([
                    variant, VARIANTS[variant]["label"], step,
                    f"{float(cur['mae']):.6f}", f"{float(cur['rmse']):.6f}",
                    f"{float(cur['corr']):.6f}", f"{float(cur['whff']):.6f}",
                    "" if delta is None else f"{delta:+.6f}",
                ])

    md = OUT / f"ablation_{args.dataset}.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# PWGAIN 消融实验（{args.dataset}）\n\n")
        f.write("## 补全 MAE（归一化域）\n\n")
        f.write("| Variant | Completion MAE | Δ vs Full |\n|---|---:|---:|\n")
        for variant in VARIANTS:
            delta = None
            if completion[variant] is not None and completion["full"] is not None:
                delta = float(completion[variant]) - float(completion["full"])
            f.write(f"| {VARIANTS[variant]['label']} | {fmt(completion[variant])} | "
                    f"{'—' if delta is None else f'{delta:+.4f}'} |\n")

        f.write("\n## 预测 MAE\n\n")
        header = "| Variant | " + " | ".join([f"step{s}" for s in available_steps]) + " |\n"
        f.write(header)
        f.write("|---|" + "---:|" * len(available_steps) + "\n")
        for variant in VARIANTS:
            r = results[variant]
            vals = []
            for step in available_steps:
                v = r.get(f"step{step}", {}).get("mae") if r else None
                vals.append(fmt(v))
            f.write(f"| {VARIANTS[variant]['label']} | " + " | ".join(vals) + " |\n")

        f.write("\n## W-HFF\n\n")
        f.write(header)
        f.write("|---|" + "---:|" * len(available_steps) + "\n")
        for variant in VARIANTS:
            r = results[variant]
            vals = []
            for step in available_steps:
                v = r.get(f"step{step}", {}).get("whff") if r else None
                vals.append(fmt(v))
            f.write(f"| {VARIANTS[variant]['label']} | " + " | ".join(vals) + " |\n")

        missing = [VARIANTS[v]["label"] for v in VARIANTS if results[v] is None]
        if missing:
            f.write(f"\n> 尚未完成评估：{', '.join(missing)}\n")

    print(f"已生成：\n  {comp_csv}\n  {pred_csv}\n  {md}")


if __name__ == "__main__":
    main()
