# -*- coding: utf-8 -*-
"""汇总四项消融的 test_<chain>.npy，生成 CSV 与 Markdown 表。"""
import argparse
import csv
from pathlib import Path

import numpy as np

from run_ablation import BASE_ENV, VARIANTS, joint_dir

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ablation_experiment" / "outputs"


def load_results(dataset, variant, lambda_pred=0.1, recon_weight=10.0, wave_weight=0.1):
    chain = VARIANTS[variant]["chain"]
    use_wave = (VARIANTS[variant]["env"].get("PWGAIN_JOINT_WAVE", str(wave_weight)) != "0"
                and float(wave_weight) > 0)
    path = joint_dir(dataset, VARIANTS[variant]["tag"], chain, use_wave,
                     lambda_pred=lambda_pred, recon_weight=recon_weight,
                     wave_weight=wave_weight) / f"test_{chain}.npy"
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
    parser.add_argument("--lambda-pred", type=float, default=0.1)
    parser.add_argument("--recon-weight", type=float, default=10.0)
    parser.add_argument("--wave-weight", type=float, default=0.1)
    args = parser.parse_args()

    results = {}
    for variant in VARIANTS:
        results[variant] = load_results(
            args.dataset, variant,
            lambda_pred=args.lambda_pred,
            recon_weight=args.recon_weight,
            wave_weight=args.wave_weight,
        )
    if results.get("full") is None:
        raise FileNotFoundError("未找到 Full 的测试结果，无法生成消融汇总。请先完成 Full 的 eval。")

    available_steps = steps_of(results["full"])
    full = results["full"]
    completion = {}
    for variant in VARIANTS:
        r = results[variant]
        # [FIX P1-3] 优先取物理单位(m/s)补全 MAE，兼容旧版仅含归一化指标的 .npy
        completion[variant] = None if r is None else r.get("completion_mae_phys", r.get("completion_mae"))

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
        # [FIX P1-3] 输出物理单位(m/s) MAE/RMSE/R²/W-HFF，直接对齐论文表 10 与雷达图
        writer.writerow(["variant", "label", "step", "mae_phys", "rmse_phys", "r2", "whff_phys", "corr", "delta_mae_vs_full"])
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
                c_mae = float(cur.get("mae_phys", cur["mae"]))
                c_rmse = float(cur.get("rmse_phys", cur["rmse"]))
                c_r2 = cur.get("r2")
                c_whff = float(cur.get("whff_phys", cur["whff"]))
                b_mae = float(base.get("mae_phys", base["mae"])) if base else None
                delta = (c_mae - b_mae) if b_mae is not None else None
                writer.writerow([
                    variant, VARIANTS[variant]["label"], step,
                    f"{c_mae:.6f}", f"{c_rmse:.6f}",
                    "" if c_r2 is None else f"{float(c_r2):.6f}",
                    f"{c_whff:.6f}", f"{float(cur['corr']):.6f}",
                    "" if delta is None else f"{delta:+.6f}",
                ])

    md = OUT / f"ablation_{args.dataset}.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# PWGAIN 消融实验（{args.dataset}）\n\n")
        f.write("## 补全 MAE（物理单位 m/s）\n\n")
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
                sdict = r.get(f"step{step}", {}) if r else {}
                v = sdict.get("mae_phys", sdict.get("mae"))
                vals.append(fmt(v))
            f.write(f"| {VARIANTS[variant]['label']} | " + " | ".join(vals) + " |\n")

        f.write("\n## W-HFF\n\n")
        f.write(header)
        f.write("|---|" + "---:|" * len(available_steps) + "\n")
        for variant in VARIANTS:
            r = results[variant]
            vals = []
            for step in available_steps:
                sdict = r.get(f"step{step}", {}) if r else {}
                v = sdict.get("whff_phys", sdict.get("whff"))
                vals.append(fmt(v))
            f.write(f"| {VARIANTS[variant]['label']} | " + " | ".join(vals) + " |\n")

        missing = [VARIANTS[v]["label"] for v in VARIANTS if results[v] is None]
        if missing:
            f.write(f"\n> 尚未完成评估：{', '.join(missing)}\n")

    print(f"已生成：\n  {comp_csv}\n  {pred_csv}\n  {md}")


if __name__ == "__main__":
    main()
