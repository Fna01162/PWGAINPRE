# -*- coding: utf-8 -*-
"""汇总参数敏感性分析结果，生成论文表 13（参数敏感性分析）。

从 run_sensitivity.py 产出的 outputs_single_v/<task>/test_D.npy 中读取：
  completion_mae / completion_rmse  → 补全 MAE / RMSE（归一化域人工缺失区）
  step{--step}.mae / .rmse          → 预测 MAE / RMSE（归一化域）

用法（项目根）：
    python sensitivity_experiment/summarize_sensitivity.py --dataset 25d
    python sensitivity_experiment/summarize_sensitivity.py --step 1 --out table13.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sensitivity import (  # noqa: E402
    CHAIN, GRID_SPACE, PARAMS, build_env, build_grid_env,
    output_dir, resolve_gain_pretrain,
)

ROOT = Path(__file__).resolve().parents[1]


def load_results(env):
    p = output_dir(env) / f"test_{CHAIN}.npy"
    if not p.exists():
        return None
    return np.load(p, allow_pickle=True).item()


def fmt(v, nd=6):
    if v is None:
        return "NA"
    return f"{v:.{nd}f}"


def step_keys(res):
    """返回结果里出现的预测步长（升序）。"""
    ks = [int(k[4:]) for k in res if k.startswith("step") and k[4:].isdigit()]
    return sorted(ks)


def run_grid(args, gain):
    import itertools

    keys = list(GRID_SPACE)
    combos = [dict(zip(keys, c))
              for c in itertools.product(*[GRID_SPACE[k]["values"] for k in keys])]
    pred_step = args.step

    md = ["# 三参组合寻优（小波高频 × 重建权重 × λ_pred）\n"]
    header = (
        "| λ_pred | 重建权重 | 小波高频 | 补全 MAE | 补全 RMSE | "
        f"预测 MAE(step{pred_step}) | 预测 RMSE | 预测 R² | 预测 W-HFF | 平均步长 MAE |"
    )
    sep = "|--------|---------|---------|---------|----------|----------|---------|---------|-----------|---------|"
    md += [header, sep]

    rows = []
    for combo_map in combos:
        env = build_grid_env(combo_map, args.dataset, gain)
        res = load_results(env)
        c_mae = c_rmse = p_mae = p_rmse = p_r2 = p_whff = avg_mae = None
        if res is not None:
            c_mae = res.get("completion_mae_phys", res.get("completion_mae"))
            c_rmse = res.get("completion_rmse_phys", res.get("completion_rmse"))
            sk = f"step{pred_step}"
            if sk in res:
                p_mae = res[sk].get("mae_phys", res[sk].get("mae"))
                p_rmse = res[sk].get("rmse_phys", res[sk].get("rmse"))
                p_r2 = res[sk].get("r2")
                p_whff = res[sk].get("whff_phys", res[sk].get("whff"))
            maes = [res[f"step{s}"].get("mae_phys", res[f"step{s}"]["mae"]) for s in step_keys(res)
                    if isinstance(res.get(f"step{s}"), dict)
                    and res[f"step{s}"].get("mae") is not None]
            if maes:
                avg_mae = sum(maes) / len(maes)
        rows.append({
            "lp": combo_map["lambda_pred"], "rw": combo_map["joint_recon_weight"],
            "wv": combo_map["joint_wavelet_weight"], "c_mae": c_mae,
            "c_rmse": c_rmse, "p_mae": p_mae, "p_rmse": p_rmse,
            "p_r2": p_r2, "p_whff": p_whff, "avg_mae": avg_mae,
        })

    # 按指定步长预测 MAE 升序（缺失结果排末尾）
    def _sort_key(r, field):
        v = r[field]
        return (v is None, v if v is not None else float("inf"))

    rows_sorted = sorted(rows, key=lambda r: _sort_key(r, "p_mae"))
    for r in rows_sorted:
        md.append(
            f"| {r['lp']} | {r['rw']} | {r['wv']} | {fmt(r['c_mae'])} | "
            f"{fmt(r['c_rmse'])} | {fmt(r['p_mae'])} | {fmt(r['p_rmse'])} | "
            f"{fmt(r['p_r2'])} | {fmt(r['p_whff'])} | {fmt(r['avg_mae'])} |"
        )

    text = "\n".join(md)
    print("\n" + text)

    # 最优组合：优先 step MAE，再综合平均步长 MAE
    best_p = min((r for r in rows if r["p_mae"] is not None),
                 key=lambda r: r["p_mae"], default=None)
    best_avg = min((r for r in rows if r["avg_mae"] is not None),
                   key=lambda r: r["avg_mae"], default=None)
    print("\n>>> 最优组合（按 step%d 预测 MAE）：" % pred_step)
    if best_p:
        print(f"    λ_pred={best_p['lp']}  重建权重={best_p['rw']}  小波高频={best_p['wv']}  "
              f"→ 补全MAE={fmt(best_p['c_mae'])}  预测MAE={fmt(best_p['p_mae'])}  "
              f"平均步长MAE={fmt(best_p['avg_mae'])}")
    print(">>> 最优组合（按多步平均 MAE，更贴合多步预测鲁棒性）：")
    if best_avg:
        print(f"    λ_pred={best_avg['lp']}  重建权重={best_avg['rw']}  小波高频={best_avg['wv']}  "
              f"→ 补全MAE={fmt(best_avg['c_mae'])}  平均步长MAE={fmt(best_avg['avg_mae'])}  "
              f"step{pred_step}MAE={fmt(best_avg['p_mae'])}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda_pred", "joint_recon_weight", "joint_wavelet_weight",
                    "补全MAE", "补全RMSE", f"预测MAE(step{pred_step})",
                    f"预测RMSE(step{pred_step})", f"预测R2(step{pred_step})",
                    f"预测W-HFF(step{pred_step})", "平均步长MAE"])
        for r in rows_sorted:
            w.writerow([r["lp"], r["rw"], r["wv"], r["c_mae"], r["c_rmse"],
                        r["p_mae"], r["p_rmse"], r["p_r2"], r["p_whff"], r["avg_mae"]])
    print(f"\n已写入 CSV：{out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="汇总参数敏感性分析（表 13）+ 三参组合寻优")
    parser.add_argument("--dataset", choices=["25d", "3d"], default="25d")
    parser.add_argument("--mode", choices=["single", "grid"], default="single",
                        help="single=单因素（表13）；grid=三参组合寻优")
    parser.add_argument("--step", type=int, default=1,
                        help="预测误差取哪个步长（默认 1 = 9min）")
    parser.add_argument("--out", default="sensitivity_experiment/table13_sensitivity.csv")
    args = parser.parse_args()

    gain = resolve_gain_pretrain(args.dataset)

    if args.mode == "grid":
        print(f"[summary:grid] dataset={args.dataset} | pred_step={args.step} | gain={gain.name}")
        run_grid(args, gain)
        return

    pred_step = args.step

    md_lines = ["# 表 13　参数敏感性分析\n"]
    csv_rows = []
    print(f"[summary] dataset={args.dataset} | pred_step={pred_step} | gain={gain.name}")

    for param_key, spec in PARAMS.items():
        label = spec["label"]
        md_lines.append(f"\n## {label}\n")
        md_lines.append("| 取值 | 补全 MAE | 补全 RMSE | 预测 MAE | 预测 RMSE | 预测 R² | 预测 W-HFF |")
        md_lines.append("|------|---------|----------|---------|----------|---------|-----------|")

        rows = []
        for value in spec["values"]:
            env = build_env(param_key, value, args.dataset, gain)
            res = load_results(env)
            c_mae = c_rmse = p_mae = p_rmse = p_r2 = p_whff = None
            if res is not None:
                # [FIX P1-3 & Part3] 优先取物理单位(m/s)，并补全导出 R² 与 W-HFF
                c_mae = res.get("completion_mae_phys", res.get("completion_mae"))
                c_rmse = res.get("completion_rmse_phys", res.get("completion_rmse"))
                step_key = f"step{pred_step}"
                if step_key in res:
                    p_mae = res[step_key].get("mae_phys", res[step_key]["mae"])
                    p_rmse = res[step_key].get("rmse_phys", res[step_key]["rmse"])
                    p_r2 = res[step_key].get("r2")
                    p_whff = res[step_key].get("whff_phys", res[step_key].get("whff"))
            rows.append((value, c_mae, c_rmse, p_mae, p_rmse, p_r2, p_whff))
            csv_rows.append([label, value, c_mae, c_rmse, p_mae, p_rmse, p_r2, p_whff])
            md_lines.append(
                f"| {value} | {fmt(c_mae)} | {fmt(c_rmse)} | {fmt(p_mae)} | "
                f"{fmt(p_rmse)} | {fmt(p_r2)} | {fmt(p_whff)} |"
            )

        best_pred = min(
            (r for r in rows if r[3] is not None), key=lambda r: r[3], default=None
        )
        if best_pred is not None:
            md_lines.append(
                f"\n> 默认值 **{spec['default']}**；预测 MAE 最优取值 **{best_pred[0]}**"
                f"（{fmt(best_pred[3])}）。\n"
            )

    text = "\n".join(md_lines)
    print("\n" + text)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["参数", "取值", "补全MAE", "补全RMSE",
                         f"预测MAE(step{pred_step})", f"预测RMSE(step{pred_step})",
                         f"预测R2(step{pred_step})", f"预测W-HFF(step{pred_step})"])
        writer.writerows(csv_rows)
    print(f"\n已写入 CSV：{out_path}")


if __name__ == "__main__":
    main()