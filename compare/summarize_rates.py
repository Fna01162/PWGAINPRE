# -*- coding: utf-8 -*-
"""缺失率扫描最终汇总：把 10%/30%/50% 三档的 表4-X(补全) / 表4-Y(预测)
结果合并成一个 CSV（宽表，与 对比实验.xlsx 的「缺失率」sheet 同构）。

用法：
    python summarize_rates.py            # 读取 outputs 下全部三档 CSV 汇总
依赖文件（缺失的率留空并打印提示）：
    outputs/table4X_completion_test_{10,30,50}.csv
    outputs/table4Y_downstream_test_{10,30,50}.csv
输出：
    outputs/table4_rates_summary.csv
"""
import csv
from pathlib import Path

from common import cfg

RATES = [0.10, 0.30, 0.50]
OUT_DIR = cfg.OUT_DIR

# 补全（表4-X）方法展示顺序：与 baselines.api.ALL 一致，Ours 追加
X_METHODS = ["zero", "linear", "knn", "brits", "saits", "hess",
             "biconvlstm", "cgan", "dsaunet", "gain", "Ours (联合训练)"]

# 预测（表4-Y）方法展示顺序：与 run_downstream.DEFAULT_METHODS 显示名一致，Ours 追加
Y_METHODS = ["zero", "linear", "gain", "saits", "hess", "biconvlstm",
             "CGAN (U-Net++, TGRS'23)", "DSA-UNet (RS'23)",
             "Ours (联合训练)"]

METRIC_COLS = ["MAE", "RMSE", "MAPE(%)", "R2", "W-HFF", "CC"]

HEADER = ["方法"]
for c in METRIC_COLS:
    HEADER += [f"{int(r*100)}% {c}" for r in RATES]


def load_table(prefix, split="test"):
    """读三档 CSV -> {方法: {rate: {指标:..}}}，缺失文件留空。"""
    data = {}
    missing = []
    for r in RATES:
        p = OUT_DIR / f"{prefix}_{split}_{int(r*100)}.csv"
        if not p.exists():
            missing.append(p.name)
            continue
        with open(p, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                method = row["补全方法"].strip()
                data.setdefault(method, {})[r] = {
                    c: row.get(c, "") for c in METRIC_COLS
                }
    if missing:
        print(f"[提示] 缺失文件（对应率留空）：{', '.join(missing)}")
    return data


def write_block(writer, title, methods, data):
    writer.writerow([title])
    writer.writerow(HEADER)
    for m in methods:
        row = [m]
        for c in METRIC_COLS:
            for r in RATES:
                rec = data.get(m, {}).get(r, {})
                row.append(rec.get(c, ""))
        writer.writerow(row)


def main():
    x = load_table("table4X_completion")
    y = load_table("table4Y_downstream")

    out = OUT_DIR / "table4_rates_summary.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        write_block(w, "补全（表4-X）", X_METHODS, x)
        w.writerow([])
        write_block(w, "预测（表4-Y）", Y_METHODS, y)
    print(f"已保存汇总：{out}")


if __name__ == "__main__":
    main()
