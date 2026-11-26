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

# 旧版 D 链入表用了简写 "Ours"，汇总时统一映射到规范展示名，避免整行丢失。
METHOD_ALIASES = {"Ours": "Ours (联合训练)"}

# 表4-Y 是多步预测表；必须按预测步长分块，不能只留最后一行的 5h。
Y_STEPS = ["9min", "36min", "1h", "2h", "3h", "5h"]

HEADER = ["方法"]
for c in METRIC_COLS:
    HEADER += [f"{int(r*100)}% {c}" for r in RATES]


def load_table(prefix, split="test", by_step=False):
    """读三档 CSV -> {方法: {rate: {指标:..}}}，缺失文件留空。

    by_step=True 时 key 为 (方法, 预测步长)，供多步表4-Y使用。
    """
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
                method = METHOD_ALIASES.get(method, method)
                key = (method, row.get("预测步长", "")) if by_step else method
                data.setdefault(key, {})[r] = {
                    c: row.get(c, "") for c in METRIC_COLS
                }
    if missing:
        print(f"[提示] 缺失文件（对应率留空）：{', '.join(missing)}")
    return data


def write_block(writer, title, methods, data, step=None):
    writer.writerow([title])
    writer.writerow(HEADER)
    for m in methods:
        row = [m]
        key = (m, step) if step is not None else m
        for c in METRIC_COLS:
            for r in RATES:
                rec = data.get(key, {}).get(r, {})
                row.append(rec.get(c, ""))
        writer.writerow(row)


def main():
    x = load_table("table4X_completion")
    y = load_table("table4Y_downstream", by_step=True)

    out = OUT_DIR / "table4_rates_summary.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        write_block(w, "补全（表4-X）", X_METHODS, x)
        for step in Y_STEPS:
            w.writerow([])
            write_block(w, f"预测（表4-Y） {step}", Y_METHODS, y, step=step)
    print(f"已保存汇总：{out}")


if __name__ == "__main__":
    main()
