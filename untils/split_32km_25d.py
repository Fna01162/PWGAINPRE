# -*- coding: utf-8 -*-
"""25 天（20230401~20230425）切分：70/15/15，隔离带按【真实断档】插。

与旧的 untils/split_32km.py 的差异（旧脚本保留不动，仍可复现 split_32）：
  1. 数据源改为 dataset/raw_days_25d，自动扫描该目录下全部日期文件
  2. 隔离带不再"每天之间都插"，只在真实设备停机处和 train/val/test 切分点插
  3. 切分比例 70/15/15（旧脚本是 60/20/20）

为什么按真实断档插而不是按日历插：
  这批 CSV 是按自然日切的，但底下观测链是 24 小时连续的。实测（scan 模式）跨天间隔
  只有 0.98~5.03 秒，等于一条射线，可视作无缝。每天之间插 11 帧会人为把连续时间轴
  切成 25 段。真正需要隔离的只有两处设备停机：
      20230402 尾 → 20230403 头   断 14.24 小时（04-02 18:40:05 → 04-03 08:54:21）
      20230410 尾 → 20230411 头   断 19.34 小时（04-10 17:24:44 → 04-11 12:44:58）
  其余 23 处跨天间隔≈0。

  另外 SlidingWindowDataset 不做 NaN 窗剔除（nan_to_num 直接把 NaN 填 0），所以每
  一格隔离带都会变成"全 0 假帧"混进训练。按日历插 24 处 = 264 帧假帧，按真实断档
  插 2 处 = 22 帧，前者污染面积是后者的 12 倍。

隔离带长度必须 ≥ 滑窗总长，否则隔离带挡不住：窗口会同时包含断档前和断档后的真实
数据，中间那段被 nan_to_num 填成 0，模型会把它当成"隔 8.9 分钟的真实序列"来学。
滑窗总长 = input_steps(10) + actual_pred_steps，而 train_joint.py:194 里
actual_pred_steps = max(cfg.multi_step_predictions) = max([1,3,5]) = 5，
所以真实滑窗是 15 帧，不是 config 里写的 pred_steps=1。
（旧版 GAP=11 是按 pred_steps=1 定的，每处断档会有 3 个窗口跨过断档，本次修正。）
npy 里不含时间戳，所以断档位置只能按日期硬编码（来源：data_create_csvToNpy_batch.py scan）。
"""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset" / "raw_days_25d"
OUT_DIR = ROOT / "dataset" / "split_32_25d"

# 隔离带宽度必须 ≥ 真实滑窗长度，否则断档两侧会被同一个窗口连起来（静默泄漏）。
# 真实滑窗 = input_steps(10) + max(multi_step_predictions) = 10 + 40 = 50
# （multi_step_predictions = [1, 3, 7, 13, 27, 40]，后四档对应 1h/2h/4h/6h @ 9 分钟/帧）。
# 改多步预测后必须同步这里，否则断档两侧的训练窗口会静默混在一起。
INPUT_STEPS = 10       # 与 config.py 的 input_steps 对齐
PRED_STEPS = 40        # = max(config.multi_step_predictions)
WINDOW = INPUT_STEPS + PRED_STEPS   # 真实滑窗 50 帧
GAP_FRAMES = WINDOW    # 用同一常量保证隔离带与滑窗永远一致
TARGET_H = 85          # 3.4km 的 90 门裁到 85 门 → 3.2km
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# 这些日期文件的结尾之后存在真实设备停机；其余跨天是无缝的，不插隔离带
BREAK_AFTER_DATES = {"20230402", "20230410"}


def main():
    if not DATA_DIR.is_dir():
        print(f"[错误] 找不到 {DATA_DIR}")
        return 1

    files = sorted(DATA_DIR.glob("*_data_channals_9_3.4km.npy"))
    if not files:
        print(f"[错误] {DATA_DIR} 下没有 *_data_channals_9_3.4km.npy")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"源目录: {DATA_DIR}")
    print(f"输出目录: {OUT_DIR}")
    print(f"切分: {TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {1 - TRAIN_RATIO - VAL_RATIO:.0%}   "
          f"隔离带 {GAP_FRAMES} 帧")
    print("=" * 78)

    parts, seg_reports = [], []
    for i, f in enumerate(files):
        date = f.name.split("_")[0]
        day = np.load(f)
        if day.shape[1] > TARGET_H:
            day = day[:, :TARGET_H, :, :]

        needs_gap = date in BREAK_AFTER_DATES and i < len(files) - 1
        parts.append(day)
        if needs_gap:
            gap = np.full((GAP_FRAMES,) + day.shape[1:], np.nan, dtype=np.float32)
            parts.append(gap)
        seg_reports.append((date, day.shape[0], needs_gap))

    full = np.concatenate(parts, axis=0)
    total = len(full)
    is_gap = ~np.isfinite(full).any(axis=(1, 2, 3))   # 整帧全 NaN = 隔离带

    def next_ok(i):
        """从 i 往后找第一个非隔离带帧"""
        while i < total and is_gap[i]:
            i += 1
        return i

    def prev_ok(i):
        """从 i 往前找第一个非隔离带帧（返回的 i 作为右开区间端点）"""
        while i > 0 and is_gap[i - 1]:
            i -= 1
        return i

    # ---- 切分（val/test 起点各跳过 GAP_FRAMES 挡泄漏）----
    # 真断档的隔离带不一定落在哪一段里，切点若正好压在隔离带上就挪出去，
    # 否则 val/test 里会混进全 NaN 假帧（评估指标会被拉偏）。
    train_end = int(total * TRAIN_RATIO)
    val_end = prev_ok(int(total * (TRAIN_RATIO + VAL_RATIO)))
    val_start = next_ok(train_end + GAP_FRAMES)
    test_start = next_ok(val_end + GAP_FRAMES)
    if val_start > val_end:
        val_start = val_end

    train = full[:train_end]
    val = full[val_start: val_end]
    test = full[test_start:]

    print()
    print(f"{'日期':<10} {'帧数':>7} {'其后隔离带':>12}")
    for date, n, g in seg_reports:
        print(f"{date:<10} {n:>7} {'11 帧(真断档)' if g else '无(无缝)'}")

    n_gap_all = sum(GAP_FRAMES for _, _, g in seg_reports if g)
    print(f"\n合并总帧数（含真断档隔离带 {n_gap_all} 帧）: {total}")
    print(f"隔离带帧占比: {n_gap_all / total * 100:.2f}%")

    for name, arr in (("train", train), ("val", val), ("test", test)):
        n_nan_frame = int(np.sum(~np.isfinite(arr).any(axis=(1, 2, 3))))
        n_win = arr.shape[0] - WINDOW + 1
        print(f"{name.upper():<6} shape={arr.shape}  整帧NaN={n_nan_frame}  "
              f"滑窗({INPUT_STEPS}+{PRED_STEPS})={max(0, n_win)}")

    # ---- 校验 ----
    ok = True
    for name, arr in (("val", val), ("test", test)):
        n = int(np.sum(~np.isfinite(arr).any(axis=(1, 2, 3))))
        if n:
            print(f"[警告] {name} 里仍有 {n} 帧隔离带，评估指标会被拉偏")
            ok = False

    np.save(OUT_DIR / "train.npy", train)
    np.save(OUT_DIR / "val.npy", val)
    np.save(OUT_DIR / "test.npy", test)

    print(f"\n已保存到 {OUT_DIR}")
    print(f"  train.npy  {train.shape}")
    print(f"  val.npy    {val.shape}")
    print(f"  test.npy   {test.shape}")
    print("\n注意: train 段内仍含真断档隔离带（全 NaN），"
          "SlidingWindowDataset 会把它们 nan_to_num 填 0 参与训练。")
    print("      若要彻底剔除这些窗口，需在 untils/data.py 的 SlidingWindowDataset 里加过滤。")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
