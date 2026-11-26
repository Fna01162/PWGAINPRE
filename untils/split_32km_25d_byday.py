# -*- coding: utf-8 -*-
"""按天切分 25 天数据集（师兄口径：第1-20天训 / 21-22天验 / 23-25天测）。

输入：dataset/raw_days_25d/{日期}.npy（每天一个文件）
输出：dataset/split_32_25d_byday/{train,val,test}.npy

与 split_32_25d（按比例70/15/15）的区别：
  - 按观测日划分，避免同一天数据同时进训练和测试
  - 窗口长度 = INPUT_STEPS + PRED_STEPS = 36 + 36 = 72
"""
import os
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # untils/ 的上一级 = 项目根
RAW_DIR = ROOT / "dataset" / "raw_days_25d"
OUT_DIR = ROOT / "dataset" / "split_32_25d_byday"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 师兄口径：第1-20天训 / 21-22天验 / 23-25天测
TRAIN_DAYS = 20
VAL_DAYS = 2
TEST_DAYS = 3

def main():
    day_files = sorted(RAW_DIR.glob("*.npy"))
    assert len(day_files) == 25, f"期望 25 天，实际 {len(day_files)}"
    print(f"共 {len(day_files)} 天")

    train_arr, val_arr, test_arr = [], [], []
    for i, f in enumerate(day_files):
        arr = np.load(f)  # [T_day, H, W, C]
        day_name = f.stem.split("_")[0]  # 20230401_data_channals_9_3.4km -> 20230401
        if i < TRAIN_DAYS:
            train_arr.append(arr)
            tag = "train"
        elif i < TRAIN_DAYS + VAL_DAYS:
            val_arr.append(arr)
            tag = "val"
        else:
            test_arr.append(arr)
            tag = "test"
        print(f"  {day_name}: {arr.shape[0]} 帧 -> {tag}")

    train = np.concatenate(train_arr, axis=0)
    val = np.concatenate(val_arr, axis=0)
    test = np.concatenate(test_arr, axis=0)

    # 插入整帧 NaN 隔离带（每天之间 15 帧，避免跨天窗口）
    GAP = 15
    def insert_gap(arr_list):
        out = []
        for i, a in enumerate(arr_list):
            out.append(a)
            if i < len(arr_list) - 1:
                gap = np.full((GAP, *a.shape[1:]), np.nan, dtype=a.dtype)
                out.append(gap)
        return np.concatenate(out, axis=0)

    train = insert_gap(train_arr)
    val = insert_gap(val_arr)
    test = insert_gap(test_arr)

    np.save(OUT_DIR / "train.npy", train)
    np.save(OUT_DIR / "val.npy", val)
    np.save(OUT_DIR / "test.npy", test)

    print(f"\n切分完成：")
    print(f"  train: {train.shape} (含 {TRAIN_DAYS-1} 条隔离带)")
    print(f"  val:   {val.shape}")
    print(f"  test:  {test.shape}")
    print(f"  输出目录: {OUT_DIR}")

    # 估算窗口数（INPUT_STEPS=36 + PRED_STEPS=36）
    INPUT_STEPS, PRED_STEPS = 36, 36
    for name, arr in [("train", train), ("val", val), ("test", test)]:
        n_frames = arr.shape[0]
        # 剔除含 NaN 的窗口
        frame_nan = ~np.isfinite(arr).all(axis=(1, 2, 3))
        k = INPUT_STEPS
        cum = np.concatenate([[0], np.cumsum(frame_nan.astype(np.int64))])
        hist_nan = cum[k:] - cum[:-k]
        n_total = n_frames - INPUT_STEPS - PRED_STEPS + 1
        n_valid = int((hist_nan[:n_total] == 0).sum())
        print(f"  {name}: 总窗口 {n_total}, 有效窗口 {n_valid}")


if __name__ == "__main__":
    main()
