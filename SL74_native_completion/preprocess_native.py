# -*- coding: utf-8 -*-
"""把 PIANO SL74 PPI NetCDF 转成原项目兼容的 167×60×9 数据。

距离和方位保持原生；仅将缺失的 SW/Skew 置0以保持原训练输入契约。
输出通道：V, CNR, SW, Skew, Range, sin_az, cos_az, obs_mask, rel_mask。
"""
import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np

ROOT = Path(__file__).resolve().parent
N_GATES, N_RAYS, N_CHANNELS = 167, 60, 9
CHANNELS = ("V", "CNR", "SW", "Skew", "Range", "sin_az", "cos_az", "obs_mask", "rel_mask")


def _values(variable):
    return np.ma.filled(variable[:], np.nan).astype(np.float64)


def _scan_segments(azimuth, number_waypoint):
    """优先用 waypoints 元数据去除文件开头的3条驻留射线。"""
    n = len(azimuth)
    if number_waypoint > 0 and n >= 3 and (n - 3) % number_waypoint == 0:
        per_scan = (n - 3) // number_waypoint
        if per_scan >= 50:
            return [(3 + k * per_scan, 3 + k * per_scan + min(per_scan, N_RAYS))
                    for k in range(number_waypoint)]
    boundaries = [0]
    boundaries += [i for i in range(1, n) if azimuth[i] < azimuth[i - 1] - 1.0]
    boundaries.append(n)
    segments = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        while end - start > N_RAYS and abs(azimuth[start + 1] - azimuth[start]) < 0.2:
            start += 1
        if end - start >= 50:
            segments.append((start, min(end, start + N_RAYS)))
    return segments


def _frame_from_scan(rv, intensity, azimuth, gates, threshold):
    n = min(rv.shape[1], N_RAYS)
    if rv.shape[0] != N_GATES or n < 50:
        return None
    frame = np.zeros((N_GATES, N_RAYS, N_CHANNELS), dtype=np.float32)
    az = np.asarray(azimuth[:n], dtype=np.float64)
    if not np.isfinite(az).any():
        return None
    if n < N_RAYS:
        az = np.pad(az, (0, N_RAYS - n), mode="edge")
    frame[:, :, 4] = (gates / gates[-1])[:, None]
    frame[:, :, 5] = np.sin(np.deg2rad(az))[None, :]
    frame[:, :, 6] = np.cos(np.deg2rad(az))[None, :]

    scan_rv = rv[:, :n]
    scan_intensity = intensity[:, :n]
    valid = (np.isfinite(scan_rv) & np.isfinite(scan_intensity)
             & (scan_intensity > threshold))
    with np.errstate(divide="ignore", invalid="ignore"):
        cnr = 10.0 * np.log10(np.maximum(scan_intensity - 1.0, 1e-10))
    frame[:, :n, 0] = np.where(valid, scan_rv, 0.0)
    frame[:, :n, 1] = np.where(valid, cnr, 0.0)
    frame[:, :n, 7] = valid.astype(np.float32)
    frame[:, :n, 8] = valid.astype(np.float32)
    return frame, az


def process_file(path, threshold, max_scans, min_obs_rate):
    accepted, times = [], []
    with nc.Dataset(str(path)) as ds:
        rv = _values(ds.variables["radial_velocity"])
        intensity = _values(ds.variables["intensity"])
        azimuth = _values(ds.variables["azimuth"])
        gates = _values(ds.variables["gate_centers"])
        time_seconds = _values(ds.variables["time"])
        if len(gates) != N_GATES:
            raise ValueError(f"距离门数不是 {N_GATES}: {len(gates)}")
        waypoints = int(ds.getncattr("number_waypoint")) if "number_waypoint" in ds.ncattrs() else 0
    segments = _scan_segments(azimuth, waypoints)
    if max_scans is not None:
        segments = segments[:max_scans]
    for start, end in segments:
        result = _frame_from_scan(
            rv[:, start:end], intensity[:, start:end], azimuth[start:end], gates, threshold
        )
        if result is None:
            continue
        frame, az = result
        if float(frame[..., 7].mean()) < min_obs_rate:
            continue
        accepted.append((frame, az))
        times.append(float(np.nanmean(time_seconds[start:end])))
    return accepted, times, gates


def split_days(files):
    grouped = defaultdict(list)
    for path in files:
        grouped[path.parent.name].append(path)
    days = sorted(grouped)
    if len(days) < 3:
        raise ValueError("按日期划分至少需要3个日期目录")
    n_val = max(1, int(round(len(days) * 0.15)))
    n_test = max(1, int(round(len(days) * 0.15)))
    n_train = len(days) - n_val - n_test
    allocation = {"train": days[:n_train], "val": days[n_train:n_train + n_val],
                  "test": days[n_train + n_val:]}
    return grouped, allocation


def main():
    parser = argparse.ArgumentParser(description="SL74 原生167×60网格预处理")
    parser.add_argument("--src", default=str(ROOT / "dataset/level1_SL74/level1/SL74_l1"))
    parser.add_argument("--out", default=str(ROOT / "dataset/native_split"))
    parser.add_argument("--intensity-threshold", type=float, default=1.0)
    parser.add_argument("--max-scans-per-file", type=int, default=1, help="0=使用文件内全部扫描")
    parser.add_argument("--min-obs-rate", type=float, default=0.02)
    parser.add_argument("--max-files-per-split", type=int, default=0, help="冒烟调试用；0=全部")
    parser.add_argument("--max-frames-per-split", type=int, default=0, help="0=不限制")
    args = parser.parse_args()

    src, out = Path(args.src), Path(args.out)
    files = sorted(src.glob("*/SL74_ppi3_l1_*.nc"))
    if not files:
        raise FileNotFoundError(f"{src} 下没有找到 */SL74_ppi3_l1_*.nc")
    grouped, allocation = split_days(files)
    out.mkdir(parents=True, exist_ok=True)
    max_scans = None if args.max_scans_per_file == 0 else args.max_scans_per_file
    metadata = {
        "dataset": "PIANO SL74 PPI native grid",
        "shape_per_frame": [N_GATES, N_RAYS, N_CHANNELS],
        "channels": CHANNELS,
        "range_resolution_m": 18.0,
        "azimuth_is_wrapped_to_360": False,
        "intensity_threshold": args.intensity_threshold,
        "max_scans_per_file": args.max_scans_per_file,
        "split_method": "chronological whole-day 70%/15%/15%",
        "splits": {},
    }
    all_az = []
    grid_ranges = None

    for split, days in allocation.items():
        split_files = [p for day in days for p in sorted(grouped[day])]
        if args.max_files_per_split > 0:
            split_files = split_files[:args.max_files_per_split]
        frames, times = [], []
        for i, path in enumerate(split_files, 1):
            try:
                accepted, scan_times, gates = process_file(
                    path, args.intensity_threshold, max_scans, args.min_obs_rate
                )
            except Exception as exc:
                print(f"[跳过] {path}: {exc}")
                continue
            grid_ranges = gates
            for frame, az in accepted:
                frames.append(frame)
                all_az.append(az)
            times.extend(scan_times)
            if i % 100 == 0 or i == 1:
                print(f"[{split}] {i}/{len(split_files)}，当前有效帧={len(frames)}")
        if not frames:
            raise RuntimeError(f"{split} 没有有效帧，请降低 --min-obs-rate 或检查输入")
        if args.max_frames_per_split > 0 and len(frames) > args.max_frames_per_split:
            indices = np.linspace(0, len(frames) - 1, args.max_frames_per_split, dtype=int)
            frames = [frames[i] for i in indices]
            times = [times[i] for i in indices]
        data = np.stack(frames).astype(np.float32)
        np.save(out / f"{split}.npy", data)
        np.save(out / f"{split}_times.npy", np.asarray(times, dtype=np.float64))
        metadata["splits"][split] = {
            "days": days, "source_files_used": len(split_files), "frames": len(frames),
            "obs_rate": float(data[..., 7].mean()),
            "shape": list(data.shape),
        }
        print(f"[{split}] saved={data.shape}，obs_rate={data[..., 7].mean():.4f}")

    representative_az = np.median(np.stack(all_az), axis=0).astype(np.float32)
    np.savez(out / "grid.npz", range_gate_m=grid_ranges.astype(np.float32),
             azimuth_deg=representative_az)
    metadata["range_gate_m"] = [float(grid_ranges[0]), float(grid_ranges[-1])]
    metadata["azimuth_deg_median"] = [float(representative_az[0]), float(representative_az[-1])]
    metadata["created_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{out}")


if __name__ == "__main__":
    main()
