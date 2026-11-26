# -*- coding: utf-8 -*-
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "native_split"

arr = np.load(DATA / "test.npy", mmap_mode="r")
times = np.load(DATA / "test_times.npy", allow_pickle=False)
grid = np.load(DATA / "grid.npz")
ranges = np.asarray(grid["range_gate_m"], dtype=np.float64)
azimuths = np.asarray(grid["azimuth_deg"], dtype=np.float64)

# 在前 120 帧中选择“有效观测充足且风速变化明显”的代表帧。
candidates = []
for i in range(min(120, len(arr) - 9)):
    v = np.asarray(arr[i, :, :, 0], dtype=np.float32)
    valid = np.isfinite(v)
    if valid.sum() < 100:
        continue
    coverage = float(valid.mean())
    spread = float(np.nanstd(v))
    candidates.append((spread * coverage, i))
start = max(candidates)[1] if candidates else 0
indices = [start, start + 2, start + 4, start + 8]

# 所有时刻使用同一色标，便于直接比较。
vs = np.concatenate([np.asarray(arr[i, :, :, 0], dtype=np.float32).ravel() for i in indices])
vs = vs[np.isfinite(vs)]
vmin, vmax = np.percentile(vs, [2, 98]) if len(vs) else (-10, 10)
if vmax <= vmin:
    vmax = vmin + 1.0


def time_label(i):
    t = times[i]
    if np.issubdtype(np.asarray(t).dtype, np.datetime64):
        return np.datetime_as_string(t, unit="m")
    try:
        # SL74 的 *_times.npy 保存的是 Unix 秒时间戳。
        return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError, OSError):
        return str(t)


def elapsed_minutes(i):
    delta = times[i] - times[start]
    try:
        return int(round(float(delta / np.timedelta64(1, "m"))))
    except Exception:
        offsets = {start: 0, start + 2: 60, start + 4: 120, start + 8: 240}
        return offsets[i]


cmap = plt.get_cmap("turbo").copy()
cmap.set_bad("#e6e6e6")

# 图 1：四个时刻的原生 PPI 风速场。
fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
theta = np.deg2rad(azimuths)
rr, tt = np.meshgrid(ranges, theta, indexing="ij")
x = rr * np.cos(tt) / 1000.0
y = rr * np.sin(tt) / 1000.0
for ax, i in zip(axes.ravel(), indices):
    v = np.asarray(arr[i, :, :, 0], dtype=np.float32)
    mesh = ax.pcolormesh(x, y, v, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    ax.scatter([0], [0], c="black", s=24, marker="+", linewidths=1.5)
    ax.set_title(f"{time_label(i)}  |  +{elapsed_minutes(i)} min")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal")
    fig.colorbar(mesh, ax=ax, label="Radial V (m/s)", shrink=0.85)
fig.suptitle("SL74 native PPI: radial wind at four times (gray = missing)", fontsize=16)
out1 = ROOT / "SL74_PPI四时刻.png"
fig.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig)

# 图 2：代表帧的 9 个通道（原生距离门 × 射线网格）。
channel_names = ["V", "CNR", "SW", "Skew", "Range", "sin_az", "cos_az", "obs_mask", "rel_mask"]
fig, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
for c, (ax, name) in enumerate(zip(axes.ravel(), channel_names)):
    z = np.asarray(arr[start, :, :, c], dtype=np.float32)
    if name in ("obs_mask", "rel_mask"):
        im = ax.imshow(z, origin="lower", aspect="auto", cmap="gray_r", vmin=0, vmax=1)
    elif name in ("SW", "Skew"):
        im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    elif name == "V":
        im = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    elif name == "CNR":
        finite = z[np.isfinite(z)]
        lo, hi = np.percentile(finite, [2, 98]) if len(finite) else (0, 1)
        if hi <= lo:
            hi = lo + 1
        im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis", vmin=lo, vmax=hi)
    else:
        im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title(name)
    ax.set_xlabel("Ray index (180°–270°)")
    ax.set_ylabel("Range gate")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle(
    f"SL74 channels | {time_label(start)} | shape = 167 × 60 × 9\n"
    "V/CNR are measurements; SW/Skew are zero-filled placeholders; masks show valid observations",
    fontsize=14,
)
out2 = ROOT / "SL74九通道.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"selected_start={start}")
print(f"selected_indices={indices}")
print(f"time_labels={[time_label(i) for i in indices]}")
print(out1)
print(out2)
