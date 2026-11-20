import os, sys
sys.path.insert(0, r"D:\windnet\GAIN\PWGAIN_PRE")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from untils.data import make_obs_rel, generate_pure_structural_missing_mask, structural_mask_seed
import torch

RAW = r"D:\windnet\GAIN\PWGAIN_PRE\dataset\split_32\test.npy"
ORI_H, ORI_W = 85, 125
AZ = np.linspace(0, 360, ORI_W, endpoint=False)
RK = 0.66 + 0.030 * np.arange(ORI_H)

raw = np.load(RAW).astype(np.float32)
obs, rel = make_obs_rel(raw, 4)
valid = obs * rel

w = 0
t = w + 9
ve = valid[t].copy()
for ray in [73, 74, 75]:
    ve[:, ray] = 0.0
allowed = ve > 0.5
seed = structural_mask_seed("test", 0.3, w, 42)


def rate_of(m):
    return m[allowed].sum() / max(allowed.sum(), 1)


def cols(start, n, W=ORI_W):
    return (np.arange(n) + start) % W


def build_varied(starts, strip_ws, fan_ws, far_fracs, near_starts=None,
                 H=ORI_H, W=ORI_W):
    m = np.zeros((H, W), dtype=bool)
    if near_starts is None:
        near_starts = np.zeros_like(starts)
    for s, sw, fw, ff, ns in zip(starts, strip_ws, fan_ws, far_fracs, near_starts):
        fg = int(round(H * ff))
        sg = int(round(H * ns))
        m[sg:fg, cols(int(s) - sw // 2, sw, W)] = True
        m[fg:, cols(int(s) - fw // 2, fw, W)] = True
    return m


def sample_params(n, seed_local, strip_range, fan_range, far_range):
    rng = np.random.default_rng(seed_local)
    step = ORI_W / n
    starts = (np.round(np.arange(n) * step
                       + rng.uniform(-0.25, 0.25, n) * step)).astype(int) % ORI_W
    strip_ws = rng.integers(strip_range[0], strip_range[1] + 1, size=n)
    fan_ws = rng.integers(fan_range[0], fan_range[1] + 1, size=n)
    far_fracs = rng.uniform(far_range[0], far_range[1], size=n)
    return starts, strip_ws, fan_ws, far_fracs


def calibrate(params, target=0.30, near_shift_max=0.30):
    """整体后移近端起点以降低覆盖面积，同时保留近端粗细与远端扇角的差异。"""
    starts, strip_ws, fan_ws, far_fracs = params
    target_n = target * allowed.sum()

    best = None
    for ns in np.arange(0.0, near_shift_max + 1e-9, 0.01):
        near_starts = np.full_like(fan_ws, ns, dtype=float)
        for sc in np.arange(0.5, 1.5, 0.01):
            fw = np.maximum(np.round(fan_ws * sc).astype(int), strip_ws + 1)
            fw = np.clip(fw, 1, ORI_W)
            m = build_varied(starts, strip_ws, fw, far_fracs, near_starts)
            n = (m & allowed).sum()
            err = abs(n - target_n)
            if best is None or err < best[0]:
                best = (err, ns, sc, fw, m)
    err, ns, sc, fw, m = best
    return m & allowed, ns, sc, fw


m_current, _ = generate_pure_structural_missing_mask(
    1, 91, 128, torch.device("cpu"), 0.30,
    valid_mask=torch.from_numpy(
        np.pad(ve[None, None], ((0, 0), (0, 0), (2, 3), (1, 2)),
               mode="edge"))[None])
m_current = m_current[0, 0, 2:2 + ORI_H, 1:1 + ORI_W].numpy().astype(bool)

variants = {"current: pure_structural": (m_current, "")}

configs = [
    ("V2a: 8 wedges, shallow far", 8, (2, 9), (5, 13), (0.60, 0.85)),
    ("V2b: 8 wedges, deeper far", 8, (2, 9), (5, 13), (0.55, 0.78)),
    ("V2c: 8 wedges, wide far range", 8, (2, 9), (5, 13), (0.52, 0.88)),
    ("V2d: 8 wedges, near-shifted", 8, (2, 9), (5, 13), (0.62, 0.82)),
    ("V2e: 8 wedges, mixed deep/shallow", 8, (2, 9), (5, 13), (0.48, 0.86)),
]

for name, n, sr, fr, ffr in configs:
    params = sample_params(n, seed + n, sr, fr, ffr)
    m, ns, sc, fw = calibrate(params)
    starts, sws, _, ffs = params
    variants[name] = (m, f"strip {sws.min()}-{sws.max()}col | fan {fw.min()}-{fw.max()}col "
                          f"({fw.min() * 2.88:.0f}-{fw.max() * 2.88:.0f}deg) | far {int(ffs.min() * 100)}-{int(ffs.max() * 100)}%")

fig = plt.figure(figsize=(21, 9))
for idx, (name, (m, info)) in enumerate(variants.items(), start=1):
    ax = fig.add_subplot(2, 3, idx, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    base = np.where(allowed, 0.0, np.nan)
    grid = np.where(m, -1.0, base)
    ax.pcolormesh(np.deg2rad(AZ), RK - RK[0], grid,
                  cmap="gray", shading="nearest", vmin=-1, vmax=0)
    for k in [73, 74, 75]:
        ax.plot([np.deg2rad(AZ[k])] * 2, [0, (RK - RK[0])[-1]],
                "-", color="white", lw=1.0, alpha=0.9)
    ttl = f"{name}\ncoverage={rate_of(m) * 100:.1f}%"
    if info:
        ttl += f"\n{info}"
    ax.set_title(ttl, fontsize=9)
    ax.set_ylim(0, (RK - RK[0])[-1])
    ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 3, 6)
ax.axis("off")
lines = ["Varied wedges: near width / fan angle / far range", "",
         "white = missing (masked)", "black = valid observed",
         "white line = bad rays 73/74/75", "",
         "target drop_prob = 0.30", "",
         "coverage (relative to valid area):"]
for name, (m, info) in variants.items():
    lines.append(f"  {name.split(':')[0]:26s} {rate_of(m) * 100:5.1f}%")
lines += ["", "each wedge differs in:",
          "  - near strip width (thin .. thick)",
          "  - far fan angle (narrow .. wide)",
          "  - far start range (deep .. shallow)"]
ax.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=8.5)

fig.tight_layout()
out = r"D:\windnet\GAIN\PWGAIN_PRE\vis\mask_shape_compare.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
for name, (m, info) in variants.items():
    print(f"{name:26s} coverage={rate_of(m) * 100:6.2f}%  {info}")