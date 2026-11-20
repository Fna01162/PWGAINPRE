# -*- coding: utf-8 -*-
"""检查掩码几何：行=距离 还是 方位？遮挡是否跨 0/360 边界？"""
import numpy as np
import os

d = "vis/data"
mask = np.load(os.path.join(d, "mask_test30.npy"))
m = mask[0] > 0.5

print("mask shape", m.shape, "(H, W) = (距离?, 方位?)")

rows_with = np.where(m.any(axis=1))[0]
cols_with = np.where(m.any(axis=0))[0]
print("rows with mask: %d..%d (count %d)" % (rows_with.min(), rows_with.max(), len(rows_with)))
print("cols with mask: %d..%d (count %d)" % (cols_with.min(), cols_with.max(), len(cols_with)))

print("\n--- 前10行，每行连续段 ---")
for i in rows_with[:10]:
    row = m[i]
    d_ = np.diff(row.astype(int))
    s = np.where(d_ > 0)[0] + 1
    e = np.where(d_ < 0)[0] + 1
    if row[0]:
        s = np.r_[0, s]
    if row[-1]:
        e = np.r_[e, len(row)]
    print("  row %3d: %s  (n=%d)" % (i, list(zip(s, e)), row.sum()))

print("\n--- 每行遮挡像素数分布 ---")
counts = m.sum(axis=1)
print("  row sums: min=%d max=%d mean=%.1f" % (counts.min(), counts.max(), counts.mean()))
nz = counts[counts > 0]
print("  非零行: min=%d max=%d" % (nz.min(), nz.max()))

print("\n--- 列方向（方位）首末列 ---")
print("  col0 遮挡数:", m[:, 0].sum(), " col124 遮挡数:", m[:, 124].sum())
print("  col0 & col124 同时遮挡的行数:", (m[:, 0] & m[:, 124]).sum())