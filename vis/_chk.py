# -*- coding: utf-8 -*-
import json
import os
import numpy as np

d = "vis/data"
clean = np.load(os.path.join(d, "clean_test30.npy"))
mask = np.load(os.path.join(d, "mask_test30.npy"))
valid = np.load(os.path.join(d, "valid_test30.npy"))
obs = np.load(os.path.join(d, "observed_test30.npy"))
comp = np.load(os.path.join(d, "compare_test30.npy"))
methods = json.load(open(os.path.join(d, "compare_methods.json"), encoding="utf-8"))
ours = np.load(os.path.join(d, "ours_joint_test30.npy"))

print("shapes", clean.shape, mask.shape, comp.shape)
w = 0
m = mask[w] > 0.5
v = valid[w] > 0.5
print("window", w, "mask px", int(m.sum()), "valid px", int(v.sum()))


def stat(name, a):
    am = a[w][m]
    n_nan = np.isnan(am).sum()
    finite = np.isfinite(am)
    mean = np.nanmean(am) if finite.any() else float("nan")
    std = np.nanstd(am) if finite.any() else float("nan")
    print("%-12s nan=%4d (%5.1f%%)  mean=%7.3f  std=%6.3f" % (
        name, n_nan, 100.0 * n_nan / m.sum(), mean, std))


stat("clean", clean)
stat("observed", obs)
stat("ours", ours)
for i, mm in enumerate(methods):
    stat(mm, comp[i])