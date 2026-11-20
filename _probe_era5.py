import numpy as np
d = np.load(r'D:\windnet\GAIN\PWGAIN_PRE\dataset\era5_split\train.npy', mmap_mode='r')
print('shape', d.shape)
for c in range(d.shape[-1]):
    ch = d[..., c]
    print(f'ch{c}: min={float(ch.min()):8.3f} max={float(ch.max()):8.3f} mean={float(ch.mean()):8.3f} nonzero={float((ch != 0).mean()):.3f}')
