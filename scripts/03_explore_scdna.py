#!/usr/bin/env python3
"""
看一眼 scDNA 数据长什么样：有多少细胞、CN 谱有没有明显的分群。

用法: python3 scripts/03_explore_scdna.py <dataset_dir>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_dataset(d):
    meta = json.load(open(os.path.join(d, "cells_meta.json"), encoding="utf-8"))
    n_cells, n_bins = meta["n_cells"], meta["n_bins"]
    m = np.fromfile(os.path.join(d, "cells_f32.bin"), dtype="<f4")
    assert m.size == n_cells * n_bins, (m.size, n_cells * n_bins)
    return m.reshape(n_cells, n_bins).astype(np.float64), meta


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/scdna/copykit_BL1"
    X, meta = load_dataset(d)
    print(f"dataset : {meta['dataset']}")
    print(f"matrix  : {X.shape[0]} cells x {X.shape[1]} bins  ({meta['value_type']})")
    print(f"values  : min={X.min():.3f} med={np.median(X):.3f} max={X.max():.3f}")
    print(f"missing : {np.isnan(X).mean()*100:.2f}% NaN")

    # 每细胞的总 CN 负担（相对二倍体 1.0）
    per_cell_mean = np.nanmean(X, axis=1)
    print(f"per-cell mean ratio: min={per_cell_mean.min():.3f} "
          f"med={np.median(per_cell_mean):.3f} max={per_cell_mean.max():.3f}")
    print(f"per-bin  CV across cells: median={np.median(np.nanstd(X, axis=0)):.3f}")

    # 分群：PCA + kmeans
    Xf = np.nan_to_num(X, nan=np.nanmedian(X))
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, keepdims=True)
    sd[sd == 0] = 1
    Xc = Xc / sd
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    print(f"PCA var explained: PC1={ev[0]*100:.1f}% PC2={ev[1]*100:.1f}% "
          f"PC3={ev[2]*100:.1f}% (top3={ev[:3].sum()*100:.1f}%)")

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    Z = U[:, :10] * S[:10]
    best = None
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        sil = silhouette_score(Z, km.labels_)
        sizes = np.bincount(km.labels_)
        print(f"k={k}  silhouette={sil:.3f}  sizes={sorted(sizes.tolist(), reverse=True)}")
        if best is None or sil > best[1]:
            best = (k, sil, km.labels_)
    print(f"\nbest k by silhouette = {best[0]} (sil={best[1]:.3f})")

    # 保存一份低维坐标，后面的图/检查用
    out = os.path.join(d, "pca10.npz")
    np.savez_compressed(out, Z=Z, ev=ev, labels_kmeans=best[2], k=best[0])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
