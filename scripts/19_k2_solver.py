#!/usr/bin/env python3
"""
K=2 亚克隆分解：不靠 BIC，靠"穷举 (ρ, c_med, w) + 逐基因整数拆分"。

为什么这样能跑通
----------------
对两个克隆、比例 w / (1-w)：

    c̄_g = w·c1_g + (1-w)·c2_g          (c1,c2 是非负整数)
    2^r_g = [2(1-ρ)+ρ·c̄_g] / [2(1-ρ)+ρ·c_med]

给定 (ρ, c_med, w)，每个基因的 c̄_g 就定了，于是可以**逐基因**找最接近的整数对 (c1,c2)。
整个问题只有 3 个连续参数（ρ, c_med, w），可以直接穷举 → **没有局部最优**。

解出来之后，每个基因都有 (c1, c2) 这一对数字——这就是"把基因串起来"：
c1≠c2 的基因就是亚克隆事件。

用法:
  /root/miniconda3/bin/python scripts/19_k2_solver.py --demo
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_r(path):
    import pandas as pd
    d = pd.read_csv(path, sep="\t")
    return d


def solve_k2(r, cmax=6, rho_grid=None, cmed_grid=(2, 3), w_grid=None,
             return_profile=False):
    """r: (G,) log2 比值。返回 dict(best, grid1)"""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if rho_grid is None:
        rho_grid = np.arange(0.15, 0.86, 0.01)
    if w_grid is None:
        w_grid = np.arange(0.02, 0.99, 0.01)
    pairs = np.array([(a, b) for a in range(cmax + 1) for b in range(cmax + 1)], float)

    best = (np.inf, None)
    for rho in rho_grid:
        for cmed in cmed_grid:
            D = 2 * (1 - rho) + rho * cmed
            cbar = (2 ** r * D - 2 * (1 - rho)) / rho
            # K=1 的代价（c1 = c2 = c）
            ci = np.round(cbar)
            cost1 = np.sum((ci - cbar) ** 2)
            # K=2：对每个 w 找最近的整数加权组合
            vals_mat = w_grid[:, None] * pairs[None, :, 0] + (1 - w_grid)[:, None] * pairs[None, :, 1]
            # (n_w, n_pairs); 对每个 w 求每个基因的最近 pair
            best_cost2 = np.inf
            best_w = None
            best_idx = None
            for wi, w in enumerate(w_grid):
                v = vals_mat[wi]                      # (n_pairs,)
                diff = np.abs(cbar[:, None] - v[None, :])
                idx = np.argmin(diff, axis=1)
                cost = np.sum(diff[np.arange(len(cbar)), idx] ** 2)
                if cost < best_cost2:
                    best_cost2, best_w, best_idx = cost, w, idx
            if best_cost2 < best[0]:
                best = (best_cost2, dict(rho=float(rho), cmed=int(cmed),
                                         w=float(best_w), cost2=float(best_cost2),
                                         cost1=float(cost1), n=len(r)))
                if return_profile:
                    best[1]["c1"] = pairs[best_idx, 0].astype(int)
                    best[1]["c2"] = pairs[best_idx, 1].astype(int)
                    best[1]["cbar"] = cbar
    return best[1]


def demo():
    """用 copykit 伪 bulk 验证：已知 2 克隆、已知 w，看能不能恢复"""
    import bulk_lib as bl
    D = "data/scdna/copykit_BL1"
    meta = json.load(open(os.path.join(D, "cells_meta.json"), encoding="utf-8"))
    X = np.fromfile(os.path.join(D, "cells_f32.bin"), dtype="<f4")
    X = X.reshape(meta["n_cells"], meta["n_bins"]).astype(float)
    labels = np.load(os.path.join(D, "clusters_k3.npy"))

    rng = np.random.default_rng(0)
    for trial, (k1, k2, w) in enumerate([(0, 1, 0.3), (1, 2, 0.5), (0, 2, 0.7)]):
        r1 = rng.choice(np.flatnonzero(labels == k1), 200, replace=True)
        n2 = int(round(200 * (1 - w) / w))
        r2 = rng.choice(np.flatnonzero(labels == k2), n2, replace=True)
        y = np.vstack([X[r1], X[r2]]).mean(0)
        # 清洗：去掉极端值
        keep = (y > 0.2) & (y < 3.0)
        rr = np.log2(y[keep])
        out = solve_k2(rr, return_profile=True)
        print(f"\n真值: clone{k1} {w:.2f} : clone{k2} {1-w:.2f}  ({keep.sum()} 个 bin)")
        print(f"  解出: rho={out['rho']:.2f} cmed={out['cmed']} w={out['w']:.2f}"
              f"  (K=1 cost={out['cost1']:.1f}, K=2 cost={out['cost2']:.1f}, "
              f"改善 {out['cost1']/max(out['cost2'],1e-9):.1f}x)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
