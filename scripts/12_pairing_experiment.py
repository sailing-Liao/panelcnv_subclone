#!/usr/bin/env python3
"""
把 scDNA 压缩成"配对关系"，再用它解伪 bulk 的组成。

**配对关系（pairing）**：一段基因组里，各克隆的拷贝数总是同进同退。
  例：g1-g2-g3 拷贝数一起变 → 同一个配对组；g4-g5 一起缺失 → 同一个配对组。

scDNA 能给出的就是这张"分区表"：全基因组 → M 个配对组；每个克隆在组内取值恒定。
M 越小 = scDNA 提供的信息越少。本脚本测：**M 小到什么程度就解不出亚克隆**。

用法: /root/miniconda3/bin/python scripts/12_pairing_experiment.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D = "data/scdna/copykit_BL1"


# ---------------------------------------------------------------- 分区

def breakpoint_segments(prof, jump=0.15, minlen=5):
    """把所有克隆的"跳变点"取并集，切成段。"""
    K, B = prof.shape
    cuts = {0, B}
    for k in range(K):
        d = np.abs(np.diff(prof[k]))
        for b in np.flatnonzero(d > jump):
            cuts.add(int(b) + 1)
    cuts = sorted(cuts)
    segs = [[cuts[i], cuts[i + 1]] for i in range(len(cuts) - 1)]
    # 合并过短的段
    merged = []
    for s, e in segs:
        if merged and (e - s) < minlen:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def seg_values(prof, segs):
    """(K, S) 每段每克隆的均值"""
    return np.array([[prof[k, s:e].mean() for (s, e) in segs] for k in range(prof.shape[0])])


# ---------------------------------------------------------------- 反演

def nnls(A, b, n_iter=50000, tol=1e-15):
    x = np.zeros(A.shape[1])
    L = np.linalg.norm(A, 2) ** 2
    if L <= 0:
        return x
    step = 1.0 / L
    for _ in range(n_iter):
        xn = np.maximum(0.0, x - step * (A.T @ (A @ x - b)))
        if np.max(np.abs(xn - x)) < tol:
            return xn
        x = xn
    return x


def solve_grouped(y_g, N_g, lib_g, cn_scale=1.0):
    """y_g/N_g: (G,); lib_g: (K,G)"""
    A = (1.0 / cn_scale) * lib_g.T - N_g[:, None]
    u = nnls(A, y_g - N_g)
    rho = u.sum()
    w = u / rho if rho > 1e-12 else np.zeros_like(u)
    return rho, w


# ---------------------------------------------------------------- main

def main():
    meta = json.load(open(os.path.join(D, "cells_meta.json"), encoding="utf-8"))
    X = np.fromfile(os.path.join(D, "cells_f32.bin"), dtype="<f4")
    X = X.reshape(meta["n_cells"], meta["n_bins"]).astype(np.float64)
    labels = np.load(os.path.join(D, "clusters_k3.npy"))
    K = int(labels.max()) + 1
    prof = np.vstack([X[labels == k].mean(0) for k in range(K)])
    B = X.shape[1]

    segs = breakpoint_segments(prof, jump=0.15, minlen=5)
    V = seg_values(prof, segs)          # (K, S)
    print(f"scDNA: {X.shape[0]} cells x {B} bins, K={K}, 簇大小 {np.bincount(labels).tolist()}")
    print(f"分区: {len(segs)} 段, 长度中位 {np.median([e-s for s,e in segs]):.0f} bin")

    # ---- 1) 克隆两两可分性
    print("\n[1] 克隆两两之间的可分性（|Δ|>0.2 的段）")
    for a in range(K):
        for b in range(a + 1, K):
            idx = [i for i in range(len(segs)) if abs(V[a, i] - V[b, i]) > 0.2]
            cov = sum(segs[i][1] - segs[i][0] for i in idx) / B * 100
            print(f"  clone{a} vs clone{b}: {len(idx):3d} 段, 覆盖 {cov:5.2f}% 基因组")
    print("  段级 CN 均值:")
    for k in range(K):
        print(f"    clone{k}: 中位 {np.median(V[k]):.3f}, 范围 {V[k].min():.2f}–{V[k].max():.2f}")

    # ---- 2) 段的区分力排序
    spread = V.var(axis=0)
    length = np.array([e - s for s, e in segs])
    score = spread * length
    order = np.argsort(-score)
    print("\n[2] 区分力前 8 段")
    for r, i in enumerate(order[:8]):
        print(f"  #{r+1} bin {segs[i][0]}-{segs[i][1]} (len {length[i]:4.0f}) "
              f"克隆取值 {np.round(V[:, i], 2).tolist()}  spread={spread[i]:.4f}")

    # ---- 3) 压缩到 M 组后的反演
    print("\n[3] 压缩到 M 个配对组 → 2 克隆伪 bulk → 恢复组成")
    print(f"  {'M':>4s} {'组数':>4s} {'w误差中位':>10s} {'w误差90%':>10s} {'ρ误差中位':>10s} {'可分克隆对':>10s}")
    rng = np.random.default_rng(0)
    out = []
    for M in (2, 3, 5, 8, 12, 20, len(segs)):
        keep = list(order[:M])
        rest = [i for i in range(len(segs)) if i not in set(keep)]
        groups = [[i] for i in keep] + ([rest] if rest else [])
        # 每组在基因组上的 bin 索引
        gidx = np.zeros(B, dtype=int)
        for gi, g in enumerate(groups):
            for i in g:
                gidx[segs[i][0]:segs[i][1]] = gi
        lib_g = np.array([[prof[k, gidx == gi].mean() for gi in range(len(groups))]
                          for k in range(K)])                      # (K,G)
        N_g = np.ones(len(groups))

        errs_w, errs_r, n_ok = [], [], 0
        for t in range(60):
            r2 = np.random.default_rng(5000 + t)
            pair = r2.choice(K, size=2, replace=False)
            w = r2.dirichlet(np.ones(2) * 1.5)
            rho = r2.uniform(0.3, 0.8)
            rows = []
            for k, c in zip(pair, np.maximum(1, np.round(w * 300).astype(int))):
                idx = r2.choice(np.flatnonzero(labels == k), size=c, replace=True)
                rows.append(X[idx])
            y = np.vstack(rows).mean(0)
            y_g = np.array([y[gidx == gi].mean() for gi in range(len(groups))])
            rho_h, w_h = solve_grouped(y_g, N_g, lib_g)
            # 真值补齐到 K 维
            wt = np.zeros(K)
            for k, ww in zip(pair, w):
                wt[k] = ww
            errs_w.append(float(np.sum(np.abs(np.sort(w_h) - np.sort(wt)))))
            errs_r.append(abs(rho_h - rho))
            # 这一对克隆在该压缩下是否还能分开
            if np.sum(np.abs(lib_g[pair[0]] - lib_g[pair[1]]) > 0.05) >= 1:
                n_ok += 1
        out.append({"M": M, "G": len(groups),
                    "w_med": float(np.median(errs_w)),
                    "w_p90": float(np.percentile(errs_w, 90)),
                    "rho_med": float(np.median(errs_r))})
        print(f"  {M:>4d} {len(groups):>4d} {np.median(errs_w):>10.4f} "
              f"{np.percentile(errs_w,90):>10.4f} {np.median(errs_r):>10.4f} {n_ok:>7d}/60")

    os.makedirs("results", exist_ok=True)
    json.dump({"n_cells": int(X.shape[0]), "n_bins": int(B), "K": K,
               "segments": [{"start": int(s), "end": int(e), "len": int(e - s),
                             "vals": np.round(V[:, i], 3).tolist()}
                            for i, (s, e) in enumerate(segs)],
               "sweep": out},
              open("results/pairing_experiment.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/pairing_experiment.json")


if __name__ == "__main__":
    main()
