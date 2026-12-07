#!/usr/bin/env python3
"""
端到端流水线 v1：scDNA -> 克隆库 -> 伪造 bulk -> 一次 NNLS -> 组成比例。

关键点：**单个 bulk 就够了**。克隆库已知时，(ρ, w) 是一个线性非负最小二乘，
B 个区段、K 个未知数，方程远多于未知数。

用法:
  /root/miniconda3/envs/cndev/bin/python scripts/10_pipeline.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bulk_lib as bl  # noqa: E402

LABEL_CACHE = "data/scdna/copykit_BL1/clusters_k3.npy"
RCCAE = "data/scdna/rccae_10x_chr123/counts.npz"


# ---------------------------------------------------------------- 基础

def nnls(A, b, n_iter=50000, tol=1e-15):
    x = np.zeros(A.shape[1])
    L = np.linalg.norm(A, 2) ** 2
    if L <= 0:
        return x
    step = 1.0 / L
    for _ in range(n_iter):
        x_new = np.maximum(0.0, x - step * (A.T @ (A @ x - b)))
        if np.max(np.abs(x_new - x)) < tol:
            return x_new
        x = x_new
    return x


def estimate(N, Y, C, cn_scale=1.0):
    """一次 NNLS 解出 (rho, W)。Y:(S,B) 可以是 1 行。"""
    Y = np.atleast_2d(np.asarray(Y, float))
    N = np.asarray(N, float); C = np.asarray(C, float)
    A = (1.0 / cn_scale) * C.T - N[:, None]
    U = np.array([nnls(A, Y[s] - N) for s in range(Y.shape[0])])
    rho = U.sum(1)
    W = U / np.where(rho > 1e-12, rho, 1.0)[:, None]
    pred = (1 - rho)[:, None] * N[None, :] + (rho[:, None] / cn_scale) * (W @ C)
    return rho, W, float(np.sqrt(np.mean((Y - pred) ** 2)))


def match(W_hat, W_true):
    K = W_true.shape[1]
    used, perm = set(), []
    for j in range(K):
        cand = [i for i in range(K) if i not in used]
        d = [np.sum(np.abs(W_hat[:, i] - W_true[:, j])) for i in cand]
        b = cand[int(np.argmin(d))]
        used.add(b); perm.append(b)
    return perm


def cluster_library(X, k=None, seed=0):
    """挑 K（silhouette），返回 labels 与克隆库（簇均值）。"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    if k is None:
        best = None
        for kk in range(2, 7):
            km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(X)
            s = silhouette_score(X, km.labels_, sample_size=min(500, X.shape[0]))
            if best is None or s > best[1]:
                best = (kk, s, km.labels_)
        k, _, labels = best
    else:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
    prof = np.vstack([X[labels == i].mean(axis=0) for i in range(k)])
    return labels, prof, k


def build_pb(X, labels, w, rho, n_tumor=400, jitter=0.01, sigma_norm=0.03, seed=0):
    rng = np.random.default_rng(seed)
    n_norm = int(round(n_tumor * (1 - rho) / rho)) if rho < 1 else 0
    counts = np.maximum(1, np.round(np.asarray(w) * n_tumor).astype(int))
    rows = []
    for k in range(len(w)):
        idx = rng.choice(np.flatnonzero(labels == k), size=counts[k], replace=True)
        chunk = X[idx].copy()
        if jitter > 0:
            chunk += rng.normal(0.0, jitter, size=chunk.shape)
        rows.append(chunk)
    tumor = np.vstack(rows)
    if n_norm:
        normal = 1.0 + rng.normal(0.0, sigma_norm, size=(n_norm, X.shape[1]))
        allc = np.vstack([normal, tumor])
    else:
        allc = tumor
    return allc.mean(axis=0)


def poissonize(ratio, depth, seed=0):
    """把 ratio 谱采样成给定总深度的整数计数，再转回 ratio。"""
    rng = np.random.default_rng(seed)
    scale = depth / ratio.sum()
    c = rng.poisson(np.clip(ratio * scale, 0, None)).astype(float)
    return c, c / c.mean()


# ---------------------------------------------------------------- 实验

def scen_block(title, X, labels, lib, n_scen=30, S=1, rho_range=(0.2, 0.8),
               cn_scale=1.0, depth=None, seed0=0):
    K = lib.shape[0]
    rng = np.random.default_rng(seed0)
    rows = []
    for t in range(n_scen):
        rhos = rng.uniform(*rho_range, size=S)
        Wt = rng.dirichlet(np.ones(K) * 1.2, size=S)
        Y = []
        for s in range(S):
            y = build_pb(X, labels, Wt[s], rhos[s], seed=seed0 + 1000 + t * 10 + s)
            if depth is not None:
                _, y = poissonize(y, depth, seed=seed0 + 7000 + t)
            Y.append(y)
        Y = np.vstack(Y)
        N = 1.0 + np.random.default_rng(seed0 + 5000 + t).normal(0, 0.02, X.shape[1])
        rho_h, W_h, rms = estimate(N, Y, lib, cn_scale=cn_scale)
        perm = match(W_h, Wt)
        Wh = W_h[:, perm]
        rows.append({
            "max_rho_err": float(np.max(np.abs(rho_h - rhos))),
            "max_w_err": float(np.max(np.abs(Wh - Wt))),
            "mean_w_err": float(np.mean(np.abs(Wh - Wt))),
            "rms": rms,
        })
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    print(f"\n{title}")
    print(f"  n_scen={n_scen}, S={S}, K={K}, depth={depth}")
    print(f"  ρ 误差  中位 {np.median(a['max_rho_err']):.4f}  90分位 {np.percentile(a['max_rho_err'],90):.4f}")
    print(f"  w 误差  中位 {np.median(a['max_w_err']):.4f}  90分位 {np.percentile(a['max_w_err'],90):.4f}")
    print(f"  重建 RMS 中位 {np.median(a['rms']):.2e}")
    return {"title": title, "S": S, "K": int(K), "depth": depth,
            "rho_err_median": float(np.median(a['max_rho_err'])),
            "rho_err_p90": float(np.percentile(a['max_rho_err'], 90)),
            "w_err_median": float(np.median(a['max_w_err'])),
            "w_err_p90": float(np.percentile(a['max_w_err'], 90)),
            "rms_median": float(np.median(a['rms']))}


def main():
    os.makedirs("results", exist_ok=True)
    out = {}

    # ---------- copykit
    X, _ = bl.load_copykit()
    labels = np.load(LABEL_CACHE)
    lib = np.vstack([X[labels == i].mean(axis=0) for i in range(3)])
    print(f"copykit: {X.shape[0]} cells x {X.shape[1]} bins, K=3, "
          f"簇大小 {np.bincount(labels).tolist()}")
    out["copykit"] = scen_block("① copykit, 单个伪 bulk", X, labels, lib,
                                n_scen=30, S=1, seed0=0)
    out["copykit_multi"] = scen_block("② copykit, 3 个伪 bulk（多区域）", X, labels, lib,
                                      n_scen=30, S=3, seed0=100)
    out["copykit_low_purity"] = scen_block("③ copykit, 低纯度 ρ∈[0.1,0.3]", X, labels, lib,
                                           n_scen=20, S=1, rho_range=(0.1, 0.3), seed0=200)

    # ---------- rcCAE（整数计数，模拟真实测序深度）
    if os.path.exists(RCCAE):
        d = np.load(RCCAE)
        counts = d["counts"].astype(float).T      # 存的是 (bins, cells)，转成 (cells, bins)
        ratio = counts / counts.mean(axis=1, keepdims=True)   # 每细胞归一化到均值 1
        ratio = np.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=1.0)
        keep = counts.sum(axis=1) > 0
        ratio = ratio[keep]
        print(f"\nrcCAE: {ratio.shape[0]} cells x {ratio.shape[1]} bins (仅 chr1-3)")
        lab2, lib2, k2 = cluster_library(ratio)
        print(f"  silhouette 选出的 K = {k2}, 簇大小 {np.bincount(lab2).tolist()}")
        out["rccae"] = scen_block(f"④ rcCAE, 单个伪 bulk, 深度 1e6 (K={k2})",
                                  ratio, lab2, lib2, n_scen=20, S=1,
                                  depth=1_000_000, seed0=300)
        out["rccae_k3"] = scen_block("⑤ rcCAE, 固定 K=3", ratio, lab2, lib2,
                                     n_scen=20, S=1, depth=1_000_000, seed0=400)
    else:
        print("\n[跳过] rcCAE 数据不存在")

    json.dump(out, open("results/pipeline_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/pipeline_results.json")


if __name__ == "__main__":
    main()
