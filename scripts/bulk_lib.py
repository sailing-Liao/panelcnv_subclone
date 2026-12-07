"""
伪造 bulk + 反演的最小工具集。

核心约定
--------
- 数据: cells x bins 的矩阵 X（copykit 是分段 ratio，二倍体 ≈ 1.0）
- 克隆: 对细胞做聚类得到的 K 个簇，簇均值就是"克隆的 CN 谱"
- 伪造 bulk: y = Σ_k w_k * (该簇细胞的平均谱)，w 在单纯形上
- 反演: 只拿到 y（单个或多个样本），想恢复 w 和克隆谱
"""
import json
import os

import numpy as np


# ---------------------------------------------------------------- 数据

def load_copykit(d="data/scdna/copykit_BL1"):
    meta = json.load(open(os.path.join(d, "cells_meta.json"), encoding="utf-8"))
    n, b = meta["n_cells"], meta["n_bins"]
    m = np.fromfile(os.path.join(d, "cells_f32.bin"), dtype="<f4")
    assert m.size == n * b
    return m.reshape(n, b).astype(np.float64), meta["cells"]


def cluster_cells(X, k=3, seed=0):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
    return km.labels_, km.cluster_centers_


# ---------------------------------------------------------------- 伪造

def fabricate_from_profiles(profiles, w):
    """profiles: K x B, w: K -> 1 x B"""
    return np.asarray(w) @ np.asarray(profiles)


def fabricate_from_cells(X, labels, w, n_per_clone=None, seed=0):
    """按比例 w 从每个簇里随机抽真实细胞再平均 —— 比用簇均值更"脏"。

    w 是"组成比例"，抽到每个簇的细胞数按 w 分配。
    n_per_clone 控制总细胞数（默认每个克隆至少 40 个细胞）。
    """
    rng = np.random.default_rng(seed)
    K = int(np.max(labels)) + 1
    if n_per_clone is None:
        n_per_clone = 40
    total = int(n_per_clone * K / min(w) * max(w) * 0 + n_per_clone * K)
    counts = np.maximum(1, np.round(np.asarray(w) * total).astype(int))
    idx = []
    for k in range(K):
        pool = np.flatnonzero(labels == k)
        take = min(counts[k], len(pool))
        idx.extend(rng.choice(pool, size=take, replace=False).tolist())
    idx = np.array(idx)
    return X[idx].mean(axis=0), {"n_cells_drawn": int(len(idx)),
                                 "per_clone": counts.tolist()}


def add_noise(y, sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    return y + rng.normal(0, sigma, size=y.shape)


# ---------------------------------------------------------------- 反演

def nnls_solve(A, b, n_iter=20000, tol=1e-14):
    """极简投影梯度非负最小二乘。A: (m,n)"""
    x = np.zeros(A.shape[1])
    L = np.linalg.norm(A, 2) ** 2
    step = 1.0 / max(L, 1e-12)
    for _ in range(n_iter):
        x_new = np.maximum(0.0, x - step * (A.T @ (A @ x - b)))
        if np.max(np.abs(x_new - x)) < tol:
            return x_new
        x = x_new
    return x


def solve_weights_known_profiles(profiles, y):
    """克隆谱已知，只求 w（单纯形约束）。"""
    P = np.asarray(profiles)          # K x B
    A = P.T                           # B x K
    w = nnls_solve(A, y)
    s = w.sum()
    return (w / s if s > 0 else w), float(np.sqrt(np.mean((A @ (w / s if s > 0 else w) - y) ** 2)))


def als_nmf(Y, K, iters=400, seed=0, w_simplex=True):
    """Y (S x B) ≈ W (S x K) H (K x B)，W 的行在单纯形上。

    固定 W 行和为 1 可以消掉 W/H 的尺度不定性。
    """
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y, dtype=float)
    S, B = Y.shape
    scale = Y.mean()
    H = rng.random((K, B)) * scale
    H = np.maximum(H, 1e-9)
    for _ in range(iters):
        # --- W step
        HHt = H @ H.T
        W = Y @ H.T @ np.linalg.pinv(HHt)
        W = np.maximum(W, 0.0)
        s = W.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        if w_simplex:
            W = W / s
        # --- H step
        WtW = W.T @ W + 1e-12 * np.eye(K)
        H = np.linalg.solve(WtW, W.T @ Y)
        H = np.maximum(H, 0.0)
    R = Y - W @ H
    rmse = float(np.sqrt(np.mean(R ** 2)))
    return W, H, rmse


def match_columns(W_hat, W_true):
    """把恢复的列贪心匹配到真值列，返回 (perm, 匹配后的 W, 最大绝对误差)。"""
    K = W_true.shape[1]
    used, perm = set(), []
    for j in range(K):
        best, besti = np.inf, None
        for i in range(W_hat.shape[1]):
            if i in used:
                continue
            d = np.sum(np.abs(W_hat[:, i] - W_true[:, j]))
            if d < best:
                best, besti = d, i
        used.add(besti)
        perm.append(besti)
    return perm, W_hat[:, perm]


def best_nmf(Y, K, seeds=8, iters=400):
    best = None
    for s in range(seeds):
        W, H, rmse = als_nmf(Y, K, iters=iters, seed=s)
        if best is None or rmse < best[2]:
            best = (W, H, rmse)
    return best
