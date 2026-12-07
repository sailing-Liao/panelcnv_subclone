#!/usr/bin/env python3
"""
整数约束下的伪 bulk 分解（minimal deconvolution v0.1）。

为什么必须加整数约束
--------------------
上一轮用"自由 NMF"（W、H 都连续）去做，结果不可辨识：4 个样本、K=3 时
拟合残差很小，但恢复出来的 W 和真值差 0.58。原因很朴素 —— Y = W H
在 W、H 都自由时有连续无穷多组解。真实工具（THetA / HATCHet）之所以能拆，
靠的是"每个克隆在每个区段的拷贝数必须是整数"这条硬约束。

模型
----
  y[s,b] = (1-ρ_s)·n_b + (ρ_s/2)·Σ_k w_sk·c[k,b]

  n_b   : 配对正常样本的 ratio（二倍体 ≈ 1）
  ρ_s   : 样本 s 的肿瘤纯度
  w_s   : 肿瘤内部 K 个克隆的比例（Σ_k w_sk = 1）
  c[k,b]: 克隆 k 在区段 b 的总拷贝数，**非负整数**

求解：坐标下降
  1. 固定 c，对每个样本解 NNLS 得到 u_s = ρ_s·w_s（线性）
  2. 固定 (ρ, w)，对每个区段 b 枚举整数向量 c[:,b]，取误差最小的那个

用法: python3 scripts/07_int_deconv.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bulk_lib as bl  # noqa: E402

LABEL_CACHE = "data/scdna/copykit_BL1/clusters_k3.npy"


# ---------------------------------------------------------------- 基础

def enumerate_patterns(K, cmax):
    grid = np.meshgrid(*[np.arange(cmax + 1)] * K, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=1).astype(float)  # (P,K)


def nnls(A, b, n_iter=20000, tol=1e-15):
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


# ---------------------------------------------------------------- 主算法

def fit_integer_mixture(Y, N, K, cmax=6, n_iter=120, seed=0, verbose=False,
                        init_C=None, rho0=None):
    """Y: (S,B) 伪 bulk; N: (B,) 正常对照; 返回 (rho, W, C, history)"""
    Y = np.asarray(Y, float)
    N = np.asarray(N, float)
    S, B = Y.shape
    pats = enumerate_patterns(K, cmax)        # (P,K)
    P = pats.shape[0]
    patsT = pats.T                            # (K,P)

    rng = np.random.default_rng(seed)
    if init_C is not None:
        C = np.clip(np.asarray(init_C, float), 0, cmax).copy()
    elif rho0 is not None:
        # 让第 k 个克隆从第 k 个样本"抄一份"：c_k ≈ 2N + 2(y_k-N)/ρ_k
        C = np.zeros((K, B))
        for k in range(K):
            s = k % S
            C[k] = np.round(2.0 * N + 2.0 * (Y[s] - N) / max(rho0[s], 1e-3))
        C = np.clip(C, 0, cmax)
    else:
        C = rng.integers(1, 3, size=(K, B)).astype(float)

    hist = []
    best = None
    for it in range(n_iter):
        # ---- 1) 固定 C，解 u_s = ρ_s w_s
        A = 0.5 * C.T - N[:, None]            # (B,K)
        U = np.zeros((S, K))
        for s in range(S):
            U[s] = nnls(A, Y[s] - N)
        rho = U.sum(axis=1)
        safe = np.where(rho > 1e-9, rho, 1.0)
        W = U / safe[:, None]

        # ---- 2) 固定 ρ,W，逐区段枚举整数向量
        base = Y - (1.0 - rho)[:, None] * N[None, :]      # (S,B)
        M = (rho[:, None] / 2.0) * (W @ patsT)            # (S,P)
        G = base.T @ M                                    # (B,P)
        M2 = (M ** 2).sum(axis=0)                         # (P,)
        idx = np.argmax(2.0 * G - M2[None, :], axis=1)    # (B,)
        C_new = patsT[:, idx]                             # (K,B)

        pred = (1.0 - rho)[:, None] * N[None, :] + \
               (rho[:, None] / 2.0) * (W @ C_new)
        rms = float(np.sqrt(np.mean((Y - pred) ** 2)))
        hist.append(rms)
        changed = int(np.sum(np.any(C_new != C, axis=0)))
        C = C_new
        if best is None or rms < best["rms"] - 1e-15:
            best = {"rho": rho.copy(), "W": W.copy(), "C": C_new.copy(),
                    "rms": rms}
        if verbose and (it % 20 == 0 or it == n_iter - 1):
            print(f"    it{it:3d} rms={rms:.5f} changed_bins={changed}")
        if it > 3 and changed == 0:
            break

    return {"rho": best["rho"], "W": best["W"], "C": best["C"],
            "rms": best["rms"], "hist": hist, "n_iter_run": it + 1}


def fit_multi(Y, N, K, seeds=8, cmax=6, n_iter=120, rho_grid=None, verbose=False):
    """多种初始化：样本抄写 + 随机；取 RMS 最小的解。"""
    S = Y.shape[0]
    cands = []
    if rho_grid is None:
        rho_grid = [np.full(S, 0.3), np.full(S, 0.5), np.full(S, 0.7)]
    for r0 in rho_grid:
        for s in range(max(2, seeds // len(rho_grid))):
            cands.append(dict(rho0=np.roll(r0, s)))
    for s in range(seeds):
        cands.append(dict(seed=s))
    best = None
    for c in cands:
        r = fit_integer_mixture(Y, N, K, cmax=cmax, n_iter=n_iter,
                                verbose=verbose, **c)
        if best is None or r["rms"] < best["rms"]:
            best = r
    return best


def match(W_hat, W_true):
    K = W_true.shape[1]
    used, perm = set(), []
    for j in range(K):
        cand = [i for i in range(W_hat.shape[1]) if i not in used]
        d = [np.sum(np.abs(W_hat[:, i] - W_true[:, j])) for i in cand]
        besti = cand[int(np.argmin(d))]
        used.add(besti)
        perm.append(besti)
    return perm


# ---------------------------------------------------------------- 合成数据测试

def synth_case(seed=0, K=3, B=4000, S=3, rho_true=(0.4, 0.6, 0.5)):
    rng = np.random.default_rng(seed)
    # 每个克隆 4 段事件，CN 在 {0,1,2,3,4} 里跳
    C = np.full((K, B), 2.0)
    for k in range(K):
        cuts = np.sort(rng.choice(np.arange(50, B - 50), size=4, replace=False))
        cuts = np.r_[0, cuts, B]
        for i in range(len(cuts) - 1):
            C[k, cuts[i]:cuts[i + 1]] = rng.integers(0, 5)
    rho = np.asarray(rho_true, float)
    W = np.zeros((S, K))
    for s in range(S):
        W[s] = rng.dirichlet(np.ones(K) * 1.5)
    N = np.ones(B)
    Y = np.vstack([(1 - rho[s]) * N + (rho[s] / 2) * (W[s] @ C) for s in range(S)])
    return Y, N, rho, W, C


def run_synth():
    print("=" * 74)
    print("T1  合成整数 CN：能不能同时恢复 ρ、w、C")
    print("=" * 74)
    Y, N, rho, W, C = synth_case(seed=3)
    S, B = Y.shape
    K = C.shape[0]
    print(f"  S={S} samples, B={B} bins, K={K}; rho_true={np.round(rho,3)}")
    r = fit_multi(Y, N, K, seeds=10, cmax=5, n_iter=150)
    perm = match(r["W"], W)
    Wh, Ch = r["W"][:, perm], r["C"][perm]
    print(f"  rho_hat   = {np.round(r['rho'],4)}   (true {np.round(rho,4)})")
    print(f"  w_hat     = \n{np.round(Wh,4)}")
    print(f"  max|w-w|  = {np.max(np.abs(Wh-W)):.2e}")
    print(f"  C 逐元素完全一致: {np.array_equal(Ch, C)}  "
          f"(不一致的 bin 比例 {np.mean(np.any(Ch!=C,axis=0))*100:.2f}%)")
    print(f"  重建 RMS  = {r['rms']:.2e}   迭代 {r['n_iter_run']}")
    return {"rho_hat": r['rho'].tolist(), "rho_true": rho.tolist(),
            "max_w_err": float(np.max(np.abs(Wh - W))),
            "C_exact": bool(np.array_equal(Ch, C)),
            "rms": r['rms']}


# ---------------------------------------------------------------- copykit 测试

def get_clusters(X, k=3):
    labels = np.load(LABEL_CACHE)
    prof = np.vstack([X[labels == i].mean(axis=0) for i in range(k)])
    return labels, prof


def run_copykit():
    print("\n" + "=" * 74)
    print("T2  copykit 真实 scDNA：伪 bulk + 配对正常对照")
    print("=" * 74)
    X, _ = bl.load_copykit()
    labels, prof = get_clusters(X)
    B = X.shape[1]
    print(f"  {X.shape[0]} cells x {B} bins, 簇大小 {np.bincount(labels).tolist()}")

    # 把克隆谱投影到整数 CN 网格（ratio -> CN，二倍体=2）
    C_est = np.round(2.0 * prof)
    fit_err = [float(np.sqrt(np.mean((C_est[k] / 2.0 - prof[k]) ** 2))) for k in range(3)]
    print(f"  把簇均值 snap 到整数 CN 的误差 = {[f'{e:.3f}' for e in fit_err]}")
    print(f"  (copykit 的 ratio 不是干净整数，snap 有 % 的 bin 会偏)"
          .replace("%", f"{np.mean(np.abs(C_est/2-prof)>0.1)*100:.1f}%"))

    W_true = np.array([[0.50, 0.30, 0.20],
                       [0.25, 0.50, 0.25],
                       [0.10, 0.20, 0.70]])
    rho_true = np.array([0.35, 0.55, 0.70])
    N = 1.0 + np.random.default_rng(7).normal(0, 0.02, B)

    Y = []
    for s in range(3):
        yt, _, _ = build_pb(X, labels, W_true[s], rho_true[s], seed=300 + s)
        Y.append(yt)
    Y = np.vstack(Y)

    r = fit_multi(Y, N, 3, seeds=10, cmax=6, n_iter=100)
    perm = match(r["W"], W_true)
    Wh = r["W"][:, perm]
    print(f"  rho_hat = {np.round(r['rho'],3)}   (true {np.round(rho_true,3)})")
    print(f"  w_hat   = \n{np.round(Wh,3)}")
    print(f"  w_true  = \n{np.round(W_true,3)}")
    print(f"  max|w-w_true| = {np.max(np.abs(Wh-W_true)):.3f}")
    print(f"  重建 RMS = {r['rms']:.2e}")
    return {"rho_hat": r['rho'].tolist(), "rho_true": rho_true.tolist(),
            "W_hat": Wh.tolist(), "W_true": W_true.tolist(),
            "max_w_err": float(np.max(np.abs(Wh - W_true))),
            "rms": r['rms'],
            "snap_err": fit_err}


def build_pb(X, labels, w, rho, n_tumor=300, jitter=0.01, sigma_norm=0.03, seed=0):
    """和 06 脚本一致的伪 bulk 构造（复制过来避免互相 import）。"""
    rng = np.random.default_rng(seed)
    n_norm = int(round(n_tumor * (1 - rho) / rho)) if rho < 1 else 0
    K = len(w)
    counts = np.maximum(1, np.round(np.asarray(w) * n_tumor).astype(int))
    rows = []
    for k in range(K):
        pool = np.flatnonzero(labels == k)
        idx = rng.choice(pool, size=counts[k], replace=True)
        chunk = X[idx].copy()
        if jitter > 0:
            chunk += rng.normal(0.0, jitter, size=chunk.shape)
        rows.append(chunk)
    tumor = np.vstack(rows)
    if n_norm > 0:
        normal = 1.0 + rng.normal(0.0, sigma_norm, size=(n_norm, X.shape[1]))
        allcells = np.vstack([normal, tumor])
    else:
        allcells = tumor
    return allcells.mean(axis=0), None, None


def main():
    os.makedirs("results", exist_ok=True)
    out = {}
    out["T1_synthetic"] = run_synth()
    out["T2_copykit"] = run_copykit()
    json.dump(out, open("results/int_deconv_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/int_deconv_results.json")


if __name__ == "__main__":
    main()
