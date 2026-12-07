#!/usr/bin/env python3
"""
最小可行分解：**候选克隆库已知**时，一次非负最小二乘就能把 (purity, 组成比例) 解出来。

模型
----
  y[s,b] = (1-ρ_s)·n_b + (ρ_s/2)·Σ_k w_sk·c[k,b]

  n_b   : 配对正常样本的 ratio（二倍体 ≈ 1）
  ρ_s   : 样本 s 的肿瘤纯度
  w_s   : 肿瘤内部 K 个克隆的比例，Σ_k w_sk = 1
  c[k,b]: 克隆 k 在区段 b 的拷贝数（来自 scDNA 聚类）

令 u_s = ρ_s · w_s，则
  y_s - n = [(1/2)Cᵀ - n·1ᵀ] u_s
是**关于 u_s 的线性方程**，且 u_s ≥ 0。解出 u_s 之后：
  ρ_s = Σ_k u_sk ,  w_s = u_s / ρ_s
=> 纯度不用单独估，它天然落在 u 的和里。

用法: python3 scripts/08_deconv.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bulk_lib as bl  # noqa: E402

LABEL_CACHE = "data/scdna/copykit_BL1/clusters_k3.npy"


def nnls(A, b, n_iter=30000, tol=1e-15):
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


def estimate(N, Y, C, cn_scale=2.0):
    """N:(B,) 正常对照; Y:(S,B) 伪bulk; C:(K,B) 克隆库 -> rho(S,), W(S,K)

    cn_scale=2  时 C 是整数拷贝数（模型里除以 2 变成 ratio）
    cn_scale=1  时 C 本身已经是 ratio
    """
    Y = np.asarray(Y, float); N = np.asarray(N, float); C = np.asarray(C, float)
    A = (1.0 / cn_scale) * C.T - N[:, None]      # (B,K)
    S = Y.shape[0]
    U = np.zeros((S, C.shape[0]))
    for s in range(S):
        U[s] = nnls(A, Y[s] - N)
    rho = U.sum(axis=1)
    W = U / np.where(rho > 1e-12, rho, 1.0)[:, None]
    pred = (1 - rho)[:, None] * N[None, :] + (rho[:, None] / cn_scale) * (W @ C)
    rms = float(np.sqrt(np.mean((Y - pred) ** 2)))
    return rho, W, rms, pred


def match(W_hat, W_true):
    K = W_true.shape[1]
    used, perm = set(), []
    for j in range(K):
        cand = [i for i in range(K) if i not in used]
        d = [np.sum(np.abs(W_hat[:, i] - W_true[:, j])) for i in cand]
        b = cand[int(np.argmin(d))]
        used.add(b); perm.append(b)
    return perm


def build_pb(X, labels, w, rho, n_tumor=300, jitter=0.01, sigma_norm=0.03, seed=0):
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
    normal = 1.0 + rng.normal(0.0, sigma_norm, size=(n_norm, X.shape[1])) if n_norm else None
    allc = np.vstack([normal, tumor]) if n_norm else tumor
    return allc.mean(axis=0), (n_tumor / (n_tumor + n_norm))


def synth(seed=0, K=3, B=4000, S=3, rho=(0.4, 0.6, 0.5)):
    rng = np.random.default_rng(seed)
    C = np.full((K, B), 2.0)
    for k in range(K):
        cuts = np.r_[0, np.sort(rng.choice(np.arange(50, B - 50), 4, replace=False)), B]
        for i in range(len(cuts) - 1):
            C[k, cuts[i]:cuts[i + 1]] = rng.integers(0, 5)
    W = np.vstack([rng.dirichlet(np.ones(K) * 1.5) for _ in range(S)])
    rho = np.asarray(rho, float)
    N = np.ones(B)
    Y = np.vstack([(1 - rho[s]) * N + (rho[s] / 2) * (W[s] @ C) for s in range(S)])
    return Y, N, rho, W, C


def run_A(out):
    print("=" * 76)
    print("A  合成整数 CN + 克隆库已知（无噪声）：能否一次解出 ρ 和 w")
    print("=" * 76)
    Y, N, rho, W, C = synth(seed=3)
    rho_hat, W_hat, rms, _ = estimate(N, Y, C)
    perm = match(W_hat, W)
    Wh = W_hat[:, perm]
    print(f"  ρ 真值 {np.round(rho,4)}\n  ρ 估计 {np.round(rho_hat,4)}")
    print(f"  w 真值\n{np.round(W,4)}\n  w 估计\n{np.round(Wh,4)}")
    print(f"  max|ρ-ρ| = {np.max(np.abs(rho_hat-rho)):.2e}   "
          f"max|w-w| = {np.max(np.abs(Wh-W)):.2e}   重建 RMS = {rms:.2e}")
    out["A_synthetic_clean"] = {"rho_true": rho.tolist(), "rho_hat": rho_hat.tolist(),
                                "max_rho_err": float(np.max(np.abs(rho_hat - rho))),
                                "max_w_err": float(np.max(np.abs(Wh - W))),
                                "rms": rms}


def run_B(out):
    print("\n" + "=" * 76)
    print("B  同样的数据 + 噪声（σ=0.02），看退化多少")
    print("=" * 76)
    Y, N, rho, W, C = synth(seed=11)
    rng = np.random.default_rng(0)
    rows = []
    for sigma in (0.0, 0.01, 0.02, 0.05):
        Yn = Y + rng.normal(0, sigma, Y.shape)
        rho_hat, W_hat, rms, _ = estimate(N, Yn, C)
        perm = match(W_hat, W); Wh = W_hat[:, perm]
        e_w = float(np.max(np.abs(Wh - W))); e_r = float(np.max(np.abs(rho_hat - rho)))
        rows.append({"sigma": sigma, "max_rho_err": e_r, "max_w_err": e_w, "rms": rms})
        print(f"  σ={sigma:4.2f}  max|ρ err|={e_r:8.2e}  max|w err|={e_w:8.2e}  RMS={rms:.2e}")
    out["B_noise"] = rows


def run_C(out):
    print("\n" + "=" * 76)
    print("C  copykit 真实 scDNA：克隆库=簇均值（连续 ratio），伪 bulk 含正常对照")
    print("=" * 76)
    X, _ = bl.load_copykit()
    labels = np.load(LABEL_CACHE)
    prof = np.vstack([X[labels == i].mean(axis=0) for i in range(3)])
    W_true = np.array([[0.50, 0.30, 0.20],
                       [0.25, 0.50, 0.25],
                       [0.10, 0.20, 0.70]])
    rho_true = np.array([0.35, 0.55, 0.70])
    rng = np.random.default_rng(7)
    N = 1.0 + rng.normal(0, 0.02, X.shape[1])
    Y, rhos = [], []
    for s in range(3):
        y, r = build_pb(X, labels, W_true[s], rho_true[s], seed=300 + s)
        Y.append(y); rhos.append(r)
    Y = np.vstack(Y)
    rho_hat, W_hat, rms, _ = estimate(N, Y, prof, cn_scale=1.0)
    perm = match(W_hat, W_true); Wh = W_hat[:, perm]
    print(f"  ρ 真值 {np.round(rho_true,3)}\n  ρ 估计 {np.round(rho_hat,3)}")
    print(f"  w 估计\n{np.round(Wh,3)}\n  w 真值\n{np.round(W_true,3)}")
    print(f"  max|ρ err| = {np.max(np.abs(rho_hat-rho_true)):.3f}   "
          f"max|w err| = {np.max(np.abs(Wh-W_true)):.3f}   重建 RMS = {rms:.2e}")
    out["C_copykit"] = {"rho_true": rho_true.tolist(), "rho_hat": rho_hat.tolist(),
                        "W_hat": Wh.tolist(), "W_true": W_true.tolist(),
                        "max_rho_err": float(np.max(np.abs(rho_hat - rho_true))),
                        "max_w_err": float(np.max(np.abs(Wh - W_true))),
                        "rms": rms}

    print("\n  同样的数据，但克隆库换成 round(2*簇均值) 的整数 CN：")
    Cint = np.round(2.0 * prof)
    rho2, W2, rms2, _ = estimate(N, Y, Cint, cn_scale=2.0)
    perm2 = match(W2, W_true); W2h = W2[:, perm2]
    print(f"  ρ 估计 {np.round(rho2,3)}  max|ρ err|={np.max(np.abs(rho2-rho_true)):.3f}"
          f"  max|w err|={np.max(np.abs(W2h-W_true)):.3f}  RMS={rms2:.2e}")
    out["C_copykit_integer"] = {"rho_hat": rho2.tolist(),
                                "max_rho_err": float(np.max(np.abs(rho2 - rho_true))),
                                "max_w_err": float(np.max(np.abs(W2h - W_true))),
                                "rms": rms2}
    return prof, X, labels


def run_D(out, prof, X, labels):
    print("\n" + "=" * 76)
    print("D  克隆库本身有误差：给库加不同幅度的高斯误差，看 w 退化多少")
    print("=" * 76)
    W_true = np.array([[0.50, 0.30, 0.20],
                       [0.25, 0.50, 0.25],
                       [0.10, 0.20, 0.70]])
    rho_true = np.array([0.35, 0.55, 0.70])
    rngN = np.random.default_rng(7)
    N = 1.0 + rngN.normal(0, 0.02, X.shape[1])
    Y = np.vstack([build_pb(X, labels, W_true[s], rho_true[s], seed=300 + s)[0]
                   for s in range(3)])
    rng = np.random.default_rng(5)
    rows = []
    for sigma in (0.0, 0.02, 0.05, 0.10, 0.20):
        Cp = prof + rng.normal(0, sigma, prof.shape)
        rho_hat, W_hat, rms, _ = estimate(N, Y, Cp, cn_scale=1.0)
        perm = match(W_hat, W_true); Wh = W_hat[:, perm]
        e_w = float(np.max(np.abs(Wh - W_true)))
        rows.append({"lib_sigma": sigma, "max_w_err": e_w,
                     "max_rho_err": float(np.max(np.abs(rho_hat - rho_true)))})
        print(f"  库噪声 σ={sigma:4.2f}  ->  max|w err|={e_w:.3f}  "
              f"max|ρ err|={np.max(np.abs(rho_hat-rho_true)):.3f}")
    out["D_library_error"] = rows


def run_E(out):
    print("\n" + "=" * 76)
    print("E  镜像简并：两个克隆互为镜像，50:50 混合 -> 与正常二倍体完全同形")
    print("=" * 76)
    B = 3000
    c1 = np.full(B, 2.0); c1[:1000] = 1.0; c1[1000:2000] = 0.0
    c2 = np.full(B, 2.0); c2[:1000] = 3.0; c2[1000:2000] = 4.0
    C = np.vstack([c1, c2])
    N = np.ones(B)
    print(f"  c1+c2 ≡ {np.unique(c1+c2)}  -> 任意 50:50 混合都是常数 2")
    Y = (0.5 * c1 + 0.5 * c2)[None, :] / 2.0   # 转成 ratio 空间
    print(f"  伪 bulk 的 ratio 取值集合 = {np.unique(Y)}，与 n_b=1 的纯正常样本无法区分")
    rho_hat, W_hat, rms, _ = estimate(N, Y, C, cn_scale=2.0)
    print(f"  强行估计: ρ={np.round(rho_hat,3)}  w={np.round(W_hat[0],3)}  RMS={rms:.2e}")
    print("  -> ρ 收缩到 0 附近，等于说'没有可分辨的肿瘤信号'；这是正确行为，不是 bug")
    out["E_mirror"] = {"rho_hat": rho_hat.tolist(), "W_hat": W_hat[0].tolist(),
                       "rms": rms}


def main():
    os.makedirs("results", exist_ok=True)
    out = {}
    run_A(out)
    run_B(out)
    prof, X, labels = run_C(out)
    run_D(out, prof, X, labels)
    run_E(out)
    json.dump(out, open("results/deconv_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/deconv_results.json")


if __name__ == "__main__":
    main()
