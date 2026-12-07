#!/usr/bin/env python3
"""
GPU 版分解内核 + CPU/GPU 速度对比。

用法（miniconda base 里自带 torch 2.9.1+cu129）:
  /root/miniconda3/bin/python scripts/09_gpu_bench.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bulk_lib as bl  # noqa: E402
from importlib.machinery import SourceFileLoader  # noqa: E402

LABEL_CACHE = "data/scdna/copykit_BL1/clusters_k3.npy"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ CPU

def nnls_cpu(A, b, n_iter=30000, tol=1e-15):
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


def estimate_cpu(N, Y, C, cn_scale=1.0):
    Y = np.asarray(Y, float); N = np.asarray(N, float); C = np.asarray(C, float)
    A = (1.0 / cn_scale) * C.T - N[:, None]
    U = np.zeros((Y.shape[0], C.shape[0]))
    for s in range(Y.shape[0]):
        U[s] = nnls_cpu(A, Y[s] - N)
    rho = U.sum(1)
    return rho, U / np.where(rho > 1e-12, rho, 1.0)[:, None]


# ------------------------------------------------------------------ GPU

def nnls_gpu(A, B, n_iter=4000, tol=1e-12):
    """A:(B,K)  B:(S,B) -> U:(S,K)，投影梯度，一次解所有样本。"""
    L = torch.linalg.matrix_norm(A, 2) ** 2
    step = 1.0 / torch.clamp(L, min=1e-12)
    U = torch.zeros((B.shape[0], A.shape[1]), device=A.device, dtype=A.dtype)
    for _ in range(n_iter):
        U_new = torch.clamp(U - step * ((U @ A.T - B) @ A), min=0.0)
        if torch.max(torch.abs(U_new - U)) < tol:
            U = U_new
            break
        U = U_new
    return U


def estimate_gpu(N, Y, C, cn_scale=1.0, dtype=torch.float64):
    Nt = torch.as_tensor(N, dtype=dtype, device=DEV)
    Yt = torch.as_tensor(Y, dtype=dtype, device=DEV)
    Ct = torch.as_tensor(C, dtype=dtype, device=DEV)
    A = (1.0 / cn_scale) * Ct.T - Nt[:, None]
    U = nnls_gpu(A, Yt - Nt)
    rho = U.sum(1)
    W = U / torch.clamp(rho, min=1e-12)[:, None]
    return rho.cpu().numpy(), W.cpu().numpy(), U


# ------------------------------------------------------------------ 整数搜索

def enumerate_patterns(K, cmax):
    grid = np.meshgrid(*[np.arange(cmax + 1)] * K, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=1).astype(np.float32)


def pattern_select_cpu(Y, N, rho, W, pats):
    patsT = pats.T.astype(np.float64)
    base = Y - (1.0 - rho)[:, None] * N[None, :]
    M = (rho[:, None] / 2.0) * (W @ patsT)
    G = base.T @ M
    M2 = (M ** 2).sum(0)
    return patsT[:, np.argmax(2.0 * G - M2[None, :], axis=1)]


def pattern_select_gpu(Y, N, rho, W, pats):
    patsT = torch.as_tensor(pats.T, dtype=torch.float64, device=DEV)
    Yt = torch.as_tensor(Y, dtype=torch.float64, device=DEV)
    Nt = torch.as_tensor(N, dtype=torch.float64, device=DEV)
    rt = torch.as_tensor(rho, dtype=torch.float64, device=DEV)
    Wt = torch.as_tensor(W, dtype=torch.float64, device=DEV)
    base = Yt - (1.0 - rt)[:, None] * Nt[None, :]
    M = (rt[:, None] / 2.0) * (Wt @ patsT)
    G = base.T @ M
    M2 = (M ** 2).sum(0)
    idx = torch.argmax(2.0 * G - M2[None, :], dim=1)
    return patsT[:, idx].cpu().numpy()


# ------------------------------------------------------------------ main

def main():
    X, _ = bl.load_copykit()
    labels = np.load(LABEL_CACHE)
    prof = np.vstack([X[labels == i].mean(axis=0) for i in range(3)])
    B = X.shape[1]
    rng = np.random.default_rng(0)
    N = 1.0 + rng.normal(0, 0.02, B)

    print(f"device = {DEV}")
    print(f"torch  = {torch.__version__}")
    if DEV == "cuda":
        print(f"gpu    = {torch.cuda.get_device_name(0)}")

    # ---- 1) 估计 (rho, w)：扩大样本数看速度
    print("\n[1] 组成比例估计（一次 NNLS）")
    res = {"device": DEV, "torch": torch.__version__, "estimate": [],
          "pattern": []}
    for S in (4, 16, 64, 256):
        Ws = np.vstack([rng.dirichlet(np.ones(3)) for _ in range(S)])
        Y = np.vstack([(1 - 0.5) * N + 0.5 * (Ws[s] @ prof) for s in range(S)])
        t = time.time(); r_c, w_c = estimate_cpu(N, Y, prof); t_cpu = time.time() - t
        torch.cuda.synchronize() if DEV == "cuda" else None
        t = time.time(); r_g, w_g, _ = estimate_gpu(N, Y, prof); t_gpu = time.time() - t
        torch.cuda.synchronize() if DEV == "cuda" else None
        err = float(np.max(np.abs(w_g - w_c)))
        print(f"  S={S:4d}  cpu={t_cpu*1e3:8.2f} ms   gpu={t_gpu*1e3:8.2f} ms   "
              f"加速 {t_cpu/max(t_gpu,1e-9):6.1f}x   |w_cpu-w_gpu|={err:.2e}")
        res["estimate"].append({"S": S, "cpu_ms": t_cpu * 1e3,
                                "gpu_ms": t_gpu * 1e3,
                                "speedup": t_cpu / max(t_gpu, 1e-9),
                                "max_diff": err})

    # ---- 2) 整数模式搜索（K 越大组合爆炸，GPU 优势在这里）
    print("\n[2] 每区段的整数模式枚举（K 越大组合越多）")
    S = 8
    Ws = np.vstack([rng.dirichlet(np.ones(3)) for _ in range(S)])
    Y = np.vstack([0.5 * N + 0.5 * (Ws[s] @ prof) for s in range(S)])
    rho = np.full(S, 0.5)
    for K, cmax in ((3, 6), (4, 6), (5, 5), (6, 4)):
        pats = enumerate_patterns(K, cmax)
        Wk = np.zeros((S, K)); Wk[:, :3] = Ws; Wk[:, :1] += 1e-6
        Wk = Wk / Wk.sum(1, keepdims=True)
        t = time.time(); c_cpu = pattern_select_cpu(Y, N, rho, Wk, pats); t_cpu = time.time() - t
        torch.cuda.synchronize() if DEV == "cuda" else None
        t = time.time(); c_gpu = pattern_select_gpu(Y, N, rho, Wk, pats); t_gpu = time.time() - t
        torch.cuda.synchronize() if DEV == "cuda" else None
        same = float(np.mean(np.all(c_cpu == c_gpu, axis=0)))
        print(f"  K={K}  模式数={len(pats):6d}  cpu={t_cpu*1e3:8.1f} ms   "
              f"gpu={t_gpu*1e3:7.2f} ms   加速 {t_cpu/max(t_gpu,1e-9):6.1f}x   "
              f"两路结果一致率={same*100:.1f}%")
        res["pattern"].append({"K": K, "n_patterns": int(len(pats)),
                               "cpu_ms": t_cpu * 1e3, "gpu_ms": t_gpu * 1e3,
                               "speedup": t_cpu / max(t_gpu, 1e-9),
                               "agree": same})

    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/gpu_bench.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/gpu_bench.json")


if __name__ == "__main__":
    main()
