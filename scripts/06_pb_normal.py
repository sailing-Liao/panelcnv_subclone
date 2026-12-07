#!/usr/bin/env python3
"""
含"正常对照"的伪 bulk 反演实验。

真实流程是：肿瘤样本 + 配对正常样本 -> 先扣掉正常 -> 剩下的里面再拆亚克隆。
这里就按这个流程走：

  1. 正常细胞   = 全 1.0（二倍体基线）+ 噪声
  2. 肿瘤细胞   = copykit 里按 w 抽的真实细胞（可以重复抽、加扰动）
  3. 伪 bulk    = 正常细胞 + 肿瘤细胞 的等权平均；purity 由细胞数决定
  4. 反演       = 只拿到 伪bulk + 正常对照，把 (1-ρ, w) 拆回来

实验
  E1  ρ=1（无正常污染）：多样本 ALS 恢复组成比例 —— 基线
  E2  ρ=0.4 且 ρ 已知：扣正常后恢复 w
  E3  ρ 未知：网格搜索，看 ρ 能不能定出来（预期：钉不住）
  E4  纯合成整数 CN：镜像简并 + 整数约束如何救回 ρ

用法: python3 scripts/06_pb_normal.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bulk_lib as bl  # noqa: E402

LABEL_CACHE = "data/scdna/copykit_BL1/clusters_k3.npy"
N_BINS = 11268


# ------------------------------------------------------------------ 工具

def get_clusters(X, k=3):
    if os.path.exists(LABEL_CACHE):
        labels = np.load(LABEL_CACHE)
        if len(labels) == X.shape[0]:
            prof = np.vstack([X[labels == i].mean(axis=0) for i in range(k)])
            return labels, prof
    labels, prof = bl.cluster_cells(X, k=k, seed=0)
    np.save(LABEL_CACHE, labels)
    return labels, prof


def normal_pool(n_cells, n_bins, sigma=0.03, seed=0):
    """合成正常细胞的 ratio 谱：1.0 + 噪声（二倍体）。"""
    rng = np.random.default_rng(seed)
    return 1.0 + rng.normal(0.0, sigma, size=(n_cells, n_bins))


def build_pseudo_bulk(X, labels, w, rho, n_tumor=300, jitter=0.0,
                      sigma_norm=0.03, seed=0):
    """按给定 purity 和克隆组成造一个伪 bulk。

    rho    : 肿瘤细胞占全部细胞的比例（purity）
    w      : K 维，肿瘤内部各克隆的细胞比例（和为 1）
    jitter : 给每个抽到的细胞加的高斯扰动（模拟同一克隆内部的异质性/噪声）
    """
    rng = np.random.default_rng(seed)
    n_norm = int(round(n_tumor * (1 - rho) / rho)) if rho < 1 else 0
    K = len(w)
    counts = np.maximum(1, np.round(np.asarray(w) * n_tumor).astype(int))
    rows = []
    for k in range(K):
        pool = np.flatnonzero(labels == k)
        take = counts[k]
        idx = rng.choice(pool, size=take, replace=True)  # 允许重复抽同一细胞
        chunk = X[idx].copy()
        if jitter > 0:
            chunk += rng.normal(0.0, jitter, size=chunk.shape)
        rows.append(chunk)
    tumor = np.vstack(rows)
    if n_norm > 0:
        normal = normal_pool(n_norm, X.shape[1], sigma=sigma_norm, seed=seed + 7)
        allcells = np.vstack([normal, tumor])
    else:
        normal = None
        allcells = tumor
    y = allcells.mean(axis=0)
    truth = {
        "rho": n_tumor / (n_tumor + n_norm),
        "w": (counts / counts.sum()).tolist(),
        "n_tumor_cells": int(n_tumor),
        "n_normal_cells": int(n_norm),
        "n_total": int(allcells.shape[0]),
    }
    return y, normal, truth


def normal_reference(n_bins=N_BINS, sigma=0.03, seed=999):
    """配对正常样本的 bulk 谱（独立测序，所以噪声独立）。"""
    rng = np.random.default_rng(seed)
    return 1.0 + rng.normal(0.0, sigma, size=n_bins)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def int_score(prof, grid=0.5):
    d = np.abs(prof / grid - np.round(prof / grid)) * grid
    return float(np.mean(d))


# ------------------------------------------------------------------ 实验

def main():
    os.makedirs("results", exist_ok=True)
    X, _ = bl.load_copykit()
    labels, prof = get_clusters(X, k=3)
    print(f"数据 {X.shape[0]} cells x {X.shape[1]} bins, 3 个克隆 "
          f"(簇大小 {np.bincount(labels).tolist()})\n")
    res = {}

    W_TRUE = np.array([[0.50, 0.30, 0.20],
                       [0.20, 0.20, 0.60],
                       [0.70, 0.25, 0.05],
                       [0.10, 0.45, 0.45]])

    # ---------------------------------------------------------------- E1
    print("=" * 74)
    print("E1  ρ=1（没有正常细胞），4 个伪 bulk，克隆谱未知")
    print("=" * 74)
    Y, truths = [], []
    for s, w in enumerate(W_TRUE):
        y, _, t = build_pseudo_bulk(X, labels, w, rho=1.0, n_tumor=300,
                                    jitter=0.01, seed=10 + s)
        Y.append(y); truths.append(t)
    Y = np.vstack(Y)
    e1 = []
    for K in range(1, 6):
        W, H, r = bl.best_nmf(Y, K, seeds=8, iters=400)
        line = f"  K={K}  RMSE={r:.3e}"
        if K == 3:
            perm, Wm = bl.match_columns(W, W_TRUE)
            err = float(np.max(np.abs(Wm - W_TRUE)))
            line += f"   max|W-W_true|={err:.2e}"
            e1_W = Wm
        e1.append({"K": K, "rmse": r})
        print(line)
    print(f"  真值 w 第一行 {W_TRUE[0]} -> 恢复 {np.round(e1_W[0], 4)}")
    res["E1_rho1"] = {"W_true": W_TRUE.tolist(), "W_hat": e1_W.tolist(),
                      "max_err": float(np.max(np.abs(e1_W - W_TRUE))),
                      "per_K": e1}

    # ---------------------------------------------------------------- E2
    print("\n" + "=" * 74)
    print("E2  ρ=0.4，正常对照已知（配对样本），扣掉正常后恢复 w")
    print("=" * 74)
    RHO = 0.4
    Nref = normal_reference()
    Y2, truths2 = [], []
    for s, w in enumerate(W_TRUE):
        y, _, t = build_pseudo_bulk(X, labels, w, rho=RHO, n_tumor=300,
                                    jitter=0.01, seed=200 + s)
        Y2.append(y); truths2.append(t)
    Y2 = np.vstack(Y2)
    # 只看肿瘤部分
    Yt = (Y2 - (1 - RHO) * Nref[None, :]) / RHO
    print(f"  扣正常后的平均比值 = {Yt.mean():.4f}（应接近 1，因为各克隆谱均值=1）")
    e2 = []
    for K in range(1, 6):
        W, H, r = bl.best_nmf(Yt, K, seeds=8, iters=400)
        line = f"  K={K}  RMSE={r:.3e}"
        if K == 3:
            perm, Wm = bl.match_columns(W, W_TRUE)
            err = float(np.max(np.abs(Wm - W_TRUE)))
            line += f"   max|W-W_true|={err:.2e}"
            e2_W = Wm
            e2_H = H[perm]
        e2.append({"K": K, "rmse": r})
        print(line)
    prof_err = [rmse(e2_H[k], prof[k]) for k in range(3)]
    print(f"  克隆谱 RMSE vs 真值 = {[f'{x:.3f}' for x in prof_err]}")
    res["E2_rho04_known_rho"] = {"rho": RHO, "W_hat": e2_W.tolist(),
                                 "max_err": float(np.max(np.abs(e2_W - W_TRUE))),
                                 "profile_rmse": prof_err, "per_K": e2}

    # ---------------------------------------------------------------- E3
    print("\n" + "=" * 74)
    print("E3  ρ 未知：在 ρ 网格上滑一遍，看 ρ 和 w 能不能同时定出来")
    print("=" * 74)
    # 用 E1 的 4 个"纯肿瘤"样本 + 各自的正常污染，构造不同 ρ
    RHO_T = 0.4
    grid = np.arange(0.15, 1.01, 0.05)
    rows = []
    print(f"  {'rho_assumed':>11s} {'实际残差RMSE':>14s} {'恢复w(前3位)':>28s} {'整数度':>10s}")
    for r in grid:
        Yg = (Y2 - (1 - r) * Nref[None, :]) / r
        W, H, _ = bl.best_nmf(Yg, 3, seeds=6, iters=300)
        fit = float(np.sqrt(np.mean((Y2 - ((1 - r) * Nref[None, :] + r * (W @ H))) ** 2)))
        perm, Wm = bl.match_columns(W, W_TRUE)
        Hm = H[perm]
        isc = float(np.mean([int_score(Hm[k]) for k in range(3)]))
        rows.append({"rho": float(r), "fit_rmse": fit,
                     "w": Wm[0].tolist(), "int_score": isc})
        print(f"  {r:11.2f} {fit:14.3e} {np.round(Wm[0],3).tolist()!s:>28s} {isc:10.4f}")
    fits = np.array([x["fit_rmse"] for x in rows])
    print(f"  最小残差出现在 ρ={grid[np.argmin(fits)]:.2f}（真值 {RHO_T:.2f}）")
    res["E3_unknown_rho"] = {"rho_true": RHO_T, "grid": rows,
                             "best_rho": float(grid[np.argmin(fits)])}

    # ---------------------------------------------------------------- E4
    print("\n" + "=" * 74)
    print("E4  合成整数 CN：镜像简并，以及整数性能不能把 ρ 钉住")
    print("=" * 74)
    nb = 2000
    # 镜像对：c1 + c2 ≡ 4（正常二倍体），任何 50:50 混合都是常数
    c1 = np.full(nb, 2.0); c1[:600] = 1.0; c1[600:1200] = 0.0
    c2 = np.full(nb, 2.0); c2[:600] = 3.0; c2[600:1200] = 4.0
    print(f"  镜像关系 max|c1+c2-4| = {np.max(np.abs(c1 + c2 - 4)):.1f}")
    print(f"  50:50 混合后的取值集合 = {np.unique(0.5*c1 + 0.5*c2)} "
          f"<- 与正常二倍体常数无法区分（这就是 v0.1 里 CN1+CN3 -> CN2 的同一个坑）")
    for rho in (0.4,):
        y = (1 - rho) * 2.0 + rho * (0.5 * c1 + 0.5 * c2)
        print(f"  ρ={rho} 时整条伪 bulk 的取值集合 = {np.unique(np.round(y, 6))}")

    # 非镜像：两个样本、两个克隆，靠组件"必须是整数"来选 ρ
    d1 = np.full(nb, 2.0); d1[:700] = 1.0
    d2 = np.full(nb, 2.0); d2[700:] = 3.0
    P2 = np.vstack([d1, d2])
    W2 = np.array([[0.6, 0.4], [0.3, 0.7]])
    rho_true = 0.5
    Y_obs = np.vstack([(1 - rho_true) * 2.0 + rho_true * (w @ P2) for w in W2])

    print("\n  非镜像例子（克隆谱含 CN 1/2 与 CN 2/3），两个样本，K=2：")
    print(f"  {'rho_assumed':>11s} {'组件整数度':>12s} {'恢复w':>22s}")
    hits = []
    for r in np.arange(0.20, 1.001, 0.02):
        Yt_ = (Y_obs - (1 - r) * 2.0) / r
        W, H, _ = bl.best_nmf(Yt_, 2, seeds=6, iters=300)
        isc = float(np.mean([int_score(H[k], grid=1.0) for k in range(2)]))
        if isc < 0.02:
            hits.append(float(r))
        if abs(r - 0.5) < 0.021 or isc < 0.02:
            print(f"  {r:11.2f} {isc:12.4f} {np.round(W[0],3).tolist()!s:>22s}")
    print(f"\n  组件接近整数（<0.02 偏差）的 ρ 假设 = {np.round(hits,2).tolist() if hits else '无'}")
    print(f"  真值 ρ = {rho_true}  '-> 只要存在非镜像的 CN 事件，整数性就能把 ρ 钉住")
    res["E4_integer"] = {"mirror_flat": True, "rho_hits": hits,
                         "rho_identified": bool(hits)}

    json.dump(res, open("results/pb_normal_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/pb_normal_results.json")


if __name__ == "__main__":
    main()
