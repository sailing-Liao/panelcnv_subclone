#!/usr/bin/env python3
"""
伪造 bulk -> 反演 -> 检查能不能把组成比例拆回来。

实验
  A  克隆谱已知，单样本：NNLS 求 w（上界）
  B  只有单个 bulk，克隆谱未知：K=1..4 的 ALS，看能不能定出 K
  C  多区域（4 个 bulk 共享同一套克隆）：ALS，看能不能恢复 W 和克隆谱
  D  镜像简并：两个克隆关于 1.0 对称，50:50 混合 = 常数 → K=1 完美拟合

用法: python3 scripts/05_fake_bulk.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bulk_lib as bl  # noqa: E402

OUT_JSON = "results/fake_bulk_results.json"


def pct(x):
    return f"{x*100:5.2f}%"


def main():
    os.makedirs("results", exist_ok=True)
    X, cells = bl.load_copykit()
    n_cells, n_bins = X.shape
    print(f"数据: {n_cells} cells x {n_bins} bins (copykit, 分段 ratio)\n")
    labels, profiles = bl.cluster_cells(X, k=3, seed=0)
    sizes = np.bincount(labels)
    print(f"聚类 K=3 -> 簇大小 {sizes.tolist()}")
    for k in range(3):
        print(f"  簇{k}: mean={profiles[k].mean():.4f} "
              f"p5={np.percentile(profiles[k],5):.3f} p95={np.percentile(profiles[k],95):.3f}")
    print()

    res = {"dataset": {"n_cells": int(n_cells), "n_bins": int(n_bins),
                       "cluster_sizes": sizes.tolist()}}

    # ---------------------------------------------------------------- A
    print("=" * 70)
    print("A  克隆谱已知 + 单样本 -> NNLS 求 w（这是上界，不是真问题）")
    print("=" * 70)
    w_true = np.array([0.5, 0.3, 0.2])
    y = bl.fabricate_from_profiles(profiles, w_true)
    w_hat, rmse = bl.solve_weights_known_profiles(profiles, y)
    print(f"  w_true = {np.round(w_true,4)}")
    print(f"  w_hat  = {np.round(w_hat,4)}   RMSE={rmse:.2e}   max|diff|={np.max(np.abs(w_hat-w_true)):.2e}")
    res["A_known_profiles"] = {"w_true": w_true.tolist(), "w_hat": w_hat.tolist(),
                               "rmse": rmse}

    # 换成"从真实细胞抽样"的 bulk（比簇均值更脏）
    y2, info = bl.fabricate_from_cells(X, labels, w_true, seed=1)
    w_hat2, rmse2 = bl.solve_weights_known_profiles(profiles, y2)
    print(f"  抽样细胞版: w_hat={np.round(w_hat2,4)} RMSE={rmse2:.2e} "
          f"(抽了 {info['n_cells_drawn']} 个细胞)")
    res["A_sampled_cells"] = {"w_hat": w_hat2.tolist(), "rmse": rmse2,
                              "n_cells_drawn": info["n_cells_drawn"]}

    # ---------------------------------------------------------------- B
    print("\n" + "=" * 70)
    print("B  只有单个 bulk、克隆谱未知 -> K=1..4")
    print("=" * 70)
    Y1 = y[None, :]
    rows_b = []
    for K in range(1, 5):
        W, H, rmse = bl.best_nmf(Y1, K, seeds=6, iters=300)
        rows_b.append({"K": K, "rmse": rmse})
        print(f"  K={K}  RMSE={rmse:.4f}  w={np.round(W[0],3)}")
    print("  -> 单样本下 K 越大 RMSE 只会更小，没有任何机制阻止它把噪声吃进克隆里")
    res["B_single_sample"] = rows_b

    # ---------------------------------------------------------------- C
    print("\n" + "=" * 70)
    print("C  多区域：4 个 bulk 共享同一套 3 个克隆")
    print("=" * 70)
    W_true = np.array([[0.50, 0.30, 0.20],
                       [0.20, 0.20, 0.60],
                       [0.70, 0.25, 0.05],
                       [0.10, 0.45, 0.45]])
    Y_list, truths = [], []
    for s, w in enumerate(W_true):
        ys, info = bl.fabricate_from_cells(X, labels, w, seed=100 + s)
        Y_list.append(ys)
    Y = np.vstack(Y_list)
    print("  w_true:")
    for w in W_true:
        print("   ", np.round(w, 3))

    rows_c = []
    for K in range(1, 6):
        W, H, rmse = bl.best_nmf(Y, K, seeds=8, iters=400)
        rows_c.append({"K": K, "rmse": rmse})
        extra = ""
        if K == 3:
            perm, Wm = bl.match_columns(W, W_true)
            err = np.max(np.abs(Wm - W_true))
            extra = f"  max|W-W_true|={err:.2e}"
        print(f"  K={K}  RMSE={rmse:.5f}{extra}")

    # 准确评估 K=3
    W3, H3, rmse3 = bl.best_nmf(Y, 3, seeds=20, iters=600)
    perm, Wm = bl.match_columns(W3, W_true)
    Hm = H3[perm]
    prof_err = [float(np.sqrt(np.mean((Hm[k] - profiles[k]) ** 2))) for k in range(3)]
    print(f"\n  K=3 恢复结果：")
    print(f"    w_hat = \n{np.round(Wm, 4)}")
    print(f"    max|W-W_true| = {np.max(np.abs(Wm-W_true)):.2e}")
    print(f"    克隆谱 RMSE vs 真值 = {[f'{e:.3f}' for e in prof_err]}")
    print(f"    重建 RMSE = {rmse3:.2e}")
    res["C_multi_sample"] = {"W_true": W_true.tolist(), "W_hat": Wm.tolist(),
                             "max_abs_err": float(np.max(np.abs(Wm - W_true))),
                             "profile_rmse": prof_err, "recon_rmse": rmse3,
                             "per_K": rows_c}

    # ---------------------------------------------------------------- D
    print("\n" + "=" * 70)
    print("D  镜像简并：克隆 A 与 B 关于 1.0 对称")
    print("=" * 70)
    A = profiles[1].copy()          # 用真实的小克隆谱
    B = 2.0 - A                     # 关于 1.0 镜像
    print(f"  0.5*A + 0.5*B 与常数 1.0 的最大偏差 = "
          f"{np.max(np.abs(0.5*A + 0.5*B - 1.0)):.2e}")

    Y_half = (0.5 * A + 0.5 * B)[None, :]
    rows_d = []
    print("\n  单样本（50:50 混合），真值 K=2：")
    for K in (1, 2):
        W, H, rmse = bl.best_nmf(Y_half, K, seeds=6, iters=300)
        rows_d.append({"case": "single_50_50", "K": K, "rmse": rmse})
        print(f"    K={K}  RMSE={rmse:.2e}")

    Y_two = np.vstack([0.5 * A + 0.5 * B, 0.7 * A + 0.3 * B])
    print("\n  两个样本（50:50 与 70:30），真值 K=2：")
    for K in (1, 2, 3):
        W, H, rmse = bl.best_nmf(Y_two, K, seeds=6, iters=300)
        rows_d.append({"case": "two_samples", "K": K, "rmse": rmse})
        note = ""
        if K == 2:
            perm, Wm = bl.match_columns(W, np.array([[0.5, 0.5], [0.7, 0.3]]))
            note = f"  w_hat={np.round(Wm,3).tolist()}"
        print(f"    K={K}  RMSE={rmse:.2e}{note}")
    res["D_mirror"] = {"mirror_identity_max_dev": float(np.max(np.abs(0.5*A+0.5*B-1.0))),
                       "runs": rows_d}

    json.dump(res, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果写入 {OUT_JSON}")


if __name__ == "__main__":
    main()
