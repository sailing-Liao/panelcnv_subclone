#!/usr/bin/env python3
"""
一条命令验证整条流水线（给"完成"下定义用）。

用法: /root/miniconda3/bin/python scripts/00_verify_all.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46s} {detail}")


def main():
    os.chdir(ROOT)

    # ---------------------------------------------------------------- 数据
    print("\n1) 数据资产")
    p = "data/scdna/copykit_BL1/cells_f32.bin"
    meta = json.load(open("data/scdna/copykit_BL1/cells_meta.json", encoding="utf-8"))
    ok = os.path.exists(p) and os.path.getsize(p) == meta["n_cells"] * meta["n_bins"] * 4
    check("copykit 矩阵完整", ok, f"{meta['n_cells']}x{meta['n_bins']}")

    p2 = "data/scdna/rccae_10x_chr123/counts.npz"
    d = np.load(p2)
    check("rcCAE 矩阵存在", d["counts"].shape == (1380, 500),
          f"counts{d['counts'].shape} (bins x cells)")

    check("v0.1 模型文件存在", os.path.exists("data/sim_v0.1/model.json"))

    # ---------------------------------------------------------------- v0.1
    print("\n2) v0.1 模拟模型（对话里那套）")
    spec = json.load(open("data/sim_v0.1/model.json", encoding="utf-8"))
    groups = spec["cell_groups"]
    scale = spec["scale"]
    p_ = np.array([spec["proportions_sample"][g] for g in groups])
    ok = True
    for gname, want in {"g1": 1.712, "g2": 2.320, "g3": 1.976, "g4": 2.0}.items():
        g = spec["genes"][gname]
        C = np.array([g["genotypes"][x] for x in groups], float)
        cn = scale * (p_ @ C.astype(float)).sum() / scale
        cn = (p_ @ C).sum()
        ok &= abs(cn - want) < 1e-9
    check("g1-g4 平均 CN 复算一致", ok, "1.712 / 2.320 / 1.976 / 2.000")

    # ---------------------------------------------------------------- 主流水线
    print("\n3) 主流水线：scDNA -> 克隆库 -> 伪 bulk -> NNLS")
    import bulk_lib as bl
    from importlib.machinery import SourceFileLoader
    pipe = SourceFileLoader("pipe", "scripts/10_pipeline.py").load_module()

    X, _ = bl.load_copykit()
    labels = np.load("data/scdna/copykit_BL1/clusters_k3.npy")
    lib = np.vstack([X[labels == i].mean(axis=0) for i in range(3)])

    rng = np.random.default_rng(2024)
    Wt = np.array([[0.55, 0.30, 0.15]])
    rho_t = np.array([0.45])
    y = pipe.build_pb(X, labels, Wt[0], rho_t[0], seed=12345)
    N = 1.0 + np.random.default_rng(999).normal(0, 0.02, X.shape[1])
    rho_h, W_h, rms = pipe.estimate(N, y, lib, cn_scale=1.0)
    perm = pipe.match(W_h, Wt)
    e_w = float(np.max(np.abs(W_h[:, perm] - Wt)))
    e_r = float(np.max(np.abs(rho_h - rho_t)))
    check("单个伪 bulk 恢复 ρ", e_r < 0.02, f"err={e_r:.4f}")
    check("单个伪 bulk 恢复 w", e_w < 0.05, f"err={e_w:.4f}")
    check("重建残差", rms < 0.05, f"RMS={rms:.4f}")

    # ---------------------------------------------------------------- 统计
    print("\n4) 多场景统计（来自 results/pipeline_results.json）")
    if os.path.exists("results/pipeline_results.json"):
        pr = json.load(open("results/pipeline_results.json"))
        for key, thr_w, thr_r in (("copykit", 0.05, 0.02),
                                  ("copykit_low_purity", 0.10, 0.02),
                                  ("rccae", 0.05, 0.02)):
            if key not in pr:
                continue
            r = pr[key]
            check(f"{key}: w 误差中位 < {thr_w}",
                  r["w_err_median"] < thr_w,
                  f"{r['w_err_median']:.4f} (p90 {r['w_err_p90']:.3f})")
            check(f"{key}: ρ 误差中位 < {thr_r}",
                  r["rho_err_median"] < thr_r, f"{r['rho_err_median']:.4f}")
    else:
        check("pipeline_results.json 存在", False)

    # ---------------------------------------------------------------- 不可辨识
    print("\n5) 不可辨识性（构造性证明）")
    if os.path.exists("results/identifiability.json"):
        idr = json.load(open("results/identifiability.json"))
        check("ρ 减半 + C->2C-2 给出相同观测",
              idr["max_dev_flat_normal"] < 1e-12,
              f"max|Δ|={idr['max_dev_flat_normal']:.2e}")
        check("正常基线非均匀时简并被打破",
              idr["max_dev_varying_normal"] > 1e-3,
              f"max|Δ|={idr['max_dev_varying_normal']:.2e}")
    else:
        check("identifiability.json 存在", False)

    # ---------------------------------------------------------------- 汇总
    n_ok = sum(1 for _, ok, _ in CHECKS if ok)
    print("\n" + "=" * 70)
    print(f"RESULT: {n_ok}/{len(CHECKS)} checks passed")
    print("=" * 70)
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
