#!/usr/bin/env python3
"""
三步一起做（v2，修正 κ 估计 + 加速 K=3）：
  C. κ → ρ：κ 只用"树干事件"估（那些 f=1 的事件），这比联合拟合里的 κ 干净
  A. 把 BAF 通道接进联合模型，救回 CNLOH 事件
  B. K=3

统一模型（事件级）
    深度事件 :  g_e = 2^{r_e} - 1 = κ · δ_e · f_e
    CNLOH   :  g_e = (1-2p_e)/2     = κ · f_e        (取 D=2)
    f_e ∈ {1, w_1, ..., w_K}

用法: /root/miniconda3/bin/python scripts/21_full_model.py
"""
import itertools
import os

import numpy as np
import pandas as pd

CCF = "data/panel27/subclone_ccf.csv"
STATES = "data/panel27/baf_states.csv"
OUT_C = "data/panel27/C_kappa_to_rho.csv"
OUT_A = "data/panel27/A_k2_with_baf.csv"
OUT_B = "data/panel27/B_k3.csv"

TRUNK = 99


def build_events():
    C = pd.read_csv(CCF).drop_duplicates(["sample", "event"])
    S = pd.read_csv(STATES)[["sample", "event", "state", "p"]]
    M = C.merge(S, on=["sample", "event"], how="inner")
    M["g_depth"] = (2 ** M.dev - 1) / M.delta
    M["g_baf"] = (1 - 2 * M.p) / 2.0
    M["g"] = np.where(M.state == "CNLOH", M.g_baf, M.g_depth)
    M["channel"] = np.where(M.state == "CNLOH", "BAF", "depth")
    M = M[(M.delta != 0) | (M.state == "CNLOH")]
    return M


def fit_k(g, K, max_enum, w_step):
    """返回 (err, kappa, weights, lab)；lab[i] ∈ {0..K-1, TRUNK, -1}"""
    n = len(g)
    if n < K + 2:
        return None
    mx = np.max(np.abs(g))
    strong = [i for i in range(n) if abs(g[i]) > 0.6 * mx]
    weak = [i for i in range(n) if abs(g[i]) < 0.08]
    mid = [i for i in range(n) if i not in strong and i not in weak]
    if len(mid) > max_enum:
        keep = sorted(mid, key=lambda i: -abs(g[i]))[:max_enum]
        weak += [i for i in mid if i not in keep]
        mid = keep

    if K == 2:
        wgrid = [(w, 1 - w) for w in np.arange(0.05, 0.96, w_step)]
    else:
        wgrid = []
        for a in np.arange(0.05, 0.96, w_step):
            for b in np.arange(0.05, 0.96 - a, w_step):
                c = 1 - a - b
                if c >= 0.05:
                    wgrid.append((a, b, c))
    opts = list(range(K)) + [TRUNK]

    best = (np.inf, None)
    for assign in itertools.product(opts, repeat=len(mid)):
        lab = np.full(n, -1)
        for i in strong:
            lab[i] = TRUNK
        for i, a in zip(mid, assign):
            lab[i] = a
        for ws in wgrid:
            f = np.zeros(n)
            for i in range(n):
                if lab[i] == TRUNK:
                    f[i] = 1.0
                elif lab[i] >= 0:
                    f[i] = ws[lab[i]]
            use = np.where((f > 0) & (lab != -1))[0]
            if len(use) < K + 1:
                continue
            x = f[use]
            y = g[use]
            kappa = float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
            if kappa <= 0:
                continue
            err = float(np.mean((y - kappa * x) ** 2))
            if err < best[0]:
                best = (err, (kappa, ws, lab.copy(), strong, mid, weak))
    if best[1] is None:
        return None
    return best


def kappa_to_rho(kappa, cmed):
    den = 1 - kappa * (cmed - 2)
    return 2 * kappa / den if den > 0 else np.nan


def part_C(M, A):
    print("=" * 72)
    print("C. κ → ρ（κ 只由树干事件估）")
    print("=" * 72)
    rows = []
    for r in A.itertuples():
        d = M[M["sample"] == r.sample]
        lab = np.array(eval(r.lab)) if isinstance(r.lab, str) else None
        if lab is None:
            continue
        trunk = lab == TRUNK
        kappa = float(np.median(np.abs(d.g.values[trunk]))) if trunk.sum() else np.nan
        rec = dict(sample=r.sample, n_trunk=int(trunk.sum()), kappa_trunk=round(kappa, 3))
        for cmed in (2, 3, 4):
            rec[f"rho_cmed{cmed}"] = round(kappa_to_rho(kappa, cmed), 3)
        # CN=0 锚点：2^r9 = 2(1-ρ)/D, κ=ρ/D -> ρ = 2κ/(2^r9 + 2κ)
        d9 = d[d.event == "PHYS_9p21"]
        if len(d9) and np.isfinite(kappa):
            R9 = 2 ** d9.dev.iloc[0]
            rho = 2 * kappa / (R9 + 2 * kappa)
            rec["rho_anchor"] = round(rho, 3)
            D = kappa / rho if rho > 0 else np.nan
            rec["cmed_anchor"] = round((D - 2 * (1 - rho)) / rho, 2) if rho > 0 else np.nan
        rows.append(rec)
    T = pd.DataFrame(rows)
    T.to_csv(OUT_C, index=False)
    print(T.to_string(index=False))
    return T


def main():
    M = build_events()
    print(f"事件表 {len(M)} 行, 通道 {M.channel.value_counts().to_dict()}\n")

    # ---------------- A: K=2 + BAF
    print("=" * 72)
    print("A. K=2（深度 + BAF 双通道）")
    print("=" * 72)
    rows = []
    store = {}
    for s, d in M.groupby("sample"):
        r = fit_k(d.g.values.astype(float), 2, max_enum=7, w_step=0.02)
        if r is None:
            continue
        err, (kp, ws, lab, st, mid, wk) = r
        store[s] = (d, lab, ws)
        rows.append(dict(sample=s, n=len(d), n_baf=int((d.channel == "BAF").sum()),
                         kappa=round(kp, 4), w=round(min(ws), 3), err=round(err, 4),
                         lab=str(lab.tolist())))
    A = pd.DataFrame(rows).sort_values("err")
    A.to_csv(OUT_A, index=False)
    print(A.drop(columns=["lab"]).to_string(index=False))
    print(f"\n拟合误差中位 {A.err.median():.4f}")

    # ---------------- C
    T = part_C(M, A)
    print("\n三个 CN=0 样本：")
    print(T[T["sample"].isin(["PT19", "PT21", "PT25"])].to_string(index=False))

    # ---------------- B: K=3
    print("\n" + "=" * 72)
    print("B. K=3")
    print("=" * 72)
    rows = []
    for s, d in M.groupby("sample"):
        r3 = fit_k(d.g.values.astype(float), 3, max_enum=5, w_step=0.1)
        e2 = A[A["sample"] == s].err.iloc[0] if (A["sample"] == s).any() else np.nan
        if r3 is None:
            continue
        err3, (kp, ws, lab, *_ ) = r3
        rows.append(dict(sample=s, n=len(d), err_k2=round(e2, 4), err_k3=round(err3, 4),
                         improve=round(e2 / max(err3, 1e-12), 2),
                         w3=str(tuple(round(x, 2) for x in ws)),
                         kappa3=round(kp, 3)))
    B = pd.DataFrame(rows).sort_values("improve", ascending=False)
    B.to_csv(OUT_B, index=False)
    print(B.to_string(index=False))
    print(f"\nK=3 相对 K=2 的改善: 中位 {B.improve.median():.2f}x, "
          f"≥2x 的样本 {int((B.improve >= 2).sum())}/{len(B)}")


if __name__ == "__main__":
    main()
