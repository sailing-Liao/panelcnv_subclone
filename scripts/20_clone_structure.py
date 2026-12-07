#!/usr/bin/env python3
"""
K=2 亚克隆结构：对每个样本做"事件级联合拟合 + 归属枚举"，输出克隆结构表。

模型
    d_e = κ · δ_e · f_e ,     f_e ∈ {1(共享), w(克隆1), 1-w(克隆2)}
    所有事件共享同一个 w  ← 这才是"把基因串起来"

未知量：κ（公共尺度）、w、每个事件的归属（3^m 枚举，m 用剪枝压到 ≤7）

输出
    data/panel27/clone_structure_long.csv    每样本每事件一行（含归属）
    data/panel27/clone_structure_summary.csv 每样本一行（κ, w, 各类事件数, 拟合误差）
    data/panel27/clone_genotypes.csv         每个克隆在各事件上的 CN

用法: /root/miniconda3/bin/python scripts/20_clone_structure.py
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

CCF = "data/panel27/subclone_ccf.csv"
PRIOR = "data/prior/gastric_cnv_prior.csv"
OUT_LONG = "data/panel27/clone_structure_long.csv"
OUT_SUM = "data/panel27/clone_structure_summary.csv"
OUT_GENO = "data/panel27/clone_genotypes.csv"

# 归属编码
TRUNK, CLONE1, CLONE2, WEAK = 2, 0, 1, -1
ASSIGN_NAME = {TRUNK: "共享(树干)", CLONE1: "克隆1", CLONE2: "克隆2", WEAK: "证据不足"}

MAX_ENUM = 7
W_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def fit_sample(dev, delta, se):
    """返回 (err, kappa, w, assign_list)。assign_list 与输入同序。"""
    dev = np.asarray(dev, float)
    delta = np.asarray(delta, float)
    se = np.asarray(se, float)
    n = len(dev)
    mx = np.max(np.abs(dev))

    shared = [i for i in range(n) if abs(dev[i]) > 0.6 * mx]
    weak = [i for i in range(n) if abs(dev[i]) < max(2 * se[i], 0.08)]
    mid = [i for i in range(n) if i not in shared and i not in weak]
    if len(mid) > MAX_ENUM:
        keep = sorted(mid, key=lambda i: -abs(dev[i]))[:MAX_ENUM]
        weak += [i for i in mid if i not in keep]
        mid = keep

    best = (np.inf, None)
    for assign in itertools.product([TRUNK, CLONE1, CLONE2], repeat=len(mid)):
        f_base = np.zeros(n)
        for i in shared:
            f_base[i] = 1.0
        for w in W_GRID:
            f = f_base.copy()
            for i, a in zip(mid, assign):
                f[i] = 1.0 if a == TRUNK else (w if a == CLONE1 else 1 - w)
            use = [i for i in range(n) if f[i] > 0 and i not in weak]
            if len(use) < 2:
                continue
            x = delta[use] * f[use]
            y = dev[use]
            kappa = float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
            if kappa <= 0:
                continue
            err = float(np.mean((y - kappa * x) ** 2))
            if err < best[0]:
                best = (err, (kappa, w, assign, shared, mid, weak))

    if best[1] is None:
        return np.nan, np.nan, np.nan, [WEAK] * n, shared, mid, weak
    kappa, w, assign, shared, mid, weak = best[1]
    lab = [WEAK] * n
    for i in shared:
        lab[i] = TRUNK
    for i, a in zip(mid, assign):
        lab[i] = a
    # 统一标签：让 w ≤ 0.5（避免 w / 1-w 的对称歧义）
    if w > 0.5:
        lab = [CLONE2 if x == CLONE1 else (CLONE1 if x == CLONE2 else x) for x in lab]
        w = 1 - w
    return best[0], kappa, w, lab, shared, mid, weak


def main():
    C = pd.read_csv(CCF)
    P = pd.read_csv(PRIOR)[["event_id", "panel_genes_on_event"]]
    long_rows, summ_rows, geno_rows = [], [], []

    for s, d in C.groupby("sample"):
        d = d.drop_duplicates("event").reset_index(drop=True)
        err, kappa, w, lab, shared, mid, weak = fit_sample(
            d.dev.values, d.delta.values, d.se.values)

        n_trunk = sum(1 for x in lab if x == TRUNK)
        n_c1 = sum(1 for x in lab if x == CLONE1)
        n_c2 = sum(1 for x in lab if x == CLONE2)
        n_weak = sum(1 for x in lab if x == WEAK)
        # 结论强度
        if not np.isfinite(w):
            verdict = "无法判定"
        elif w < 0.12 or w > 0.88:
            verdict = "单克隆"
        elif err > 0.10:
            verdict = "模型失配"
        else:
            verdict = "双克隆"

        summ_rows.append(dict(sample=s, kappa=round(kappa, 4) if np.isfinite(kappa) else np.nan,
                              w=round(w, 3) if np.isfinite(w) else np.nan,
                              err=round(err, 4) if np.isfinite(err) else np.nan,
                              n_trunk=n_trunk, n_clone1=n_c1, n_clone2=n_c2,
                              n_weak=n_weak, verdict=verdict))

        for i, r in d.iterrows():
            long_rows.append(dict(sample=s, event=r.event, event_type=r.etype,
                                  delta=r.delta, dev=round(r.dev, 3),
                                  se=round(r.se, 3),
                                  assign=ASSIGN_NAME[lab[i]],
                                  frac=("1.0" if lab[i] == TRUNK else
                                        (round(w, 3) if lab[i] == CLONE1 else
                                         (round(1 - w, 3) if lab[i] == CLONE2 else "0")))))

        # 克隆基因型：每个事件上是 2 + delta（共享）/ 2 / 2+delta
        for i, r in d.iterrows():
            if lab[i] == WEAK:
                continue
            c_c1 = 2 + r.delta if lab[i] in (TRUNK, CLONE1) else 2
            c_c2 = 2 + r.delta if lab[i] in (TRUNK, CLONE2) else 2
            geno_rows.append(dict(sample=s, event=r.event,
                                  clone1_cn=int(c_c1), clone2_cn=int(c_c2),
                                  assign=ASSIGN_NAME[lab[i]]))

    L = pd.DataFrame(long_rows)
    S = pd.DataFrame(summ_rows)
    G = pd.DataFrame(geno_rows)
    L.to_csv(OUT_LONG, index=False, encoding="utf-8")
    S.to_csv(OUT_SUM, index=False, encoding="utf-8")
    G.to_csv(OUT_GENO, index=False, encoding="utf-8")
    print(f"写出 {OUT_LONG} {len(L)} 行")
    print(f"写出 {OUT_SUM} {len(S)} 行")
    print(f"写出 {OUT_GENO} {len(G)} 行\n")

    print("=== 每样本结论")
    print(S.sort_values(["verdict", "err"]).to_string(index=False))
    print("\n=== 结论分布")
    print(S.verdict.value_counts().to_string())
    print(f"\n双克隆样本的 w 中位: {S[S.verdict=='双克隆'].w.median():.3f}")
    print(f"拟合误差中位（双克隆）: {S[S.verdict=='双克隆'].err.median():.4f}")


if __name__ == "__main__":
    main()
