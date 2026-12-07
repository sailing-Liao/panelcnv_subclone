#!/usr/bin/env python3
"""
从真实 panel 数据里拆亚克隆：用"事件 CCF"这条路。

核心公式
--------
混合模型  r_g = log2[ (2(1-ρ) + ρ·c̄_g) / (2(1-ρ) + ρ·c_med) ]
若某事件（单拷贝变化 δ=±1）由比例为 f 的肿瘤细胞携带：
    c̄_g = c_med + f·δ      =>   2^r_g - 1 = ρ·f·δ / D,  D = 2(1-ρ) + ρ·c_med
所以
    q_e := (2^{r_e - r_base} - 1) / δ  ∝  f_e = CCF
**同一批事件之间的比例与 ρ 无关**——这是可以在没有真实纯度时做的关键。

做法（每个样本独立）
  1. 算每个事件的 q 与它的标准误（来自事件内基因的离散度）
  2. 只保留 q 显著为正的事件（携带）
  3. 在 q 轴上做"噪声感知合并"：两个事件若 |q_i - q_j| < 2·sqrt(se_i²+se_j²) 就并成一层
  4. 层数 = 该样本能支撑的克隆数 K；各层 q 的相对大小 → 克隆比例

用法: /root/miniconda3/bin/python scripts/17_subclone_ccf.py
"""
import json
import os

import numpy as np
import pandas as pd

R_MATRIX = "data/panel27/r_matrix_fixed.tsv"
ALIGN = "data/prior/prior_alignment_27.csv"
PRIOR = "data/prior/gastric_cnv_prior.csv"
PAIRS = "data/prior/physical_pairs.csv"
OUT = "data/panel27/subclone_ccf.csv"
OUT_SUM = "data/panel27/subclone_summary.csv"

MIN_GENES = 2


def build_events():
    """事件表：只留单拷贝（臂级 gain/loss + 物理配对区），并把物理配对合并。"""
    A = pd.read_csv(ALIGN)
    P = pd.read_csv(PRIOR)[["event_id", "panel_genes_on_event"]]
    A = A.merge(P, on="event_id", how="left")
    A = A[A.verdict.isin(["variable", "truncal"])].copy()

    ev = []
    for r in A.to_dict("records"):
        if r["n_genes_used"] < MIN_GENES:
            continue
        ev.append({"event": r["event_id"], "etype": r["event_type"],
                   "genes": [g for g in str(r["panel_genes_on_event"]).split(";") if g],
                   "delta": 1.0 if r["event_type"] in ("gain", "amp") else -1.0})

    # 物理配对：9p21 三基因合并成一个事件（用户要求先用硬配对）
    pp = pd.read_csv(PAIRS)
    r21 = pp[pp.group_id == "PHYS_9p21"]
    if len(r21):
        ev.append({"event": "PHYS_9p21", "etype": "del",
                   "genes": r21.on_panel.iloc[0].split(";"), "delta": -1.0})
    return pd.DataFrame(ev)


def cluster_levels(q, se, z=2.0):
    """1D 噪声感知合并。返回 (层数, 每层成员索引列表)。"""
    order = np.argsort(-q)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        j = cur[-1]
        noise = z * np.sqrt(se[i] ** 2 + se[j] ** 2)
        if abs(q[i] - q[j]) < max(noise, 1e-6):
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    return len(groups), groups


def main():
    R = pd.read_csv(R_MATRIX, sep="\t").rename(columns={"pair_id": "sample"})
    ok = R[R.flag == "ok"]
    EV = build_events()
    print(f"事件表: {len(EV)} 个（单拷贝 + 9p21 硬配对）")
    print("  " + ", ".join(EV.event.tolist()))

    rows = []
    for s, d in ok.groupby("sample"):
        base = float(d.r.median())
        gd = dict(zip(d.gene, d.r))
        recs = []
        for r in EV.to_dict("records"):
            genes = [g for g in r["genes"] if g in gd]
            if len(genes) < MIN_GENES:
                continue
            v = np.array([gd[g] for g in genes])
            dev = float(v.mean() - base)
            se = float(v.std(ddof=1) / np.sqrt(len(v)))
            q = (2 ** dev - 1) / r["delta"]
            q_se = 2 ** dev * np.log(2) * se
            recs.append({"sample": s, "event": r["event"], "etype": r["etype"],
                         "delta": r["delta"], "n_genes": len(genes),
                         "dev": dev, "se": se, "q": q, "q_se": q_se})

        # 只留"显著携带"的
        present = [r for r in recs if r["q"] > 2 * r["q_se"]]
        # 其余记为未携带（q=0）
        if not present:
            for r in recs:
                r["level"] = -1
                rows.append(r)
            continue
        q = np.array([r["q"] for r in present])
        se = np.array([r["q_se"] for r in present])
        K, groups = cluster_levels(q, se)
        for gi, g in enumerate(groups):
            for i in g:
                present[i]["level"] = gi  # 0 = 最高 CCF
        for r in present:
            rows.append(r)
        for r in recs:
            if r not in present:
                r["level"] = -1
                rows.append(r)

    D = pd.DataFrame(rows)
    D.to_csv(OUT, index=False)
    print(f"\n写出 {OUT}  {len(D)} 行")

    # 每样本汇总
    summ = []
    for s, d in D.groupby("sample"):
        pres = d[d.level >= 0]
        K = int(pres.level.nunique()) if len(pres) else 0
        lv = pres.groupby("level").q.median().sort_index()
        # 克隆比例：相邻 CCF 层之差
        fracs = []
        lvs = lv.values
        for i in range(len(lvs)):
            nxt = lvs[i + 1] if i + 1 < len(lvs) else 0.0
            fracs.append(round(float(lvs[i] - nxt), 3))
        summ.append({"sample": s, "K": K, "n_present": len(pres),
                     "levels": [round(float(x), 3) for x in lvs],
                     "clone_fracs_rel": fracs,
                     "events_per_level": pres.groupby("level").event.apply(list).tolist()})
    S = pd.DataFrame(summ)
    S.to_csv(OUT_SUM, index=False)
    print(f"写出 {OUT_SUM}")

    print("\n=== 每个样本能拆几层")
    print(S[["sample", "K", "n_present", "levels"]].to_string(index=False))
    print("\nK 分布:", S.K.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
