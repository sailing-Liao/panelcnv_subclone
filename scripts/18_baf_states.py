#!/usr/bin/env python3
"""
把 BAF 接进来：从 (深度比 r, 等位失衡 p) 直接判每个事件的等位状态。

原理
----
对克隆性事件，设总拷贝 c、major/minor (a,b)，则

    depth :  2^r = [2(1-ρ)+ρc] / [2(1-ρ)+ρ·c_med]
    BAF   :  p   = [(1-ρ)+ρb] / [2(1-ρ)+ρc]        p = min(BAF, 1-BAF)

关键在于 **p 与 c 的组合能区分"拷贝数变化"和"等位失衡"**：

    r≈0,  p≈0.5   -> (1,1)  正常二倍体
    r≈0,  p<0.5   -> (2,0)  拷贝中性 LOH
    r<0,  p≈0.5   -> (0,0)  纯合缺失（肿瘤没有 reads，只剩正常细胞的 1:1）
    r<0,  p<0.5   -> (1,0)  杂合缺失 + LOH
    r>0,  p≈0.5   -> (2,2)  双等位同时获得
    r>0,  p<0.5   -> (2,1)  单等位获得

**这是纯深度做不到的**：r<0 且 p≈0.5（纯合缺失）与 r<0 且 p<0.5（杂合缺失）
在深度上只差一个倍数，但在 BAF 上是"0.5 vs 0.33"。

用法: /root/miniconda3/bin/python scripts/18_baf_states.py
"""
import json
import os

import numpy as np
import pandas as pd

M_IN = "data/panel27/baf_per_event.csv"
OUT = "data/panel27/baf_states.csv"
OUT_SUM = "data/panel27/baf_states_summary.csv"

R_NEUTRAL = 0.15      # |r| 小于此视为拷贝数不变
P_BALANCED = 0.06     # |p-0.5| 小于此视为等位平衡


def classify(r, p):
    d = p - 0.5
    bal = abs(d) < P_BALANCED
    if abs(r) < R_NEUTRAL:
        return ("NEUTRAL_BAL", 2, 1, 1) if bal else ("CNLOH", 2, 2, 0)
    if r < 0:
        return ("HOMDEL", 0, 0, 0) if bal else ("HETDEL", 1, 1, 0)
    return ("GAIN_BAL", 4, 2, 2) if bal else ("GAIN_IMB", 3, 2, 1)


STATE_CN = {"NEUTRAL_BAL": (1, 1), "CNLOH": (2, 0), "HOMDEL": (0, 0),
            "HETDEL": (1, 0), "GAIN_BAL": (2, 2), "GAIN_IMB": (2, 1)}


def main():
    M = pd.read_csv(M_IN)
    rows = []
    for r in M.to_dict("records"):
        st, c, a, b = classify(r["r"], r["p_med"])
        rows.append(dict(sample=r["sample"], event=r["event"], r=round(r["r"], 3),
                         p=round(r["p_med"], 3), p_se=round(r["p_se"], 4),
                         n_baf=int(r["n_baf"]), state=st, cn=c, a=a, b=b,
                         delta=c - 2))
    D = pd.DataFrame(rows)
    D.to_csv(OUT, index=False)
    print(f"写出 {OUT}  {len(D)} 行\n")

    print("=== 事件状态分布（27 样本 × 18 事件）")
    print(D.state.value_counts().to_string())

    print("\n=== 每个状态在各样本里出现的事件数")
    tab = D.pivot_table(index="sample", columns="state", values="event",
                        aggfunc="count", fill_value=0)
    tab["_total"] = tab.sum(axis=1)
    print(tab.to_string())

    print("\n=== 三个 IHC 确认 CN=0 的样本（9p21）")
    for s in ["PT19", "PT21", "PT25"]:
        x = D[(D["sample"] == s) & (D.event == "PHYS_9p21")]
        if len(x):
            q = x.iloc[0]
            print(f"  {s}: r={q.r:+.3f}  p={q.p:.3f}  -> {q.state} (CN={q.cn})")
    print("\n=== 对照：其余样本的 9p21")
    oth = D[(D.event == "PHYS_9p21") & (~D["sample"].isin(["PT19", "PT21", "PT25"]))]
    print("  ", oth.state.value_counts().to_dict())

    # 汇总
    summ = D.groupby("sample").state.agg(list).reset_index()
    summ["n_LOH"] = D[D.state.isin(["CNLOH", "HETDEL", "GAIN_IMB"])].groupby("sample").size().reindex(summ["sample"]).fillna(0).astype(int).values
    summ["n_HOMDEL"] = D[D.state == "HOMDEL"].groupby("sample").size().reindex(summ["sample"]).fillna(0).astype(int).values
    summ["n_GAIN"] = D[D.state.isin(["GAIN_BAL", "GAIN_IMB"])].groupby("sample").size().reindex(summ["sample"]).fillna(0).astype(int).values
    summ.to_csv(OUT_SUM, index=False)
    print(f"\n写出 {OUT_SUM}")


if __name__ == "__main__":
    main()
