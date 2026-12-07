#!/usr/bin/env python3
"""
纯度 ρ：用 LOH 区的 BAF 直接估（不依赖倍性）

原理
----
设 ρ 为肿瘤细胞比例，p = min(BAF, 1-BAF)：

    肿瘤 (2,0) LOH :  总 CN 仍为 2，p = (1-ρ)/2   ->  ρ = 1 - 2p
    肿瘤 (1,0) 缺失:  总 CN = 2-ρ，p = (1-ρ)/(2-ρ) ->  ρ = (2p-1)/(p-1)

两条公式里都没有倍性 c_med，所以 ρ 与倍性解耦。

做法
----
在【深度近中性但 BAF 明显偏低】的基因上判为 CNLOH，
在【深度下降且 BAF 偏低】的基因上判为 HETDEL，
逐基因算 ρ，取中位数。

输入（外部依赖）
  data/external/baf_sites_27.tsv  —— 若不存在，回退到环境变量 BAF_SITES 指定的路径

输出
  data/panel27/rho_from_loh_baf.csv
"""
import os, sys
import numpy as np, pandas as pd

RMAT = "data/panel27/r_matrix_fixed.tsv"
OUT  = "data/panel27/rho_from_loh_baf.csv"
LOCAL_BAF = "data/external/baf_sites_27.tsv"
FALLBACK = "/personal_fast_storage/GC_zgca_hy_cnv_try/true_results/acd/baf/baf_sites_27.tsv"

DEV_NEUTRAL = 0.15   # |dev| 小于此视为深度不变
P_LOH       = 0.42   # 次等位比例低于此视为等位失衡
MIN_SITES   = 3      # 每基因至少几个杂合位点
MIN_GENES   = 5      # 每样本至少几个 LOH 基因才出估计


def baf_path():
    for p in (LOCAL_BAF, os.environ.get("BAF_SITES", ""), FALLBACK):
        if p and os.path.exists(p):
            return p
    sys.exit(f"找不到 BAF 位点表；请放到 {LOCAL_BAF} 或设 BAF_SITES")


def rho_from_baf(p, kind):
    if kind == "CNLOH":
        # 肿瘤 (2,0)：正常 (1,1) 与肿瘤总 CN 都是 2
        #   A = (1-ρ)+2ρ = 1+ρ,  B = (1-ρ),  总 = 2
        #   p = B/2 = (1-ρ)/2   ->   ρ = 1 - 2p
        return 1 - 2 * p
    if kind == "HETDEL":
        return (2 * p - 1) / (p - 1)
    return np.nan


def main():
    baf = pd.read_csv(baf_path(), sep="\t")
    baf["p"] = np.minimum(baf.tumor_baf, 1 - baf.tumor_baf)
    pg = (baf.groupby(["sample", "gene"])
             .agg(p=("p", "median"), n=("p", "size"))
             .reset_index())
    pg = pg[pg.n >= MIN_SITES]

    R = pd.read_csv(RMAT, sep="\t").rename(columns={"pair_id": "sample"})
    M = pg.merge(R[["sample", "gene", "r", "flag"]], on=["sample", "gene"])
    M = M[M.flag == "ok"].copy()
    M["dev"] = M.r - M.groupby("sample").r.transform("median")

    rows = []
    for s, d in M.groupby("sample"):
        cnloh  = d[(d.dev.abs() < DEV_NEUTRAL) & (d.p < P_LOH)].assign(kind="CNLOH")
        hetdel = d[(d.dev < -DEV_NEUTRAL)      & (d.p < P_LOH)].assign(kind="HETDEL")
        cand = pd.concat([cnloh, hetdel])
        if len(cand) < MIN_GENES:
            rows.append(dict(sample=s, n_loh=len(cand), n_used=0, rho=np.nan, spread=np.nan))
            continue
        rh = cand.apply(lambda r: rho_from_baf(r.p, r.kind), axis=1)
        rh = rh[(rh > 0.05) & (rh < 0.95)]
        rows.append(dict(sample=s, n_loh=len(cand), n_used=len(rh),
                         rho=round(float(np.median(rh)), 3) if len(rh) else np.nan,
                         spread=round(float(rh.std()), 3) if len(rh) > 1 else np.nan))
    T = pd.DataFrame(rows).sort_values("rho")
    T.to_csv(OUT, index=False)
    print(T.to_string(index=False))
    print(f"\n有估计的样本 {T.rho.notna().sum()}/{len(T)}；ρ 中位 {T.rho.median():.3f}，"
          f"范围 {T.rho.min():.2f}–{T.rho.max():.2f}")
    print(f"写出 {OUT}")


if __name__ == "__main__":
    main()
