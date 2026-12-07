#!/usr/bin/env python3
"""
每个事件的 BAF 统计（p_med / p_se / 位点数 / 深度中位）

输入
  data/external/baf_sites_27.tsv   杂合位点表（gene, Chromosome, Position, tumor_baf, depth, sample）
  data/panel27/r_matrix_fixed.tsv  每基因 r
  data/prior/prior_alignment_27.csv 事件可用性
  data/prior/gastric_cnv_prior.csv  事件 -> panel 基因清单

输出
  data/panel27/baf_per_event.csv   sample, event, n_baf, p_med, p_se, depth_med, r
"""
import os, sys
import numpy as np, pandas as pd

BAF_LOCAL = "data/external/baf_sites_27.tsv"
BAF_FALLBACK = "/personal_fast_storage/GC_zgca_hy_cnv_try/true_results/acd/baf/baf_sites_27.tsv"
RMAT = "data/panel27/r_matrix_fixed.tsv"
ALIGN = "data/prior/prior_alignment_27.csv"
PRIOR = "data/prior/gastric_cnv_prior.csv"
OUT = "data/panel27/baf_per_event.csv"
MIN_SITES = 3


def baf_path():
    for p in (BAF_LOCAL, os.environ.get("BAF_SITES", ""), BAF_FALLBACK):
        if p and os.path.exists(p):
            return p
    sys.exit(f"找不到 BAF 位点表；请放到 {BAF_LOCAL}")


def main():
    baf = pd.read_csv(baf_path(), sep="\t")
    baf["p"] = np.minimum(baf.tumor_baf, 1 - baf.tumor_baf)

    P = pd.read_csv(PRIOR)[["event_id", "panel_genes_on_event"]]
    A = pd.read_csv(ALIGN).merge(P, on="event_id", how="left")
    A = A[(A.verdict.isin(["variable", "truncal"])) & (A.n_genes_used >= 2)]
    EV = {r["event_id"]: [g for g in str(r["panel_genes_on_event"]).split(";") if g]
          for r in A.to_dict("records")}
    EV["PHYS_9p21"] = ["CDKN2A", "CDKN2B", "MTAP"]

    # BAF 侧
    rows = []
    for s, d in baf.groupby("sample"):
        for e, genes in EV.items():
            sub = d[d.gene.isin(genes)]
            if len(sub) < MIN_SITES:
                continue
            rows.append(dict(sample=s, event=e, n_baf=len(sub),
                             p_med=float(sub.p.median()),
                             p_se=float(sub.p.std(ddof=1) / np.sqrt(len(sub))) if len(sub) > 1 else np.nan,
                             depth_med=float(sub.depth.median())))
    B = pd.DataFrame(rows)

    # 深度侧
    R = pd.read_csv(RMAT, sep="\t").rename(columns={"pair_id": "sample"})
    ok = R[R.flag == "ok"]
    rows = []
    for s, d in ok.groupby("sample"):
        base = float(d.r.median()); gd = dict(zip(d.gene, d.r))
        for e, genes in EV.items():
            gs = [g for g in genes if g in gd]
            if len(gs) < 2:
                continue
            rows.append(dict(sample=s, event=e,
                             r=float(np.mean([gd[g] for g in gs])) - base))
    Rd = pd.DataFrame(rows)

    M = B.merge(Rd, on=["sample", "event"])
    M.to_csv(OUT, index=False)
    print(f"写出 {OUT}  {len(M)} 行；每样本事件数中位 "
          f"{M.groupby('sample').size().median():.0f}；d=3")
    print(M.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
