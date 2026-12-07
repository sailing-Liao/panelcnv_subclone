#!/usr/bin/env python3
"""
把胃癌 CNV 先验表对齐到 27 例真实 panel 数据。

对每个事件、每个样本：
  r_event(s) = 该事件基因（flag==ok）的 mean(r)      r = log2(T/N)
  队列水平   = median_s r_event(s)                    ← 该区域在这个队列的"基线"
  是否携带   = r_event(s) 超过类型阈值（见下）

阈值（按 log2(T/N)）
  amp  : r > 1.0     （≈3 倍以上拷贝，高电平扩增）
  gain : r > 0.2     （低电平获得）
  del  : r < -0.3    （缺失）
  loss : r < -0.2

分类
  not_covered : panel 上没有可用基因
  truncal     : ≥80% 样本都带 → 无法区分克隆（但可当背景/树干事件）
  variable    : 10–80% 样本带 → 可用来区分子克隆
  rare        : <10% 样本带 → 本队列罕见
  opposite    : 队列水平朝反方向 → 该先验在本队列不成立

输出
  data/prior/prior_alignment_27.csv
  data/prior/physical_pairs.csv

用法: /root/miniconda3/bin/python scripts/14_prior_alignment.py
"""
import json
import os

import numpy as np
import pandas as pd

R_MATRIX = "data/panel27/r_matrix_fixed.tsv"   # 用修好的（SMAD4 accession + CDKN2A 解除 blacklist）
PRIOR = "data/prior/gastric_cnv_prior.csv"
OUT = "data/prior/prior_alignment_27.csv"
OUT_PAIRS = "data/prior/physical_pairs.csv"

THRESH = {"amp": 1.0, "gain": 0.2, "del": -0.3, "loss": -0.2}
EXP_SIGN = {"amp": 1, "gain": 1, "del": -1, "loss": -1}


def norm_genes(s):
    if not isinstance(s, str) or not s.strip():
        return []
    return [x.strip() for x in s.split(";") if x.strip()]


def main():
    R = pd.read_csv(R_MATRIX, sep="\t")
    P = pd.read_csv(PRIOR)
    if "pair_id" in R.columns:
        R = R.rename(columns={"pair_id": "sample"})
    ok = R[R.flag == "ok"]
    samples = sorted(R["sample"].unique())
    r_by_gene = {s: dict(zip(g.gene, g.r)) for s, g in ok.groupby("sample")}
    print(f"r_matrix: {len(samples)} 样本 × {R.gene.nunique()} 基因, "
          f"ok 行 {len(ok)}/{len(R)} ({len(ok)/len(R)*100:.0f}%)")
    print(f"先验表: {len(P)} 个事件\n")

    rows, detail = [], {}
    for ev in P.itertuples():
        genes = norm_genes(ev.panel_genes_on_event)
        vals, ng = [], []
        for s in samples:
            d = r_by_gene[s]
            hit = [g for g in genes if g in d]
            if not hit:
                continue
            vals.append(float(np.mean([d[g] for g in hit])))
            ng.append(len(hit))
        if not vals:
            rows.append(dict(event_id=ev.event_id, cytoband=ev.cytoband,
                             event_type=ev.event_type, n_genes_on_panel=len(genes),
                             n_genes_used=0, median_r=np.nan, mad_sd=np.nan,
                             frac_event=np.nan, threshold=np.nan,
                             verdict="not_covered",
                             note="panel 上无可用基因（flag 全是 blacklist/low_count）"))
            continue
        vals = np.array(vals)
        thr = THRESH[ev.event_type]
        sign = EXP_SIGN[ev.event_type]
        n_event = int(np.sum(sign * (vals - thr) > 0)) if sign > 0 else int(np.sum(vals < thr))
        frac = n_event / len(vals)
        med = float(np.median(vals))
        mad = float(1.4826 * np.median(np.abs(vals - med)))

        wrong_dir = (sign > 0 and med < -0.15) or (sign < 0 and med > 0.15)
        if wrong_dir:
            verdict = "opposite"
        elif frac >= 0.8:
            verdict = "truncal"
        elif frac >= 0.10:
            verdict = "variable"
        else:
            verdict = "rare"

        note = ""
        if med > 0.25 and ev.event_type in ("del", "loss"):
            note = f"队列水平 {med:+.2f}（整体偏高，与'缺失'先验相反）"
        elif med < -0.25 and ev.event_type in ("amp", "gain"):
            note = f"队列水平 {med:+.2f}（整体偏低，与'获得'先验相反）"
        rows.append(dict(event_id=ev.event_id, cytoband=ev.cytoband,
                         event_type=ev.event_type, n_genes_on_panel=len(genes),
                         n_genes_used=int(np.median(ng)),
                         median_r=round(med, 3), mad_sd=round(mad, 3),
                         n_event=n_event, frac_event=round(frac, 3),
                         threshold=thr, verdict=verdict, note=note))
        detail[ev.event_id] = dict(zip(samples, np.round(vals, 3)))

    A = pd.DataFrame(rows)
    order = {"not_covered": 0, "opposite": 1, "rare": 2, "variable": 3, "truncal": 4}
    A["_o"] = A.verdict.map(order)
    A = A.sort_values(["_o", "frac_event"], ascending=[True, False]).drop(columns="_o")
    A.to_csv(OUT, index=False, encoding="utf-8")
    print(f"写出 {OUT}\n")

    print("=== 分类汇总")
    print(A.verdict.value_counts().to_string())
    for v in ("truncal", "variable", "rare", "opposite", "not_covered"):
        sub = A[A.verdict == v]
        if not len(sub):
            continue
        print(f"\n[{v}] {len(sub)} 个")
        for r in sub.itertuples():
            nev = "  -" if (isinstance(r.n_event, float) and np.isnan(r.n_event)) else f"{int(r.n_event):2d}"
            print(f"  {r.event_id:<12s} {r.cytoband:<8s} {r.event_type:<5s} "
                  f"基因{int(r.n_genes_used):>2d}  中位r={r.median_r:+.2f}  "
                  f"携带 {nev}/{len(samples)}  {r.note}")

    # ---------------------------------------------------------------- 物理配对
    groups = [
        ("PHYS_9p21", "9p21.3", "CDKN2A;CDKN2B;MTAP",
         "9p21.3 上三基因相距 35–100 kb；80–90% 的纯合缺失同时丢三者"),
        ("PHYS_11q13", "11q13.3", "CCND1;FGF3;FGF4;FGF19",
         "11q13.3 同一扩增子"),
        ("PHYS_12q14", "12q14-15", "MDM2;CDK4", "12q14-15 同一扩增子"),
        ("PHYS_9p24", "9p24.1", "JAK2;CD274;PDCD1LG2",
         "EBV 亚型特征扩增子（JAK2 + PD-L1 + PD-L2）"),
        ("PHYS_17q12", "17q12", "ERBB2",
         "17q12 扩增子；GRB7/MIEN1/PGAP3 不在 520 panel 上"),
    ]
    brows = []
    for gid, band, genes, why in groups:
        gl = genes.split(";")
        sub = R[R.gene.isin(gl)]
        on = sorted(sub.gene.unique())
        c = sub.groupby("gene").agg(chr=("chr", "first"), s=("start", "min"),
                                    e=("end", "max")).reset_index()
        brows.append(dict(group_id=gid, cytoband=band, genes=";".join(gl),
                          n_genes_in_group=len(gl), n_on_panel=len(on),
                          on_panel=";".join(on),
                          missing=";".join([g for g in gl if g not in on]),
                          chr=c.chr.iloc[0] if len(c) else "",
                          start=int(c.s.min()) if len(c) else "",
                          end=int(c.e.max()) if len(c) else "",
                          span_kb=int(c.e.max() - c.s.min()) // 1000 if len(c) else "",
                          merge_rule="合并为一个 CN 变量（不是两个可独立开关的事件）",
                          reason=why))
    PA = pd.DataFrame(brows)
    PA.to_csv(OUT_PAIRS, index=False, encoding="utf-8")
    print(f"\n写出 {OUT_PAIRS}")
    print(PA[["group_id", "cytoband", "n_on_panel", "on_panel", "missing", "span_kb"]]
          .to_string(index=False, max_colwidth=36))
    json.dump(detail, open("data/prior/prior_alignment_detail.json", "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
