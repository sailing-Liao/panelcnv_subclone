#!/usr/bin/env python3
"""
合并「文献先验 44 个」+「scDNA 先验」-> 统一事件表

规则（不动文献事件的结构）
  1. 文献的 44 个事件**原样保留**（focal 和 arm 各自独立，不互相合并）
  2. 每个 scDNA 区段去找它对应的文献事件：
       - 先按区间重叠，再按基因重叠
       - 找到 -> 给文献事件补上 scDNA 的 CN 与携带比例（source=literature+scDNA）
       - 找不到 -> 作为新事件加入（source=scDNA）
  3. 臂级文献事件没有坐标，用名字解析染色体（ARM_20q -> chr20）

输出 data/prior/combined_prior.csv
"""
import re
import numpy as np, pandas as pd

LIT="data/prior/gastric_cnv_prior.csv"; SC="data/prior/scdna_prior.csv"
PANEL="data/panel/panel520.NC.fixed.bed"; OUT="data/prior/combined_prior.csv"
ACC={"chr1":"NC_000001.11","chr2":"NC_000002.12","chr3":"NC_000003.12","chr4":"NC_000004.12",
 "chr5":"NC_000005.10","chr6":"NC_000006.12","chr7":"NC_000007.14","chr8":"NC_000008.11",
 "chr9":"NC_000009.12","chr10":"NC_000010.11","chr11":"NC_000011.10","chr12":"NC_000012.12",
 "chr13":"NC_000013.11","chr14":"NC_000014.9","chr15":"NC_000015.10","chr16":"NC_000016.10",
 "chr17":"NC_000017.11","chr18":"NC_000018.10","chr19":"NC_000019.10","chr20":"NC_000020.11",
 "chr21":"NC_000021.9","chr22":"NC_000022.11","chrX":"NC_000023.11","chrY":"NC_000024.10"}

def main():
    L=pd.read_csv(LIT)
    panel=pd.read_csv(PANEL,sep="\t",header=None,names=["chr","start","end","gene"])
    A={v:k for k,v in ACC.items()}
    panel["c"]=panel.chr.map(A); panel=panel.dropna(subset=["c"])
    # ---- 1. 文献事件原样保留
    rows=[]
    for r in L.itertuples():
        genes=[x for x in str(r.panel_genes_on_event).split(";") if x and x!="nan"]
        c=str(r.chr)
        if (not c.startswith("chr")):
            m=re.search(r"ARM_(\d+)([pq])", r.event_id)
            c="chr"+m.group(1) if m else None
        rows.append(dict(event_id=r.event_id,chr=c,
                         start=float(r.start) if np.isfinite(r.start) else np.nan,
                         end=float(r.end) if np.isfinite(r.end) else np.nan,
                         source="literature",cn=np.nan,frac=np.nan,
                         etype=r.event_type,granularity=r.granularity,
                         weight=float(r.weight) if np.isfinite(r.weight) else 1.0,
                         genes=genes))
    # ---- 2. scDNA 区段去匹配
    S=pd.read_csv(SC)
    segs=[]
    for i,r in S.iterrows():
        g=panel[(panel.c==r.chr)&(panel.start<r.end)&(panel.end>r.start)].gene.tolist()
        if not g: continue
        segs.append(dict(chr=r.chr,start=float(r.start),end=float(r.end),
                         cn=int(r.cn),frac=float(r.frac),genes=g))
    # 合并同染色体同 CN 的重叠段
    mseg=[]
    for sg in sorted(segs,key=lambda x:(x["chr"],x["cn"],x["start"])):
        if mseg and mseg[-1]["chr"]==sg["chr"] and mseg[-1]["cn"]==sg["cn"] and sg["start"]<=mseg[-1]["end"]:
            mseg[-1]["end"]=max(mseg[-1]["end"],sg["end"])
            mseg[-1]["genes"]=list(dict.fromkeys(mseg[-1]["genes"]+sg["genes"]))
            mseg[-1]["fracs"].append(sg["frac"])
        else:
            mseg.append(dict(sg,fracs=[sg["frac"]]))
    added=0; annotated=0
    for sg in mseg:
        fr=float(np.median(sg["fracs"]))
        # 找对应文献事件：区间重叠优先，其次基因重叠
        hit=None
        # 1) 有坐标的文献事件：按区间重叠匹配
        for e in rows:
            if e["chr"]!=sg["chr"]: continue
            if np.isfinite(e["start"]) and sg["start"]<=e["end"] and e["start"]<=sg["end"]:
                hit=e; break
        # 2) 否则只按【基因重叠 ≥50%】匹配（不能只看染色体，臂级事件会错配）
        if hit is None:
            best=0.0; cand=None
            for e in rows:
                if e["chr"]!=sg["chr"]: continue
                sa,sb=set(e["genes"]),set(sg["genes"])
                if not sa or not sb: continue
                frac=len(sa&sb)/min(len(sa),len(sb))
                if frac>best: best=frac; cand=e
            if best>=0.5: hit=cand
        if hit is not None:
            # 方向必须一致才标注（臂级事件与整条染色体的 scDNA 段无法区分 p/q，
            # 若方向冲突说明匹配错了，保持文献原样）
            lit_dir = {"amp":1,"gain":1,"del":-1,"loss":-1}.get(str(hit.get("etype","")),0)
            sc_dir  = 1 if sg["cn"]>2 else (-1 if sg["cn"]<2 else 0)
            if lit_dir!=0 and sc_dir!=0 and lit_dir!=sc_dir:
                hit=None
            else:
                hit["source"]="literature+scDNA"; hit["cn"]=sg["cn"]; hit["frac"]=round(fr,3)
                annotated+=1
        else:
            rows.append(dict(event_id=f"SC_{sg['chr']}_{int(sg['start']/1e6)}M",chr=sg["chr"],
                             start=sg["start"],end=sg["end"],source="scDNA",cn=sg["cn"],
                             frac=round(fr,3),etype=("gain" if sg["cn"]>2 else "loss"),
                             granularity="segment",weight=1.0,genes=sg["genes"]))
            added+=1
    T=pd.DataFrame(rows)
    T["n_genes"]=T.genes.apply(len)
    T["genes"]=T.genes.apply(lambda x:";".join(x))
    T=T[T.n_genes>0].reset_index(drop=True)
    T.to_csv(OUT,index=False)
    print(f"=== 合并后 {len(T)} 个事件（文献 44 保留）")
    print(T.source.value_counts().to_string())
    print(f"\n  scDNA 标注到文献事件: {annotated} 个;  scDNA 新增: {added} 个")
    print()
    print("=== 有 scDNA 携带比例的事件（这是文献先验没有的信息）")
    x=T[T.frac.notna()].sort_values("frac",ascending=False)
    print(x[["event_id","chr","source","cn","frac","n_genes"]].to_string(index=False))
    covered=set()
    for g in T.genes: covered|=set(g.split(";"))
    print(f"\n覆盖 panel 基因: {len(covered)} / 520")

if __name__=="__main__": main()
