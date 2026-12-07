#!/usr/bin/env python3
"""
闭环：先验事件 -> 拟合比例 -> 预测全部 520 基因 -> 残差找新段 -> 加事件 -> 重拟合

拟合：g_e = (2^dev-1)*2/(rho*delta_e) 应取 {0, w, 1-w, 1}
     鲁棒处理：|g|>1.5 的事件（多拷贝扩增，±1 模型表示不了）不参与 w 估计
残差分段：先按染色体做 3 基因滑动平均，再找同号连续段（>=5 基因, >=1Mb）
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; PRIOR="data/prior/gastric_cnv_prior.csv"
RHO="data/panel27/rho_from_loh_baf.csv"; OUT="data/panel27/iterative_expand.csv"
MIN_GENES=5; MIN_LEN=1_000_000; Z=2.0; MAX_ITER=3; GCAP=1.5

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    P=pd.read_csv(PRIOR)
    eg={r["event_id"]:str(r["panel_genes_on_event"]).split(";") for r in P.to_dict("records")}
    dt={r["event_id"]:r["event_type"] for r in P.to_dict("records")}
    eg["PHYS_9p21"]=["CDKN2A","CDKN2B","MTAP"]; dt["PHYS_9p21"]="del"
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()

    def fit_w(g):
        wg=np.arange(0.05,0.96,0.01); best=(np.inf,None)
        keep=np.abs(g)<=GCAP
        if keep.sum()<3: return None
        gg=g[keep]
        wt=1.0/(1.0+gg**2)
        for w in wg:
            cen=np.array([0.0,w,1-w,1.0])
            lab=np.argmin(np.abs(gg[:,None]-cen[None,:]),axis=1)
            e=float(np.average((gg-cen[lab])**2,weights=wt))
            if e<best[0]: best=(e,float(w))
        return best

    def smooth_by_chr(gr, v, k=3):
        out=np.zeros(len(gr))
        for c,idx in gr.groupby("chrnum").indices.items():
            x=v[idx]
            if len(x)>=k:
                ker=np.ones(k)/k
                sm=np.convolve(x,ker,mode="same")
                # 边缘用原值
                sm[:k//2]=x[:k//2]; sm[-(k//2):]=x[-(k//2):]
            else: sm=x
            out[idx]=sm
        return out

    rows=[]
    for s,gr in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        gr=gr.sort_values(["chrnum","start"]).reset_index(drop=True)
        genes={k:list(v) for k,v in eg.items()}; typ=dict(dt); order=list(genes)
        for it in range(MAX_ITER+1):
            devs=[]; ngs=[]
            for e in order:
                sub=gr[gr.gene.isin(genes[e])]
                devs.append(float(sub.r.mean()-gr.r.median()) if len(sub) else np.nan); ngs.append(len(sub))
            devs=np.array(devs); dl=np.array([1.0 if typ[e] in ("gain","amp") else -1.0 for e in order])
            ok=np.isfinite(devs)&(np.array(ngs)>=1)
            g=(2**devs-1)*2.0/(Rp*dl)
            res=fit_w(g[ok])
            if res is None: break
            efit,w=res
            idx=np.where(ok)[0]
            gg=g[idx]
            cen=np.array([0.0,w,1-w,1.0])
            lab=np.argmin(np.abs(gg[:,None]-cen[None,:]),axis=1)
            # 预测全基因
            pred=np.zeros(len(gr))
            for j,i in enumerate(idx):
                a=int(lab[j]); f={0:0.0,1:w,2:1-w,3:1.0}[a]
                if f<=0: continue
                m=gr.gene.isin(genes[order[i]]).values
                pred[m]=np.log2(1+Rp*dl[i]*f/2.0)
            resid=gr.r.values-pred
            rows.append(dict(sample=s,iter=it,rho=round(Rp,3),w=round(w,3),err=round(efit,4),
                             n_events=len(order),cov_genes=int((pred!=0).sum()),
                             resid_sd=round(float(resid.std()),3),
                             R2_gene=round(float(1-np.sum(resid**2)/np.sum(gr.r.values**2)),3),
                             n_new=0))
            if it==MAX_ITER: break
            sm=smooth_by_chr(gr,resid)
            thr=Z*max(np.std(sm),0.08)
            added=0
            for c,idx2 in gr.groupby("chrnum").indices.items():
                sub=gr.iloc[idx2]; r=sm[idx2]; st=sub.start.values; en=sub.end.values; gn=sub.gene.values
                n=len(r); sgn=np.sign(r); sig=np.abs(r)>thr; i=0
                while i<n:
                    if not sig[i]: i+=1; continue
                    j=i
                    while j+1<n and sig[j+1] and sgn[j+1]==sgn[i]: j+=1
                    if j-i+1>=MIN_GENES and (en[j]-st[i])>=MIN_LEN:
                        nm=f"NEW_{it}_{added}"
                        genes[nm]=list(gn[i:j+1]); typ[nm]="gain" if sgn[i]>0 else "loss"
                        order.append(nm); added+=1
                    i=j+1
            rows[-1]["n_new"]=added
            if added==0: break
    T=pd.DataFrame(rows)
    T.to_csv(OUT,index=False)
    last=T.groupby("sample").tail(1)
    print(T.to_string(index=False))
    print(f"\n=== 最终: 基因级 R² 中位 {last.R2_gene.median():.3f}, 覆盖基因中位 {last.cov_genes.median():.0f}, 新事件中位 {last.n_new.median():.0f}")

if __name__=="__main__": main()
