#!/usr/bin/env python3
"""
双向闭环：18% 定比例 -> 比例给 82% 基因定克隆归属 -> 空间分段 -> 用分段重估比例 -> 迭代

关键点（和之前失败的做法不同）
------------------------------
之前 25_iterative_expand.py 用「残差阈值」找新段，找不到。
这里改成「按归属分段」：先用当前 w 把每个基因判到 {未变, 克隆A, 克隆B, 树干}，
再在染色体上找【归属相同的连续块】，块本身就是一个数据驱动的事件。
这样即使单个基因噪声大，连续块也能稳定成段。

模型
    t_g = (2^r - 1) * 2 / ρ          （κ=1 的归一化剂量）
    t_g 应落在 {0, w, 1-w, 1}
    |t_g|>1.3 的基因标记为高拷贝扩增（δ>1），不参与 w 估计但标记出来

用法: /root/miniconda3/bin/python scripts/31_loop_two_sided.py
输出: data/panel27/loop_two_sided.csv, loop_segments.csv, loop_gene_assign.csv
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT="data/panel27/loop_two_sided.csv"; OUT_S="data/panel27/loop_segments.csv"
OUT_G="data/panel27/loop_gene_assign.csv"
MIN_SEG=4; MAX_ITER=6

def assign(dose, w):
    cen=np.array([0.0,w,1-w,1.0])
    lab=np.argmin(np.abs(dose[:,None]-cen[None,:]),axis=1)
    return lab, cen[lab]

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy(); R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")

    rows=[]; segs_all=[]; ga_all=[]
    for s,gr in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in ak.index: continue
        gr=gr.sort_values(["chrnum","start"]).reset_index(drop=True)
        w0=float(ak.loc[s,"w"]) if np.isfinite(ak.loc[s,"w"]) else 0.5
        w0=min(max(w0,0.12),0.88)
        dev=gr.r.values-np.median(gr.r.values)
        sgn=np.sign(dev); sgn[sgn==0]=1.0          # 事件方向（gain=+1 / loss=-1）
        dose=(2**dev-1)*2.0/(Rp*sgn)               # 除以方向 -> 全部为非负的"携带剂量"
        big=dose>1.3                               # 高拷贝扩增
        w=w0
        for it in range(MAX_ITER):
            lab,pred=assign(dose,w)
            # 分段：同归属连续块
            blocks=[]
            for c,idx in gr.groupby("chrnum").indices.items():
                L=lab[idx]; st=gr.start.values[idx]; en=gr.end.values[idx]
                gn=gr.gene.values[idx]; dz=dose[idx]
                i=0
                while i<len(L):
                    j=i
                    while j+1<len(L) and L[j+1]==L[i]: j+=1
                    if j-i+1>=MIN_SEG:
                        blocks.append(dict(sample=s,iter=it,chrnum=c,label=int(L[i]),
                                           start=int(st[i]),end=int(en[j]),n=j-i+1,
                                           mean_dose=float(dz[i:j+1].mean()),
                                           genes=len(gn[i:j+1])))
                    i=j+1
            if not blocks: break
            B=pd.DataFrame(blocks)
            # 用【块】重估 w：最近中心法，块大小加权
            bd=B.mean_dose.values; bwgt=B.n.values.astype(float)
            bwgt=bwgt/bwgt.sum()
            best=(np.inf,None)
            for ww in np.arange(0.12,0.89,0.01):
                cen=np.array([0.0,ww,1-ww,1.0])
                lb=np.argmin(np.abs(bd[:,None]-cen[None,:]),axis=1)
                er=float(np.sum(bwgt*(bd-cen[lb])**2))
                if er<best[0]: best=(er,float(ww))
            w_new=best[1] if best[1] is not None else w
            segs_all.extend(blocks)
            if abs(w_new-w)<0.01:
                w=w_new; break
            w=w_new
        # 最终归属
        lab,pred=assign(dose,w)
        resid=gr.r.values-np.log2(1+Rp*pred/2.0)
        R2=float(1-np.sum(resid**2)/np.sum(gr.r.values**2))
        rows.append(dict(sample=s,rho=round(Rp,3),w0=round(w0,3),w_final=round(w,3),
                         n_iter=it+1,R2_gene=round(R2,3),
                         resid_sd=round(float(resid.std()),3),
                         n_blocks=len([b for b in blocks]) if blocks else 0,
                         pct_absent=round(100*np.mean(lab==0),1),
                         pct_A=round(100*np.mean(lab==1),1),
                         pct_B=round(100*np.mean(lab==2),1),
                         pct_trunk=round(100*np.mean(lab==3),1)))
        g2=gr[["sample","gene","chr","start","r"]].copy()
        g2["dose"]=np.round(dose,3); g2["assign"]=[["absent","cloneA","cloneB","trunk"][k] for k in lab]
        g2["resid"]=np.round(resid,3); ga_all.append(g2)
    T=pd.DataFrame(rows); S=pd.DataFrame(segs_all); G=pd.concat(ga_all,ignore_index=True)
    T.to_csv(OUT,index=False); S.to_csv(OUT_S,index=False); G.to_csv(OUT_G,index=False)
    print(T.to_string(index=False))
    print(f"\nw: 初值中位 {T.w0.median():.2f} -> 终值中位 {T.w_final.median():.2f}")
    print(f"基因级 R² 中位 {T.R2_gene.median():.3f}")
    print(f"分段总数 {len(S)}，每样本中位 {S.groupby('sample').size().median() if len(S) else 0:.0f}")

if __name__=="__main__": main()
