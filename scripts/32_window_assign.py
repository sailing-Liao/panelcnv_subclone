#!/usr/bin/env python3
"""
按【窗口】而非【单基因】给全部基因定克隆归属 —— 这是统计上站得住的粒度

为什么必须用窗口
----------------
单基因的剂量 SE ≈ 0.35–0.55，而克隆水平间距（w≈0.3 时）只有 0.30，
SNR = 0.53–0.90 < 1  —— 单基因不可分辨。
10 个相邻基因平均后噪声降到 1/3.2，SNR 升到 1.7–2.9 —— 可以分辨。

做法
----
1. 每股本按染色体切成 10 基因一窗（最后一窗可短）
2. 窗内平均 signed dose：  d = mean((2^r − 1)·2/(ρ·sign))
3. 用事件级得到的 w 把窗口判到 {未变, 克隆A, 克隆B, 树干}
4. 用窗口重新估 w（最近中心法），迭代到收敛
5. 每个基因继承所属窗口的归属

输出
  data/panel27/window_assign.csv      窗口级：归属、均值、SE、SNR
  data/panel27/window_gene_assign.csv 基因级：继承窗口归属
  data/panel27/window_summary.csv     每样本：w0/w_final/R²/窗口数
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT_W="data/panel27/window_assign.csv"; OUT_G="data/panel27/window_gene_assign.csv"
OUT_S="data/panel27/window_summary.csv"
WIN=10; MAX_ITER=8

def nearest(d, w, se=None):
    cen=np.array([0.0,w,1-w,1.0])
    lab=np.argmin(np.abs(d[:,None]-cen[None,:]),axis=1)
    if se is not None:
        lab=np.where(np.abs(d) < np.maximum(2*se,0.08), 0, lab)   # 噪声内 -> 未变
    return lab, cen

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"].copy(); R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")
    summ=[]; wins=[]; genes=[]
    for s,gr in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in ak.index: continue
        gr=gr.sort_values(["chrnum","start"]).reset_index(drop=True)
        dev=gr.r.values-np.median(gr.r.values)
        sgn=np.sign(dev); sgn[sgn==0]=1.0
        dose=(2**dev-1)*2.0/(Rp*sgn)
        w0=float(ak.loc[s,"w"]); w0=min(max(w0,0.15),0.85)
        # 切窗口
        win_id=np.zeros(len(gr),int); k=0
        for c,idx in gr.groupby("chrnum").indices.items():
            for i in range(0,len(idx),WIN):
                win_id[idx[i:i+WIN]]=k; k+=1
        gr["win"]=win_id
        wd=gr.groupby("win").apply(lambda x: pd.Series(dict(
            dose=float(dose[x.index].mean()), n=len(x),
            sd=float(dose[x.index].std()), chrnum=int(x.chrnum.iloc[0]),
            start=int(x.start.min())))).reset_index()
        wd["se"]=wd.sd/np.sqrt(wd.n)
        w=w0
        for it in range(MAX_ITER):
            best=(np.inf,None)
            for ww in np.arange(0.15,0.86,0.01):
                lb,c2=nearest(wd.dose.values,ww,wd.se.values)
                er=float(np.mean((wd.dose.values-c2[lb])**2))
                if er<best[0]: best=(er,float(ww))
            if abs(best[1]-w)<0.01: w=best[1]; break
            w=best[1]
        lab,cen=nearest(wd.dose.values,w,wd.se.values)
        pred=cen[lab]
        resid=wd.dose.values-pred
        R2=float(1-np.sum(resid**2)/np.sum((wd.dose.values-wd.dose.values.mean())**2))
        wd["assign"]=[["absent","cloneA","cloneB","trunk"][k] for k in lab]
        wd["sample"]=s; wd["w"]=round(w,3)
        wins.append(wd)
        # 基因继承
        g2=gr[["sample","gene","chr","start","r"]].copy()
        g2["dose"]=np.round(dose,3); g2["win"]=win_id
        g2["assign"]=wd.set_index("win").loc[win_id,"assign"].values
        genes.append(g2)
        summ.append(dict(sample=s,rho=round(Rp,3),w0=round(w0,3),w_final=round(w,3),
                         n_win=len(wd),R2_win=round(R2,3),
                         med_se=round(float(wd.se.median()),3),
                         snr=round(float(0.30/max(wd.se.median(),1e-6)),2),
                         pct_absent=round(100*np.mean(lab==0),1),
                         pct_A=round(100*np.mean(lab==1),1),
                         pct_B=round(100*np.mean(lab==2),1),
                         pct_trunk=round(100*np.mean(lab==3),1)))
    S=pd.DataFrame(summ); W=pd.concat(wins,ignore_index=True); G=pd.concat(genes,ignore_index=True)
    S.to_csv(OUT_S,index=False); W.to_csv(OUT_W,index=False); G.to_csv(OUT_G,index=False)
    print(S.to_string(index=False))
    print(f"\n窗口级 R² 中位 {S.R2_win.median():.3f}   窗口 SE 中位 {S.med_se.median():.3f}   窗口 SNR 中位 {S.snr.median():.2f}")
    print(f"w: 初值中位 {S.w0.median():.2f} -> 终值中位 {S.w_final.median():.2f}")
    print(f"基因继承表 {len(G)} 行；分布 {G['assign'].value_counts().to_dict()}")

if __name__=="__main__": main()
