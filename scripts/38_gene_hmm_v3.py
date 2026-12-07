#!/usr/bin/env python3
"""
逐基因 CN —— v3（落实评审意见）

相对 37 的改动
--------------
1. 【K=1 不再被强塞第二个克隆】单克隆样本只输出一个肿瘤 CN（0..CMAX 或 AMP）
2. 【去掉逐基因三角约束】A/B 身份在样本层面已定（w），逐基因不应再强制 CA>=CB；
   保留完整 16 状态，镜像状态同时出现，歧义如实报告
3. 【AMP 门槛按"是否超出可达范围"】不再用 c̄>3.5，
   而是看 CN<=CMAX 的所有组合能否解释 —— 这样 w=0.2 时 c̄=3.2 的高扩增也能被抓住
4. σ 用逐基因测序深度（沿用 v2 的修正）

用法: /root/miniconda3/bin/python scripts/38_gene_hmm_v3.py
输出: data/panel27/gene_cn_v3.csv / gene_cn_v3_summary.csv
"""
import numpy as np, pandas as pd

RMAT="data/panel27/r_matrix_fixed.tsv"; RHO="data/panel27/rho_from_loh_baf.csv"
AK="data/panel27/adaptive_k_v2.csv"
OUT_G="data/panel27/gene_cn_v3.csv"; OUT_S="data/panel27/gene_cn_v3_summary.csv"
CMAX=3; L=100e6; SIG_FLOOR=0.08; P_FLOOR=0.03; CUM=0.80; MINCNT=2000; AMP_PRIOR=0.05

def main():
    R=pd.read_csv(RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=MINCNT)&(R.count_N>=MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    R=R.sort_values(["sample","chrnum","start"]).reset_index(drop=True)
    rho=pd.read_csv(RHO).set_index("sample").rho.to_dict()
    ak=pd.read_csv(AK).set_index("sample")

    single=[(c,) for c in range(CMAX+1)]+[("AMP",)]
    dual=[(a,b) for a in range(CMAX+1) for b in range(CMAX+1)]+[("AMP","AMP")]

    out=[]; summ=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp) or s not in ak.index: continue
        d=d.sort_values(["chrnum","start"]).reset_index(drop=True)
        model=str(ak.loc[s,"model"]); w=float(ak.loc[s,"w"])
        is_dual = model=="双克隆"
        states = dual if is_dual else single
        S=len(states)
        a_s=np.array([x[0] if isinstance(x[0],int) else np.nan for x in states],float)
        b_s=np.array([x[1] if (len(x)>1 and isinstance(x[1],int)) else np.nan for x in states],float)
        amp=np.array([x[0]=="AMP" for x in states])
        lab=[("(%d,%d)"%(int(x[0]),int(x[1]))) if is_dual and isinstance(x[0],int)
             else (str(int(x[0])) if isinstance(x[0],int) else "AMP") for x in states]

        w_use=min(max(w,0.05),0.95) if is_dual else 1.0
        dev=d.r.values-np.median(d.r.values)
        cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig_d=np.sqrt(SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp

        if is_dual:
            mu=np.where(amp,np.nan,w_use*a_s+(1-w_use)*b_s)
        else:
            mu=np.where(amp,np.nan,a_s)
        E=np.zeros((len(d),S))
        for k in range(S):
            if amp[k]:
                # 高拷贝：c̄ 超过网格可达上限时平坦；低于时按距离衰减
                # AMP 比常规状态多一个自由度（CN 不限），必须加先验惩罚，
                # 否则任何 cbar>CMAX 的基因都会被判成 AMP
                E[:,k]=AMP_PRIOR*np.exp(-0.5*(np.maximum(0.0,CMAX-cbar)/sig_d)**2)
            else:
                E[:,k]=np.exp(-0.5*((cbar-mu[k])/sig_d)**2)
        E=np.clip(E,1e-300,None)

        gap=np.full(len(d),np.inf)
        gap[1:]=np.where(d.chrnum.values[1:]==d.chrnum.values[:-1],
                         np.maximum(d.start.values[1:]-d.start.values[:-1],1.0),np.inf)
        A=np.zeros((len(d),S)); A[0]=E[0]/max(E[0].sum(),1e-300)
        for t in range(1,len(d)):
            eps=min(max(max(1-np.exp(-gap[t]/L) if np.isfinite(gap[t]) else 1.0,P_FLOOR),0),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            u=E[t]*(A[t-1]@T); A[t]=u/max(u.sum(),1e-300)
        B=np.zeros((len(d),S)); B[-1]=1.0
        for t in range(len(d)-2,-1,-1):
            eps=min(max(max(1-np.exp(-gap[t+1]/L) if np.isfinite(gap[t+1]) else 1.0,P_FLOOR),0),0.999)
            T=(1-eps)*np.eye(S)+eps*np.full((S,S),1.0/S)
            v=T@(E[t+1]*B[t+1]); B[t]=v/max(v.sum(),1e-300)
        post=A*B; post/=np.maximum(post.sum(1,keepdims=True),1e-300)
        mk=post.argmax(1); conf=post.max(1)
        order=np.argsort(-post,axis=1)
        cum=np.cumsum(np.take_along_axis(post,order,axis=1),axis=1)
        nset=(cum<CUM).sum(1)+1
        g=d[["sample","gene","chr","chrnum","start","r","count_T","count_N"]].copy()
        g["model"]=model; g["rho"]=round(Rp,3); g["w"]=round(w_use,3)
        g["cbar"]=np.round(cbar,2); g["sig"]=np.round(sig_d,3)
        if is_dual:
            g["CA"]=[states[k][0] if not amp[k] else -1 for k in mk]
            g["CB"]=[states[k][1] if not amp[k] else -1 for k in mk]
        else:
            g["CN"]=[states[k][0] if not amp[k] else -1 for k in mk]
        g["is_amp"]=amp[mk]; g["post"]=np.round(conf,3); g["n_ambig"]=nset
        g["ambig_set"]=["/".join(lab[order[i,k]] for k in range(nset[i])) for i in range(len(d))]
        out.append(g)
        rec=dict(sample=s,model=model,rho=round(Rp,3),w=round(w_use,3),n=len(d),
                 mean_post=round(float(conf.mean()),3),
                 unique=round(float(np.mean(nset==1)),3),
                 n_amp=int(amp[mk].sum()))
        if is_dual:
            hom=(g.CA.values==0)&(g.CB.values==0)
            rec["n_homdel"]=int(hom.sum())
            rec["conf_homdel"]=round(float(conf[hom].mean()),3) if hom.sum() else np.nan
        else:
            rec["n_homdel"]=int((g.CN.values==0).sum())
            rec["conf_homdel"]=round(float(conf[g.CN.values==0].mean()),3) if (g.CN.values==0).sum() else np.nan
        summ.append(rec)
    G=pd.concat(out,ignore_index=True); T=pd.DataFrame(summ)
    G.to_csv(OUT_G,index=False); T.to_csv(OUT_S,index=False)
    print(T.to_string(index=False))
    print(f"\n平均后验 {T.mean_post.median():.3f}；唯一解占比中位 {T.unique.median()*100:.0f}%")
    print(f"双克隆 {int((T.model=='双克隆').sum())} 例，单克隆 {int((T.model!='双克隆').sum())} 例")
    print(f"写出 {OUT_G} ({len(G)} 行)")

if __name__=="__main__": main()
