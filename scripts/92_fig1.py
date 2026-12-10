#!/usr/bin/env python3
"""图 1：一个样本（PT19）的观测与拟合
上栏：逐基因观测平均 CN（蓝点）、事件均值（蓝线）、模型预测混合 CN（红虚线）
下栏：逐 SNP BAF（蓝点）、模型预测的两条 BAF 参考线（红）
输出 figures/fig1_obs_fit.png/.svg + figures/fig1_obs_fit.csv
"""
import itertools, os, numpy as np, pandas as pd
import sys; sys.path.insert(0,"scripts")
from _font import setup
plt=setup()
from scipy.special import gammaln
import importlib.util
_s=importlib.util.spec_from_file_location("j2","scripts/85_joint_v2.py")
J=importlib.util.module_from_spec(_s); _s.loader.exec_module(J)

SAMPLE="PT19"
EVENTS=["ARM_17q","ARM_5q","ARM_4q","ARM_20q"]
COL_OBS="#1f5fa8"; COL_MOD="#c0392b"; COL_REF="#8a8a8a"

def main():
    R=pd.read_csv("data/panel27/r_matrix_fixed.tsv",sep="\t").rename(columns={"pair_id":"sample"})
    R=R[R.flag=="ok"]
    rho=pd.read_csv("data/panel27/rho_from_loh_baf.csv").set_index("sample").rho.to_dict()
    P=pd.read_csv("data/prior/combined_prior.csv").set_index("event_id")
    B=pd.read_csv("data/external/baf_sites_27.tsv",sep="\t")
    JT=pd.read_csv("data/panel27/joint_v2.csv").set_index("sample")
    d=R[R["sample"]==SAMPLE].reset_index(drop=True)
    Rp=rho[SAMPLE]
    row=JT.loc[SAMPLE]
    d21=float(row.test_K2-row.test_K1); d32=float(row.test_K3-row.test_K2)
    K=1 if d21<-10 else (3 if d32>10 else 2)
    w=np.array([float(x) for x in str(row[f"w_K{K}"]).split("/")])
    dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
    poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
    sig=np.sqrt(J.SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
    gd={g:i for i,g in enumerate(d.gene.values)}
    bb=B[B["sample"]==SAMPLE]

    # 用与 88 相同的状态空间与发射，给每个事件找最佳状态
    import importlib.util as iu
    _s2=iu.spec_from_file_location("v5","scripts/88_gene_hmm_v5.py")
    V5=iu.module_from_spec(_s2); _s2.loader.exec_module(V5)
    tree=V5.parse_tree(str(row[f"tree_K{K}"]))
    states,nchg=V5.build_states(tree,12)
    Cmat=np.array(states); Cbar_all=Cmat@w

    rows=[]; panels=[]
    for ev in EVENTS:
        gs=[x for x in str(P.loc[ev,"genes"]).split(";") if x in gd]
        gs=sorted(gs,key=lambda g:d.start.values[gd[g]])
        idx=[gd[g] for g in gs]
        sub=bb[bb.gene.isin(gs)].copy()
        # 最佳状态：深度 + 该事件所有 SNP
        alt=np.round(sub.tumor_baf.values*sub.depth.values).astype(int)
        nn=sub.depth.values.astype(int)
        cm=float(cbar[idx].mean()); sg=float(np.mean(sig[idx]))
        best=(-np.inf,None,None)
        for j,C in enumerate(states):
            Cbar=Cbar_all[j]
            ll=-0.5*((cm-Cbar)/sg)**2-np.log(sg)
            D=2*(1-Rp)+Rp*Cbar
            hs={0.0}
            for k in range(K):
                contrib={round(w[k]*h,5) for h in range(0,C[k]+1)}
                hs={round(a+b,5) for a in hs for b in contrib}
            for H1 in hs:
                p1=((1-Rp)+Rp*H1)/D; p2=((1-Rp)+Rp*(Cbar-H1))/D
                v=ll+V5.baf_ll(alt,nn,p1,p2)
                if v>best[0]: best=(v,C,H1)
        _,C,H1=best
        Cbar=float(np.dot(w,C)); D=2*(1-Rp)+Rp*Cbar
        p1=((1-Rp)+Rp*H1)/D; p2=((1-Rp)+Rp*(Cbar-H1))/D
        # 记录
        for g,i in zip(gs,idx):
            rows.append(dict(sample=SAMPLE,event=ev,gene=g,chr=d.chr.values[i],start=int(d.start.values[i]),
                             cbar=round(float(cbar[i]),3),sig=round(float(sig[i]),3),
                             event_mean_cbar=round(cm,3),model_mixed_CN=round(Cbar,3),
                             model_state=";".join(str(c) for c in C),
                             w="/".join(f"{x:.2f}" for x in w),K=K,
                             model_baf_p1=round(p1,4),model_baf_p2=round(p2,4)))
        for r in sub.itertuples():
            rows.append(dict(sample=SAMPLE,event=ev,gene=r.gene,chr=r.Chromosome,start=int(r.Position),
                             snp_baf=round(float(r.tumor_baf),4),snp_depth=int(r.depth),
                             model_baf_p1=round(p1,4),model_baf_p2=round(p2,4),kind="snp"))
        panels.append(dict(ev=ev,n_genes=len(gs),n_snp=len(sub),cm=cm,Cbar=Cbar,p1=p1,p2=p2,
                           state=C,etype=str(P.loc[ev,"etype"])))
        print(f"  {ev}: {len(gs)} 基因 {len(sub)} SNP  cbar={cm:.2f}  模型 {Cbar:.2f}  "
              f"状态 {C}  BAF p1={p1:.2f} p2={p2:.2f}")

    df=pd.DataFrame(rows); df["kind"]=df.get("kind",pd.Series(["gene"]*len(df)))
    df.to_csv("figures/fig1_obs_fit.csv",index=False)

    # ---- 画图：每个事件一列，上=CN 下=BAF ----
    n=len(panels)
    fig,axes=plt.subplots(2,n,figsize=(3.0*n+1.0,5.4),
                          gridspec_kw=dict(height_ratios=[1.15,1],hspace=0.10,wspace=0.22))
    axes=np.atleast_2d(axes)
    rng=np.random.default_rng(0)
    for i,pn in enumerate(panels):
        ax_cn=axes[0,i]; ax_baf=axes[1,i]
        ev=pn["ev"]
        sub=df[(df.event==ev)&(df.kind!="snp")].reset_index(drop=True)
        xs=np.arange(len(sub))
        ax_cn.scatter(xs,sub.cbar.values,s=28,color=COL_OBS,zorder=3,label="观测（逐基因）")
        ax_cn.axhline(pn["cm"],color=COL_OBS,lw=2.2,ls="-",alpha=.85,label="观测事件均值")
        ax_cn.axhline(pn["Cbar"],color=COL_MOD,lw=2.2,ls="--",label="模型预测混合 CN")
        ax_cn.axhline(2.0,color=COL_REF,lw=1.0,ls=":",label="二倍体参考")
        ax_cn.set_ylim(0,4.3); ax_cn.set_xlim(-0.9,max(len(sub)-0.1,0.9))
        ax_cn.set_xticks([]); ax_cn.grid(alpha=.25,axis="y")
        ax_cn.tick_params(labelsize=8)
        if i==0:
            ax_cn.set_ylabel("平均 CN",fontsize=9)
            ax_cn.legend(fontsize=6.8,loc="upper right",framealpha=.92)
        ax_cn.set_title(f"{ev}  ({pn['etype']})",fontsize=9.5,loc="left",pad=3)
        ax_cn.text(0.02,0.03,f"克隆 CN {tuple(pn['state'])}",transform=ax_cn.transAxes,
                   fontsize=7.2,color=COL_MOD,va="bottom")
        # BAF
        sb=df[(df.event==ev)&(df.kind=="snp")]
        ax_baf.scatter(rng.uniform(-.36,.36,len(sb)),sb.snp_baf.values,s=7,
                       color=COL_OBS,alpha=.5,zorder=3)
        ax_baf.axhline(pn["p1"],color=COL_MOD,lw=1.9,ls="--")
        ax_baf.axhline(pn["p2"],color=COL_MOD,lw=1.9,ls="--")
        ax_baf.axhline(0.5,color=COL_REF,lw=0.9,ls=":")
        ax_baf.set_ylim(-0.03,1.03); ax_baf.set_xlim(-0.55,0.55)
        ax_baf.set_xticks([]); ax_baf.grid(alpha=.25,axis="y")
        ax_baf.tick_params(labelsize=8)
        if i==0: ax_baf.set_ylabel("BAF",fontsize=9)
        ax_baf.text(0.50,pn["p1"],f"{pn['p1']:.2f}",color=COL_MOD,fontsize=7,va="center",ha="right")
        ax_baf.text(0.50,pn["p2"],f"{pn['p2']:.2f}",color=COL_MOD,fontsize=7,va="center",ha="right")
        ax_baf.text(0.0,0.005,f"{pn['n_snp']} SNP / {pn['n_genes']} 基因",fontsize=6.8,
                    color="#444",va="bottom",ha="center")
    fig.suptitle(f"{SAMPLE}：同一组克隆比例同时解释多个区段（K={K}，ρ={Rp:.2f}，"
                 f"克隆比例 {'/'.join(f'{x:.2f}' for x in w)}）",
                 fontsize=11,x=0.01,ha="left",y=1.0)
    fig.text(0.01,0.005,"蓝 = 观测    红 = 模型预测    灰 = 参考线    上栏横轴 = 事件内基因（按位置排序）",
             fontsize=8,color="#333")
    fig.savefig("figures/fig1_obs_fit.png",dpi=200,bbox_inches="tight")
    fig.savefig("figures/fig1_obs_fit.svg",bbox_inches="tight")
    print("\n写出 figures/fig1_obs_fit.png / .svg / .csv")

if __name__=="__main__": main()
