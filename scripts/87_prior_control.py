"""对照：打乱先验的「基因->事件」归属，看结果变多少"""
import numpy as np, pandas as pd, sys, importlib.util, os
os.environ["LAM_FRAC"]="0.5"
spec=importlib.util.spec_from_file_location("jv2","scripts/85_joint_v2.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

P=pd.read_csv(m.CP)
R=pd.read_csv(m.RMAT,sep="\t").rename(columns={"pair_id":"sample"})
R=R[(R.flag=="ok")&(R.count_T>=m.MINCNT)&(R.count_N>=m.MINCNT)].copy()
rho=pd.read_csv(m.RHO).set_index("sample").rho.to_dict()
B=pd.read_csv(m.BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)

def run(Pmod, label):
    gene2ev={}
    for i,r in enumerate(Pmod.itertuples()):
        for g in str(r.genes).split(";"):
            if g and g not in gene2ev: gene2ev[g]=i
    PLAN={}
    for K in range(1,m.KMAX+1):
        for t in m.trees(range(K)):
            for w in m.comps(K): PLAN[(K,m.ts(t),w)]=m.build_plan(K,t,w)[:2]
    out=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp): continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(m.SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s].copy(); bs["evid"]=bs.gene.map(gene2ev)
        bs=bs.dropna(subset=["evid"])
        if len(bs)==0: continue
        bs["evid"]=bs.evid.astype(int)
        evs=[]
        for i,r in enumerate(Pmod.itertuples()):
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            sub=bs[bs.evid==i]
            if len(sub)==0: continue
            idx=[gd[x] for x in gs]
            _et=str(r.etype); _dir=1 if _et in ("amp","gain") else (-1 if _et in ("del","loss") else 0)
            _fr=float(r.frac) if np.isfinite(r.frac) else None
            evs.append(dict(cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                            sub=sub,dir=_dir,frac=_fr))
        if len(evs)<5: continue
        ev=[dict(cn=e["cn"],sig=e["sig"],dir=e["dir"],frac=e["frac"],
                 a0=np.round(e["sub"].tumor_baf.values*e["sub"].depth.values).astype(int),
                 n0=e["sub"].depth.values.astype(int),
                 a1=np.array([],int),n1=np.array([],int)) for e in evs]
        best={}
        for (K,nm,w),(PA,PH) in PLAN.items():
            tr,_=m.score(ev,Rp,PA,PH)
            if K not in best or tr>best[K][0]: best[K]=(tr,nm,w)
        kb=2   # 固定 K=2，只比较先验对似然的贡献
        out.append(dict(sample=s,label=label,K=kb,w="/".join(f"{x:.2f}" for x in best[kb][2]),
                        ll=best[kb][0]))
    return pd.DataFrame(out)

real=run(P,"真实先验")
# 打乱：把基因在整个表里随机重新分配（保持每个事件的基因数不变）
rng=np.random.default_rng(0)
Q=P.copy()
allg=[]
for x in Q.genes: allg+= [g for g in str(x).split(";") if g]
allg=list(dict.fromkeys(allg)); rng.shuffle(allg)
sizes=[len([g for g in str(x).split(";") if g]) for x in Q.genes]
newg=[]; p=0
for n in sizes:
    newg.append(";".join(allg[p:p+n])); p+=n
Q["genes"]=newg
shuf=run(Q,"打乱基因归属")
M=real.merge(shuf,on="sample",suffixes=("_real","_shuf"))
print("=== 对照实验结果")
print(f"{'样本':<7s}{'真实K':>6s}{'打乱K':>6s}{'真实w':>14s}{'打乱w':>14s}{'ΔlogL':>10s}")
for r in M.itertuples():
    print(f"{r.sample:<7s}{r.K_real:>6d}{r.K_shuf:>6d}{r.w_real:>14s}{r.w_shuf:>14s}{r.ll_shuf-r.ll_real:>10.1f}")
print()
print(f"K 一致的: {int((M.K_real==M.K_shuf).sum())}/{len(M)}")
print(f"w 一致的: {int((M.w_real==M.w_shuf).sum())}/{len(M)}")
print(f"打乱后总似然下降中位: {(M.ll_shuf-M.ll_real).median():.1f}")
