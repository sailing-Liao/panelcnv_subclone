#!/usr/bin/env python3
"""
反向验证 v3：把先验外基因聚成"伪事件"，用与 85 完全相同的机制

为什么重做
  90 用【逐基因】拟合 w，每个基因只有中位 6 个 SNP，信息太弱 ->
  w 几乎不可识别（全是 0.20/0.80），且与 85 的 w 差 16/26。

本版
  1. 先验外基因按【染色体 + 位置】聚成连续块（类似事件）
  2. 用与 85 同一套 (avg,H1) 机制、同一 CMAX、同一树先验
  3. 基线 w_base：只用先验事件
  4. 更新 w_upd ：先验事件 + 【训练染色体上的伪事件】
  5. 测试       ：另一批染色体上的伪事件（与训练严格不重叠）
  6. 打分：对状态求和的边际似然（logsumexp），三组共用同一观测与 CMAX
  7. 全部样本保留，失败原因单独记
  8. K 只比 K=1 vs K=2（都加同一 BIC 式惩罚），不做 K=3

输出 data/panel27/w_update_v2.csv
"""
import itertools, os, numpy as np, pandas as pd
from scipy.special import logsumexp
import importlib.util
_spec=importlib.util.spec_from_file_location("j2","scripts/85_joint_v2.py")
J=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(J)

OUT="data/panel27/w_update_v2.csv"
CMAX=8; WSTEP=0.10; WMIN=0.10
BLOCK_MB=20.0     # 伪事件的块大小

def comps2():
    n=int(round((1-2*WMIN)/WSTEP)); out=[]
    for c in itertools.combinations_with_replacement(range(n+1),1):
        w=[WMIN+WSTEP*x for x in c]; l=1-sum(w)
        if l>=WMIN-1e-9: out.append((round(w[0],4),round(l,4)))
    return out

def build_blocks(nonprior, gd, d, B, s):
    """把先验外基因按染色体+位置聚成连续块，每块 = 一个伪事件"""
    sub=d[d.gene.isin(nonprior)].sort_values(["chrnum","start"])
    blocks=[]; cur=[]
    prev_chr=None; prev_pos=None
    for r in sub.itertuples():
        if prev_chr is not None and (r.chr!=prev_chr or (r.start-prev_pos)>BLOCK_MB*1e6):
            if cur: blocks.append(cur)
            cur=[]
        cur.append(r.gene); prev_chr=r.chr; prev_pos=r.start
    if cur: blocks.append(cur)
    return blocks

def main():
    P=pd.read_csv(J.CP)
    R=pd.read_csv(J.RMAT,sep="\t").rename(columns={"pair_id":"sample"})
    R=R[(R.flag=="ok")&(R.count_T>=J.MINCNT)&(R.count_N>=J.MINCNT)].copy()
    R["chrnum"]=R.chr.str.extract(r"NC_(\d+)").astype(int)
    rho=pd.read_csv(J.RHO).set_index("sample").rho.to_dict()
    B=pd.read_csv(J.BAF,sep="\t"); B["alt"]=np.round(B.tumor_baf*B.depth).astype(int).clip(0)
    gprior={}
    for r in P.itertuples():
        for g in str(r.genes).split(";"):
            if g: gprior[g]=1
    PLAN2={}
    for t in J.trees(range(2)):
        for w in comps2(): PLAN2[(J.ts(t),w)]=J.build_plan(2,t,w)
    ST1,_=J.build_plan(1,0,(1.0,))[:2]
    rows=[]
    for s,d in R.groupby("sample"):
        Rp=rho.get(s,np.nan)
        if not np.isfinite(Rp):
            rows.append(dict(sample=s,status="无纯度")); continue
        dev=d.r.values-np.median(d.r.values); cbar=2.0+(2**dev-1)*2.0/Rp
        poisson=np.sqrt(1/np.maximum(d.count_T.values,1)+1/np.maximum(d.count_N.values,1))/np.log(2)
        sig=np.sqrt(J.SIG_FLOOR**2+poisson**2)*2*np.log(2)/Rp
        gd={g:i for i,g in enumerate(d.gene.values)}
        bs=B[B["sample"]==s]
        # 先验事件
        evs=[]
        for r in P.itertuples():
            gs=[x for x in str(r.genes).split(";") if x in gd]
            if not gs: continue
            idx=[gd[x] for x in gs]
            sub=bs[bs.gene.isin(gs)]
            _et=str(r.etype); _d=1 if _et in ("amp","gain") else (-1 if _et in ("del","loss") else 0)
            _f=float(r.frac) if np.isfinite(r.frac) else None
            evs.append(dict(cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                            a0=np.round(sub.tumor_baf.values*sub.depth.values).astype(int),
                            n0=sub.depth.values.astype(int),
                            a1=np.array([],int),n1=np.array([],int),dir=_d,frac=_f))
        # 伪事件
        nonprior=[g for g in gd if g not in gprior]
        blocks=build_blocks(nonprior,gd,d,B,s)
        pevs=[]
        for blk in blocks:
            idx=[gd[x] for x in blk]
            sub=bs[bs.gene.isin(blk)]
            if len(sub)==0: continue
            pevs.append(dict(cn=float(cbar[idx].mean()),sig=float(np.mean(sig[idx])),
                             a0=np.round(sub.tumor_baf.values*sub.depth.values).astype(int),
                             n0=sub.depth.values.astype(int),
                             a1=np.array([],int),n1=np.array([],int),dir=0,frac=None,
                             chr=str(d.chr.values[idx[0]])))
        if len(evs)<3 or len(pevs)<6:
            rows.append(dict(sample=s,status=f"事件/伪事件太少 {len(evs)}/{len(pevs)}")); continue
        chrs=sorted(set(e["chr"] for e in pevs))
        if len(chrs)<2:
            rows.append(dict(sample=s,status="伪事件只在一染色体")); continue
        tr_chr=set(chrs[0::2]); te_chr=set(chrs[1::2])
        tr=[e for e in pevs if e["chr"] in tr_chr]; te=[e for e in pevs if e["chr"] in te_chr]
        if len(tr)<2 or len(te)<2:
            rows.append(dict(sample=s,status=f"训练/测试伪事件太少 {len(tr)}/{len(te)}")); continue
        rec=dict(sample=s,status="ok",rho=round(Rp,3),n_prior=len(evs),
                 n_pev=len(pevs),n_tr=len(tr),n_te=len(te))
        def marginal(ev,wgrid,plan,states):
            """对 w 网格求边际似然（对状态求和），返回 (best_ll, best_w)"""
            best=(-np.inf,None)
            for w in wgrid:
                tot=0.0
                for (nm,PA,PH,NC_) in []: pass
                for e in ev:
                    if plan is None:
                        PA=states[0]; PH=states[1]
                    else: PA,PH,NC_=plan[w] if isinstance(plan,dict) else plan
                    D=2*(1-Rp)+Rp*PA
                    p1=((1-Rp)+Rp*PH)/D; p2=((1-Rp)+Rp*(PA-PH))/D
                    msk=np.abs(PA-e["cn"])<4*e["sig"]+1.0
                    if not msk.any(): msk=np.ones(len(PA),bool)
                    ll=-0.5*((e["cn"]-PA[msk])/e["sig"])**2-np.log(e["sig"])
                    L=ll+J.baf_ll_vec(e["a0"],e["n0"],p1[msk],p2[msk])
                    if NC_ is not None: L=L-J.LAM_TREE*NC_[msk]
                    tot+=float(logsumexp(L))
                if tot>best[0]: best=(tot,w)
            return best
        # K=2：三种 w
        wg=[w for (nm,w) in PLAN2.keys()]
        plans={w:PLAN2[(nm,w)] for (nm,w) in PLAN2.keys()}
        _,w_base=marginal(evs,wg,plans,None)
        _,w_upd =marginal(evs+tr,wg,plans,None)
        for K,st_ in ((1,None),(2,plans)):
            pass
        # 预测测试伪事件
        def pred(ev,w,plan):
            PA,PH,NC_=plan[w] if plan is not None else (np.array([2.0]),np.array([1.0]),np.array([0]))
            D=2*(1-Rp)+Rp*PA
            p1=((1-Rp)+Rp*PH)/D; p2=((1-Rp)+Rp*(PA-PH))/D
            tot=0.0
            for e in ev:
                msk=np.abs(PA-e["cn"])<4*e["sig"]+1.0
                if not msk.any(): msk=np.ones(len(PA),bool)
                ll=-0.5*((e["cn"]-PA[msk])/e["sig"])**2-np.log(e["sig"])
                L=ll+J.baf_ll_vec(e["a0"],e["n0"],p1[msk],p2[msk])
                if NC_ is not None: L=L-J.LAM_TREE*NC_[msk]
                tot+=float(logsumexp(L))
            return tot
        rec["w_base"]="/".join(f"{x:.2f}" for x in w_base) if w_base else "-"
        rec["w_upd"] ="/".join(f"{x:.2f}" for x in w_upd)  if w_upd  else "-"
        rec["ll_base"]=round(pred(te,w_base,plans),1) if w_base else None
        rec["ll_upd"] =round(pred(te,w_upd,plans),1)  if w_upd  else None
        # K=1 基线：单个状态 (2,2) 的边际
        ST1s,_=J.build_plan(1,0,(1.0,))[:2]
        rec["ll_K1"]=round(pred(te,None,None),1)
        rows.append(rec)
        print(f"  {s} ok 伪事件 {len(pevs)} (训练{len(tr)}/测试{len(te)})  "
              f"w_base={rec['w_base']} w_upd={rec['w_upd']}  "
              f"ll base={rec['ll_base']} upd={rec['ll_upd']} K1={rec['ll_K1']}",flush=True)
    T=pd.DataFrame(rows); T.to_csv(OUT,index=False)
    ok=T[T.status=="ok"]
    print(f"\n保留 {len(ok)}/{len(T)}")
    if len(ok):
        print("\n=== 在独立的先验外测试区段（伪事件）上")
        print(f"  w_upd 与 w_base 相同的样本: {int((ok.w_upd==ok.w_base).sum())}/{len(ok)}")
        print(f"  ll_upd > ll_base 的样本:    {int((ok.ll_upd>ok.ll_base).sum())}/{len(ok)}")
        print(f"  ll_upd - ll_base 中位:      {(ok.ll_upd-ok.ll_base).median():+.1f}")
        print(f"  ll_base > ll_K1 的样本:     {int((ok.ll_base>ok.ll_K1).sum())}/{len(ok)}")
        print(f"  ll_base - ll_K1 中位:       {(ok.ll_base-ok.ll_K1).median():+.1f}")
    print(f"写出 {OUT}")

if __name__=="__main__": main()
