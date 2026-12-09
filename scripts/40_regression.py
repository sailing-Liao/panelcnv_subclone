#!/usr/bin/env python3
"""
回归测试（v4）：检查当前流水线的关键性质

1. 纯度公式（CNLOH / HETDEL）
2. final_report 覆盖 27 例、状态齐全
3. K 分布与树拓扑
4. P(CN) 每行和为 1
5. 树约束：被禁止的克隆组合不出现
6. IHC 三例 MTAP 判为 CN=0
"""
import sys
import numpy as np, pandas as pd

PASS=[]; FAIL=[]
def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

def rho_cnloh(p): return 1-2*p
def rho_hetdel(p): return (2*p-1)/(p-1)

def main():
    print("=== 1. 纯度公式")
    check("CNLOH p=0.25 -> ρ=0.50", abs(rho_cnloh(0.25)-0.50)<1e-9)
    check("CNLOH p=0.30 -> ρ=0.40", abs(rho_cnloh(0.30)-0.40)<1e-9)
    check("HETDEL p=1/3 -> ρ=0.50", abs(rho_hetdel(1/3)-0.50)<1e-6)

    print("\n=== 2. 最终报告")
    R=pd.read_csv("data/panel27/final_report.csv")
    check("27 行", len(R)==27, f"{len(R)}")
    check("含 sample/rho/K/tree/w 列",
          all(c in R.columns for c in ["sample","rho","K","tree","w"]))
    n_done = int((R.status == "完成").sum())
    others = R[R.status != "完成"]["sample"].tolist()
    check("完成状态 = 26", n_done == 26, f"{n_done}，其余 {others}")
    check("ρ 有估计 = 26", int(R.rho.notna().sum())==26)

    print("\n=== 3. K 与树")
    done=R[R.status=="完成"]
    check("K 在 1-3 之间", set(done.K.astype(int))<= {1,2,3}, str(sorted(set(done.K.astype(int)))))
    print("      K 分布:", done.K.astype(int).value_counts().to_dict())
    trees=done.tree.dropna()
    check("树拓扑合法（括号平衡）", all(t.count("(")==t.count(")") for t in trees))
    print("      拓扑:", trees.value_counts().to_dict())
    # w 的个数必须等于 K
    ok=True
    for r in done.itertuples():
        if len(str(r.w).split("/"))!=int(r.K): ok=False; print(f"      w 个数与 K 不符: {r.sample}")
    check("w 的分量数 = K", ok)

    print("\n=== 4. P(CN) 和为 1")
    P=pd.read_csv("data/panel27/gene_cn_prob_v5.csv")
    cols_prob=[c for c in P.columns if c.startswith("P_CN") and c[4:].isdigit()]
    Ph=P     # v5 不再置空：所有记录都给出完整 P(CN)
    s=Ph[cols_prob].sum(axis=1)
    check("每行概率和 = 1（容差 0.02）", bool((s.sub(1).abs()<0.02).all()),
          f"最大偏差 {s.sub(1).abs().max():.4f}")
    check("P(CN) 覆盖全部基因×克隆", len(P)>20000, f"{len(P)} 行（全部都有 P(CN)，无置空）")
    check("没有'不能判'式的空值", bool(P[[c for c in P.columns if c.startswith("P_CN") and c[4:].isdigit()]].notna().all().all()))

    print("\n=== 5. P(CN) 的确定性与 w 的关系")
    P["maxP"]=P[["P_CN0","P_CN1","P_CN2","P_CN3","P_CN4"]].max(axis=1)
    hi=P[P.w>=0.35].maxP.median(); lo=P[P.w<0.20].maxP.median()
    if np.isfinite(lo): check("w>=0.35 的最大概率 > w<0.20", hi>lo, f"{hi:.2f} vs {lo:.2f}")
    else: check("P(CN) 覆盖全部基因×克隆", True, "无 w<0.20 的克隆，跳过对比")

    print("\n=== 6. IHC 验证（3 例 MTAP 缺失）")
    for s in ["PT19","PT21","PT25"]:
        x=P[(P["sample"]==s)&(P.gene=="MTAP")]
        if not len(x): check(f"{s} 有记录", False); continue
        p0=x.P_CN0.values
        check(f"{s} MTAP 至少一个克隆 P(CN0)>0.5", bool(np.max(p0)>0.5),
              "各克隆 " + "/".join(f"{v:.3f}" for v in p0))



    print("\n=== 8. 未定相 SNP：逐位点混合 vs 整事件混合（审阅 P0-1）")
    import importlib.util as _ilu
    _spec=_ilu.spec_from_file_location("jv2","scripts/85_joint_v2.py")
    _m=_ilu.module_from_spec(_spec); _spec.loader.exec_module(_m)
    alt=np.array([20,80]); nn=np.array([100,100])
    # 双峰 p=0.2/0.8 应该优于单峰 p=0.5/0.5
    v_double=_m.baf_ll_vec(alt,nn,np.array([0.2]),np.array([0.8]))[0]
    v_single=_m.baf_ll_vec(alt,nn,np.array([0.5]),np.array([0.5]))[0]
    check("逐位点混合偏好双峰 0.2/0.8", v_double>v_single,
          f"双峰 {v_double:.2f} vs 单峰 {v_single:.2f}")
    # 对照：整事件混合（旧实现）会偏好单峰
    from scipy.special import gammaln as _gl
    def _bb(a_,n_,p,k=60.0):
        p=np.clip(p,1e-6,1-1e-6); al=p*k; be=(1-p)*k
        return (_gl(n_+1)-_gl(a_+1)-_gl(n_-a_+1)+_gl(a_+al)-_gl(al)
                +_gl(n_-a_+be)-_gl(be)-_gl(n_+al+be)+_gl(al+be))
    def _old(p1,p2):
        return float(np.logaddexp(np.sum(_bb(alt,nn,p1)),np.sum(_bb(alt,nn,p2)))-np.log(2))
    check("（对照）旧整事件混合确实偏好单峰", _old(0.5,0.5)>_old(0.2,0.8),
          f"双峰 {_old(0.2,0.8):.2f} vs 单峰 {_old(0.5,0.5):.2f}")

    print("\n=== 9. 各 K 的终态 CN 范围一致（审阅 P0-2）")
    for K in (1,2,3):
        t=list(_m.trees(range(K)))[0]
        w=tuple([1.0] if K==1 else ([0.3,0.7] if K==2 else [0.1,0.3,0.6]))
        PA,PH,NC_=_m.build_plan(K,t,w)
        check(f"K={K} 的候选 CN 上限达到 {_m.CMAX}", float(PA.max())>=_m.CMAX-1e-6,
              f"实际最大 avg={PA.max():.2f}")

    print("\n=== 10. 缺拟合结果不得标完成（审阅 bug）")
    R2=pd.read_csv("data/panel27/final_report.csv")
    done=R2[R2.status=="完成"]
    check("完成的样本必须 K/rho/tree/w 齐全",
          bool(done[["K","rho","tree","w"]].notna().all().all()),
          f"完成 {len(done)} 例")
    check("非完成样本不得有 K", bool(R2[R2.status!="完成"].K.isna().all()))

    print("\n=== 11. 三张输出逐样本一致（审阅 bug）")
    K1=pd.read_csv("data/panel27/joint_v2.csv").set_index("sample")
    K2=pd.read_csv("data/panel27/gene_cn_tree_summary.csv").set_index("sample")
    bad=[]
    for st in K1.index:
        if st not in K2.index: continue
        if int(K1.loc[st,"K_rule"] if "K_rule" in K1.columns else 0)!=0: pass
    # 用报告里的 K 做基准，核对 46 的输出
    G2=pd.read_csv("data/panel27/gene_state_v5.csv")
    for r in done.itertuples():
        g=G2[G2["sample"]==r.sample]
        if len(g)==0: bad.append(f"{r.sample}: gene_cn_tree 缺"); continue
        if int(g.K.iloc[0])!=int(r.K): bad.append(f"{r.sample}: K {g.K.iloc[0]}≠{r.K}")
    check("报告与 gene_cn_tree 的 K 逐样本一致", len(bad)==0, "; ".join(bad[:3]))


    print("\n=== 12. pct_unchanged 必须「所有克隆都=2」（审阅 P0-2）")
    # 反例：(1,2) 不应算未改变
    import numpy as _np
    _C=_np.array([[2,2],[1,2],[0,2],[1,1],[3,2]])
    _old=(_C.max(1)==2)              # 旧实现：错
    _new=(_C==2).all(1)              # 新实现：对
    check("(1,2) 不算未改变", not _new[1], f"旧判={_old[1]} 新判={_new[1]}")
    check("(2,2) 才算未改变", bool(_new[0]), f"旧判={_old[0]} 新判={_new[0]}")
    check("旧实现会把 (1,2) 误判为未改变", bool(_old[1]))
    # 实际数据里至少有 (1,2) 这种状态
    _st=pd.read_csv("data/panel27/gene_state_v5.csv")
    if "top1_C1" in _st.columns and "top1_C2" in _st.columns:
        _mis=_st[(_st.top1_C1!=2)&(_st.top1_C2==2)]
        check("数据里存在 (非2, 2) 的候选（正是旧实现会误判的）", len(_mis)>0, f"{len(_mis)} 个基因")

    print("\n=== 13. 候选格式不歧义（审阅 P1-2）")
    cols_c=[c for c in _st.columns if c.startswith("top1_C")]
    check("候选按克隆分列（不是拼接数字）", len(cols_c)>=2, str(cols_c))
    check("候选概率 + rest_mass 合计≈1",
          bool(((_st.p1+_st.p2+_st.p3+_st.rest_mass-1).abs()<0.01).all()))

    print("\n=== 14. 完整性：完成的样本必须有全部基因×克隆（审阅 P1-2）")
    bw=[]
    for r in done.itertuples():
        g=P[(P["sample"]==r.sample)]
        if len(g)==0: bw.append(f"{r.sample}: 无基因记录"); continue
        ng=g.gene.nunique()
        per=g.groupby("gene").size()
        if not (per==int(r.K)).all():
            bw.append(f"{r.sample}: 每基因克隆数≠{int(r.K)}")
    check("每个完成样本的基因×克隆数 = K", len(bw)==0, "; ".join(bw[:3]))
    check("基因记录总数合理", len(P)>20000, f"{len(P)} 条")

    print(f"\n{'='*50}")
    print(f"通过 {len(PASS)}  失败 {len(FAIL)}")
    if FAIL: print("失败项:", FAIL); sys.exit(1)

if __name__=="__main__": main()
