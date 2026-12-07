#!/usr/bin/env python3
"""
v3 回归测试：覆盖评审要求的四类情形

1. CNLOH 纯度公式（已知 p -> 已知 ρ）
2. HETDEL 纯度公式
3. 真正的 K=1 样本：只输出单 CN，不出现 CA/CB
4. 双克隆样本：A/B 在不同基因上可以交叉（CA>CB 与 CA<CB 同时存在）
5. 三个 IHC 确认 MTAP 缺失样本：CN=0 且后验 >0.9

用法: /root/miniconda3/bin/python scripts/40_regression.py
"""
import sys
import numpy as np, pandas as pd

PASS=[]; FAIL=[]

def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

def rho_cnloh(p): return 1 - 2*p
def rho_hetdel(p): return (2*p-1)/(p-1)

def main():
    print("=== 1. 纯度公式")
    # 肿瘤 (2,0)，ρ=0.5 -> A=1.5,B=0.5,p=0.25
    check("CNLOH p=0.25 -> ρ=0.50", abs(rho_cnloh(0.25)-0.50)<1e-9, f"得到 {rho_cnloh(0.25):.4f}")
    check("CNLOH p=0.30 -> ρ=0.40", abs(rho_cnloh(0.30)-0.40)<1e-9, f"得到 {rho_cnloh(0.30):.4f}")
    check("CNLOH p=0.50 -> ρ=0.00", abs(rho_cnloh(0.50)-0.00)<1e-9)
    # 肿瘤 (1,0)，ρ=0.5 -> A=1,B=0.5,total=1.5,p=1/3
    check("HETDEL p=1/3 -> ρ=0.50", abs(rho_hetdel(1/3)-0.50)<1e-6, f"得到 {rho_hetdel(1/3):.4f}")

    print("\n=== 2. 纯度表")
    R=pd.read_csv("data/panel27/rho_from_loh_baf.csv")
    check("ρ 有估计的样本数 = 26", int(R.rho.notna().sum())==26, f"{int(R.rho.notna().sum())}")
    check("ρ 范围在 (0.1, 0.95)", R.rho.dropna().between(0.1,0.95).all(),
          f"{R.rho.min():.2f}–{R.rho.max():.2f}")

    print("\n=== 3. K 选择的状态分布")
    A=pd.read_csv("data/panel27/adaptive_k_v2.csv")
    check("27 个样本全部有记录", len(A)==27, f"{len(A)}")
    print("     ", A.model.value_counts().to_dict())
    n_dual=int((A.model=="双克隆").sum()); n_single=int((A.model!="双克隆").sum())
    check("双克隆 + 单克隆 = 27", n_dual+n_single==27, f"{n_dual}+{n_single}")

    print("\n=== 4. 基因级结果：K=1 不出现 CA/CB")
    G=pd.read_csv("data/panel27/gene_cn_v3.csv")
    single=G[G.model!="双克隆"]; dual=G[G.model=="双克隆"]
    check("单克隆样本无 CA/CB 列取值", single.get("CA", pd.Series(dtype=float)).isna().all(),
          "CA 全为 NaN")
    check("单克隆有 CN 列且非空", "CN" in single.columns and single.CN.notna().all())
    check("双克隆有 CA/CB 且非空", "CA" in dual.columns and dual.CA.notna().all())

    print("\n=== 5. A/B 在基因间可交叉（未被逐基因三角约束）")
    both = (dual.CA>dual.CB).any() and (dual.CA<dual.CB).any()
    check("双克隆中同时存在 CA>CB 与 CA<CB", both,
          f"CA>CB {int((dual.CA>dual.CB).sum())} 个, CA<CB {int((dual.CA<dual.CB).sum())} 个")

    print("\n=== 6. IHC 验证：三个 MTAP 缺失样本")
    for s in ["PT19","PT21","PT25"]:
        d=G[(G["sample"]==s)&(G.gene.isin(["CDKN2A","CDKN2B","MTAP"]))]
        if not len(d): check(f"{s} 有记录", False); continue
        if d.model.iloc[0]=="双克隆":
            zero=(d.CA==0)&(d.CB==0)
        else:
            zero=(d.CN==0)
        ok=bool(zero.all()) and float(d.post.min())>0.9
        check(f"{s} MTAP/CDKN2A/CDKN2B 全部 CN=0 且后验>0.9", ok,
              f"CN={d.get('CN', d.get('CA')).tolist()}, 后验={d.post.tolist()}")

    print("\n=== 7. HMM 平滑效果")
    print("    (逐样本中位后验见 gene_cn_v3_summary.csv)")
    S=pd.read_csv("data/panel27/gene_cn_v3_summary.csv")
    check("单克隆平均后验 > 0.85", float(S[S.model!="双克隆"].mean_post.median())>0.85,
          f"{S[S.model!='双克隆'].mean_post.median():.3f}")
    check("双克隆平均后验 < 单克隆（歧义更大）",
          float(S[S.model=="双克隆"].mean_post.median()) < float(S[S.model!="双克隆"].mean_post.median()))

    print(f"\n{'='*50}")
    print(f"通过 {len(PASS)}  失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL); sys.exit(1)

if __name__=="__main__": main()
