#!/usr/bin/env python3
"""
sim_v0.1 校验与最小反演演示。

用法: python3 scripts/verify_v0_1.py

做三件事:
1) 用 model.json 里的基因型矩阵正向生成等位基因计数, 与对话中给出的观测值逐项比对;
2) 复算各基因的样本平均 CN, 与对话中的 1.712 / 2.320 / 1.976 / 2.0 / 1.2 比对;
3) 在"基因型已知、比例未知"的前提下, 用非负最小二乘反解 7 个细胞群体的比例,
   看能否精确恢复 A:A':A''=5:2:3, B:B':B''=3:5:2。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_PATH = os.path.join(HERE, "..", "data", "sim_v0.1", "model.json")


def load_spec():
    with open(SPEC_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def expand_genes(spec):
    """把 same_as_g4 之类的引用展开成具体基因。"""
    genes = {}
    for name, gene in spec["genes"].items():
        if isinstance(gene, str):
            src = gene.replace("same_as_", "")
            genes[name] = json.loads(json.dumps(spec["genes"][src]))
            genes[name]["role"] = "lineage_marker"
        else:
            genes[name] = gene
    return genes


def genotype_matrix(spec, genes, gene_name):
    groups = spec["cell_groups"]
    gene = genes[gene_name]
    n_alleles = len(gene["genotypes"][groups[0]])
    mat = np.zeros((len(groups), n_alleles))
    for r, g in enumerate(groups):
        mat[r, :] = gene["genotypes"][g]
    return mat


def nnls(A, b, n_iter=20000, tol=1e-14):
    """极简非负最小二乘 (投影梯度), 够这个玩具问题用。"""
    x = np.zeros(A.shape[1])
    L = np.linalg.norm(A, 2) ** 2
    step = 1.0 / L
    for _ in range(n_iter):
        grad = A.T @ (A @ x - b)
        x_new = np.maximum(0.0, x - step * grad)
        if np.max(np.abs(x_new - x)) < tol:
            x = x_new
            break
        x = x_new
    return x


def check(name, got, want, tol=1e-9):
    ok = abs(got - want) <= tol
    flag = "OK " if ok else "FAIL"
    print(f"  [{flag}] {name:<28s} got={got:<12.6g} want={want:<12.6g}")
    return ok


def main():
    spec = load_spec()
    genes = expand_genes(spec)
    groups = spec["cell_groups"]
    scale = spec["scale"]
    p = np.array([spec["proportions_sample"][g] for g in groups])

    print("=" * 72)
    print("1) 正向生成等位基因计数, 与给定观测比对")
    print("=" * 72)

    observed = {
        "g1": [15, 15, 2, 2, 6.4, 2.4],
        "g2": [15, 15, 1.6, 1.6, 16, 8.8],
        "g3": [15, 15, 2, 1.4, 8, 8],
        "g4": [15, 15, 2, 2, 8, 8],
    }
    obs_cn = {"g1": 1.712, "g2": 2.320, "g3": 1.976, "g4": 2.0}

    all_ok = True
    for gname, want in observed.items():
        C = genotype_matrix(spec, genes, gname)          # (7 x 6) 拷贝数
        pred = scale * (p @ C)                           # 6 个等位基因的期望计数
        print(f"\n{gname}  等位基因 {spec['allele_labels']}")
        for k, (a, b) in enumerate(zip(pred, want)):
            all_ok &= check(f"{gname}-allele{k}", a, b)
        all_ok &= check(f"{gname} 样本平均 CN", pred.sum() / scale, obs_cn[gname])

    # m 基因: 只有总 CN
    print("\nm (purity marker)")
    C_m = genotype_matrix(spec, genes, "m")
    cn_m = (p @ C_m).sum()
    all_ok &= check("m 样本平均 CN", cn_m, 1.2)
    all_ok &= check("m 推出的 purity", 1 - cn_m / 2, 0.40)

    print("\n" + "=" * 72)
    print("2) 反演: 基因型已知 + 比例未知 -> 非负最小二乘求 p")
    print("=" * 72)
    rows, rhs = [], []
    for gname in observed:
        C = genotype_matrix(spec, genes, gname)
        for k in range(C.shape[1]):
            rows.append(scale * C[:, k])
            rhs.append(observed[gname][k])
    A = np.array(rows)
    b = np.array(rhs)
    print(f"  方程数={A.shape[0]}, 未知数={A.shape[1]}, rank(A)={np.linalg.matrix_rank(A)}")
    p_hat = nnls(A, b)

    print(f"\n  {'group':<8s}{'truth':>10s}{'recovered':>14s}{'diff':>12s}")
    for g, want, got in zip(groups, p, p_hat):
        print(f"  {g:<8s}{want:>10.4f}{got:>14.6f}{got - want:>12.2e}")
    all_ok &= check("sum(p_hat)", p_hat.sum(), 1.0, tol=1e-6)
    all_ok &= check("max |p_hat - p|", np.max(np.abs(p_hat - p)), 0.0, tol=1e-6)

    print("\n  还原成亚克隆内部比例:")
    a_idx = [groups.index(x) for x in ["A", "A'", "A''"]]
    b_idx = [groups.index(x) for x in ["B", "B'", "B''"]]
    a_ratio = p_hat[a_idx] / p_hat[a_idx].sum() * 100
    b_ratio = p_hat[b_idx] / p_hat[b_idx].sum() * 100
    print(f"    A  : {np.round(a_ratio, 2)}   (truth 50 : 20 : 30)")
    print(f"    B  : {np.round(b_ratio, 2)}   (truth 30 : 50 : 20)")
    print(f"    A:B  = {p_hat[a_idx].sum():.4f} : {p_hat[b_idx].sum():.4f}  (truth 0.20 : 0.80)")

    print("\n" + "=" * 72)
    print("RESULT:", "PASS" if all_ok else "FAIL")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
