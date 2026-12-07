#!/usr/bin/env python3
"""
一个严格的不可辨识性证明（构造性，不是数值搜索）。

模型
    y[s,b] = (1-ρ_s)·n_b + (ρ_s/2)·Σ_k w_sk·c[k,b],   n_b = 1,  Σ_k w_sk = 1

命题
    若所有 c[k,b] ≥ 1，则 (ρ, W, C) 与 (ρ/2, W, 2C-2) 产生**完全相同**的观测。

证
    记 z = W c。第二组给出
        z' = W(2c-2) = 2Wc - 2·W·1 = 2z - 2
    代入 ρ' = ρ/2：
        (1-ρ')n + (ρ'/2)z' = (1-ρ/2) + (ρ/4)(2z-2)
                            = 1 - ρ/2 + ρz/2 - ρ/2
                            = 1 - ρ + ρz/2
                            = (1-ρ)n + (ρ/2)z        ∎

也就是说：**只看 bulk 的 read-depth ratio、只看一个常数正常基线时，
"纯度减半 + 克隆拷贝数翻倍再平移 2" 永远是一个等价的解。**
这不是优化器的问题，是模型本身的问题。

推论：纯度必须靠**外部信息**钉住（临床纯度、等位基因失衡、整数性 + 足够多的
非镜像事件、多平台/多样本约束），而不能单靠 read-depth 分解"估"出来。

用法: /root/miniconda3/bin/python scripts/11_identifiability.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    rng = np.random.default_rng(0)
    B = 3000
    K, S = 3, 2

    # 整数拷贝数谱，全部 ≥ 1（这是命题的前提）
    C = rng.integers(1, 4, size=(K, B)).astype(float)
    W = np.vstack([rng.dirichlet(np.ones(K)) for _ in range(S)])
    rho = np.array([0.40, 0.65])
    n = np.ones(B)

    def forward(rho_, W_, C_, n_=n):
        return (1 - rho_)[:, None] * n_[None, :] + (rho_[:, None] / 2.0) * (W_ @ C_)

    Y1 = forward(rho, W, C)

    # 等价解：纯度减半 + 拷贝数 2C-2
    rho2 = rho / 2.0
    C2 = 2.0 * C - 2.0
    Y2 = forward(rho2, W, C2)

    dev = float(np.max(np.abs(Y1 - Y2)))
    print("=" * 70)
    print("构造性证明：ρ 减半 + C -> 2C-2 给出完全相同的观测")
    print("=" * 70)
    print(f"  原始     ρ = {rho}")
    print(f"  等价解   ρ = {rho2}")
    print(f"  C 的范围 {C.min():.0f}..{C.max():.0f}  ->  2C-2 的范围 {C2.min():.0f}..{C2.max():.0f}")
    print(f"  两组观测的最大绝对差 = {dev:.3e}")
    print(f"  {'PASS' if dev < 1e-12 else 'FAIL'}: 数据上完全无法区分")

    # 反过来看：如果拿其中一组的 (ρ, C) 去当"真值"检验另一组，会怎样
    print("\n  同一份 Y，两种自洽解释：")
    for name, r, c in (("解释 A", rho, C), ("解释 B", rho2, C2)):
        print(f"    {name}: ρ={np.round(r,3)}  C 均值={c.mean():.3f}  "
              f"重建误差={np.max(np.abs(Y1 - forward(r, W, c))):.1e}")

    # ---- 什么时候能打破：n 不是常数（有等位基因/区段特异结构）时
    print("\n  反例：把正常基线 n 换成非同源的（模拟不同区段正常拷贝数不同）")
    n2 = 1.0 + rng.normal(0, 0.25, B)
    Y3 = forward(rho, W, C, n2)
    Y4 = forward(rho2, W, C2, n2)
    dev2 = float(np.max(np.abs(Y3 - Y4)))
    print(f"    两组观测的最大绝对差 = {dev2:.3e}  "
          f"{'-> 简并被打破' if dev2 > 1e-6 else '-> 仍然简并'}")

    os.makedirs("results", exist_ok=True)
    res = {"max_dev_flat_normal": dev, "max_dev_varying_normal": dev2,
           "rho": rho.tolist(), "rho_alt": rho2.tolist(),
           "C_min": float(C.min()), "C_max": float(C.max()),
           "note": "rho 减半 + C->2C-2 是精确等价解（n 为常数时）"}
    json.dump(res, open("results/identifiability.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n结果写入 results/identifiability.json")


if __name__ == "__main__":
    main()
