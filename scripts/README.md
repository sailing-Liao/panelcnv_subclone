# scripts 说明

## 编号含义
- `00–02`：验证与初始化
- `03–12`：scDNA / 伪 bulk 方法学（第一路线，保留为基准）
- `13–16`：真实 panel 数据准备、先验表
- `17–24`：事件级分解（发展期）
- `25–29`：闭环扩展、数据重建
- `30–41`：v2/v3 修订（含已作废的尝试）
- **`42–46`：当前主线**
- **`50`：端到端流水线**

## 当前主线（跑这些就够）
```
29_build_r_matrix.py    counts -> r_matrix
27_rho_from_baf.py      纯度 rho
28_baf_per_event.py     每事件 BAF
17_subclone_ccf.py      事件偏差
18_baf_states.py        等位状态
42_k_sweep.py           K=1..4 连续块扫描
43_tree_subsets.py      子集和 -> 树
44_tree_constrained.py  树约束 + 全长验证朝向
45_tree_k.py            clade 约束下选 K         <- 核心
46_gene_hmm_tree.py     逐基因逐克隆 P(CN)       <- 核心
50_pipeline.py          一条命令跑完
```

## 已作废
| 脚本 | 原因 |
|---|---|
| `23_adaptive_k.py` | 观测模型用 `d` 而非 `2^d−1` |
| `35_hmm_distance.py` | σ 用相邻差分，把生物学变异算进噪声 |
| `37_hmm_triangular.py` | 逐基因强制 CA≥CB（错），K=1 被塞第二克隆 |
| `38_gene_hmm_v3.py` | 被 46 取代（不支持 K=3 树约束）|
| `41_k_selection_cv.py` | CV 可行但未加树约束，K=2/3 判断偏 |

## 命名注意
`vendor/A2_normalize.py` 复制自 `GC_zgca_hy_cnv_try/code_261204/A_normalize/normalize.py`（未修改），
用于让 `29_build_r_matrix.py` 能独立重建 r_matrix。
