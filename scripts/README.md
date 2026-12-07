# scripts 说明

## 编号含义
- `00–02`：验证与初始化
- `03–12`：scDNA / 伪 bulk 方法学（第一路线，保留为基准）
- `13–16`：真实 panel 数据准备、先验表
- `17–24`：事件级分解（v1 发展期）
- `25–29`：闭环扩展、数据重建
- `30–37`：**当前主线**（v2/v3）

## 当前主线（跑这些就够）
```
29_build_r_matrix.py   counts -> r_matrix
28_baf_per_event.py    事件级 BAF
27_rho_from_baf.py     纯度 rho（v3 公式已修正）
17_subclone_ccf.py     事件偏差
18_baf_states.py       等位状态
30_adaptive_k_v2.py    克隆比例（K=1/K=2 同口径）
38_gene_hmm_v3.py      逐基因 CN   <- 当前版本
36_hmm_events.py       事件级 HMM
24_consistency.py      自洽性
39_holdout_events.py   事件留出验证
40_regression.py       回归测试（17 项）
```

## 已作废
- `23_adaptive_k.py`：观测模型用 `d` 而非 `2^d−1`
- `35_hmm_distance.py`：σ 用相邻差分估计，把生物学变异算进噪声
- `37_hmm_triangular.py`：逐基因强制 CA≥CB（错），且 K=1 被塞第二克隆

## 命名注意
`vendor/A2_normalize.py` 复制自 `GC_zgca_hy_cnv_try/code_261204/A_normalize/normalize.py`，
未修改，用于让 `29_build_r_matrix.py` 能独立重建 r_matrix。
