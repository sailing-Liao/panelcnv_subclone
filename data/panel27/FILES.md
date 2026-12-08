# data/panel27 文件说明（v4，最终版）

## 主线（当前）

| 文件 | 内容 | 脚本 |
|---|---|---|
| `counts/counts.tsv` | 520 基因 × 27 对 T/N 计数 | 16 |
| `counts/bam_order.tsv` | T/N 列对应 | 15 |
| `r_matrix_fixed.tsv` | 每基因 r（14,040 行） | 29 |
| `baf_per_event.csv` | 每样本每事件的 BAF 统计 | 28 |
| **`rho_from_loh_baf.csv`** | **纯度 ρ（26/27）** | 27 |
| `subclone_ccf.csv` | 每样本每事件的 dev/se | 17 |
| `baf_states.csv` | 等位状态 | 18 |
| `k_sweep.csv` | K=1..4 连续块扫描 | 42 |
| `tree_fit.csv` | K=2 的树（子集和） | 43 |
| `tree_orientation.csv` | 树朝向 + 全基因组验证 | 44 |
| **`tree_k.csv`** | **★ 每样本 K×拓扑×w×R²** | 45 |
| **`gene_cn_prob.csv`** | **★ 逐基因逐克隆 P(CN=0..4)+期望+熵** | 46 |
| `gene_cn_tree.csv` | 逐基因的 MAP 克隆 CN | 46 |
| `gene_cn_tree_summary.csv` | 每样本基因级后验/可分辨性 | 46 |
| `tree_k_matrix.csv` | 每事件落在哪个 clade | 45 |
| **`final_report.csv`** | **★ 最终报告（27 行）** | 50 |
| `holdout_events.csv` | 事件留出验证（R²=0.713） | 39 |
| `consistency_event.csv` / `consistency_gene.csv` | 自洽性 | 24 |
| `pairs27.tsv` | 27 对样本清单 | 15 |

## 已作废（保留对照）

| 文件 | 作废原因 |
|---|---|
| `adaptive_k.csv` | v1，观测模型用小信号近似 |
| `adaptive_k_v2.csv` | v2，K 判据未加树约束 |
| `hmm_tri_gene.csv` / `hmm_tri_summary.csv` | v2，逐基因强制 CA≥CB |
| `hmm_gene_cn.csv` / `hmm_summary.csv` | v2，σ 用相邻差分估计 |
| `tree_constrained.csv` | K=2 专用，被 46 取代 |
| `clone_cn_per_gene.csv` | 无 HMM 的整数对解 |
| `clone_structure_*.csv` / `clone_genotypes.csv` | 被后续取代 |
| `matrix_decomp.csv` | 被 45 取代 |
| `subclone_bic*.csv` / `ccf_*.csv` / `k2_event_level.csv` | BIC 选 K 系列 |

## 探索过程（支撑文档论证）

| 文件 | 支撑 |
|---|---|
| `int_pair_*.csv` / `window_*.csv` / `loop_*.csv` / `gene_level_*.csv` | docs/20、22、23 |
| `w_vs_cmed.csv` / `absolute_cn_from_bafrho.csv` | docs/17 |
| `arm_partial_*.csv` / `prior_variants.csv` | docs/16 |
| `A_k2_with_baf.csv` / `B_k3.csv` / `C_kappa_to_rho.csv` | docs/15 |
| `subclone_summary.csv` | docs/11 |
