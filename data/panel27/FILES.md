# data/panel27 文件说明（v3）

## 主线（当前版本）

| 文件 | 内容 | 脚本 |
|---|---|---|
| `counts/counts.tsv` | 520 基因 × 27 对 T/N 计数 | 16 |
| `r_matrix_fixed.tsv` | 每基因 r（14,040 行） | 29 |
| `baf_per_event.csv` | 每样本每事件的 BAF 统计 | 28 |
| `rho_from_loh_baf.csv` | **★ 纯度 ρ（26/27，v3 公式已修正）** | 27 |
| `subclone_ccf.csv` | 每样本每事件的 dev/se | 17 |
| `baf_states.csv` | 等位状态 | 18 |
| **`adaptive_k_v2.csv`** | **★ 克隆比例（6 双克隆 / 20 单克隆 / 1 无法判定）** | 30 |
| **`gene_cn_v3.csv`** | **★ 逐基因 CN + 后验 + 歧义集合** | 38 |
| `gene_cn_v3_summary.csv` | 每样本后验/唯一解/AMP 数 | 38 |
| `hmm_events.csv` | 事件级 HMM 归属 | 36 |
| `holdout_events.csv` | 事件留出验证 R²=0.713 | 39 |
| `consistency_event.csv` / `consistency_gene.csv` | 自洽性 | 24 |

## 已作废（保留对照）

| 文件 | 作废原因 |
|---|---|
| `adaptive_k.csv` | v1，观测模型用小信号近似 `d` 而非 `2^d−1` |
| `hmm_tri_gene.csv` / `hmm_tri_summary.csv` | v2，逐基因强制 CA≥CB（错）且 K=1 被塞第二克隆 |
| `hmm_gene_cn.csv` / `hmm_summary.csv` | v2，σ 用相邻差分估计（把生物学变异算进噪声） |
| `clone_cn_per_gene.csv` | 无 HMM 的整数对解 |
| `clone_structure_*.csv` / `clone_genotypes.csv` | 被 30 取代 |
| `matrix_decomp.csv` | 被 30 取代 |
| `subclone_bic*.csv` / `ccf_*.csv` / `k2_event_level.csv` | BIC 选 K 系列（已弃用） |

## 探索过程（支撑文档论证）

| 文件 | 支撑 |
|---|---|
| `int_pair_*.csv` / `window_*.csv` / `loop_*.csv` / `gene_level_*.csv` / `iterative_expand.csv` | docs/20、22、23 |
| `w_vs_cmed.csv` / `absolute_cn_from_bafrho.csv` | docs/17 |
| `arm_partial_*.csv` / `prior_variants.csv` | docs/16 |
| `A_k2_with_baf.csv` / `B_k3.csv` / `C_kappa_to_rho.csv` | docs/15 |
| `subclone_summary.csv` / `pairs27.tsv` | docs/11、15 |
