# data/panel27 文件说明

## 主线（当前版本）

| 文件 | 内容 | 脚本 |
|---|---|---|
| `counts/counts.tsv` | 520 基因 × 27 对 T/N 计数 | 16 |
| `counts/bam_order.tsv` | T/N 列对应 | 15 |
| `r_matrix_fixed.tsv` | 每基因 r（14,040 行） | 29 |
| `baf_per_event.csv` | 每样本每事件的 BAF 统计 | 28 |
| `rho_from_loh_baf.csv` | **纯度 ρ（26/27）** | 27 |
| `subclone_ccf.csv` | 每样本每事件的 dev/se | 17 |
| `baf_states.csv` | 等位状态（CNLOH/HETDEL/HOMDEL/…） | 18 |
| **`adaptive_k_v2.csv`** | **★ 正常%/克隆A%/克隆B%（27 行）** | 30 |
| **`hmm_tri_gene.csv`** | **★ 逐基因 (c_A,c_B)+后验+歧义集合** | 37 |
| `hmm_events.csv` | 事件级 HMM 归属 | 36 |
| `consistency_event.csv` / `consistency_gene.csv` | 自洽性 | 24 |
| `holdout_events.csv` | 事件留出验证（R²=0.71） | 临时脚本 |
| `pairs27.tsv` | 27 对样本清单 | 15 |

## 参考/对照（非当前主线）

| 文件 | 说明 |
|---|---|
| `adaptive_k.csv` | v1，**已作废**（小信号近似，10/27 分类不同） |
| `hmm_gene_cn.csv` | v2 HMM，全局 σ 估错，后验仅 0.48 |
| `clone_cn_per_gene.csv` | 无 HMM 的整数对解 |
| `int_pair_fit.csv` / `int_pair_fixed_w.csv` / `int_pair_genes.csv` | 整数对探索 |
| `window_assign.csv` / `window_gene_assign.csv` / `window_summary.csv` | 10 基因窗口方案 |
| `loop_two_sided.csv` / `loop_gene_assign.csv` / `loop_segments.csv` | 双向闭环 |
| `gene_level_fit.csv` / `gene_level_assign.csv` | 全基因联合估比例 |
| `iterative_expand.csv` | 闭环补事件 |
| `clone_structure_*.csv` / `clone_genotypes.csv` | 克隆结构（被 30 取代） |
| `matrix_decomp.csv` | 三组分分解（被 30 取代） |
| `subclone_bic*.csv` / `ccf_*.csv` / `k2_event_level.csv` | BIC 选 K 系列（已弃用） |
| `w_vs_cmed.csv` / `absolute_cn_from_bafrho.csv` | c_med 敏感性（docs/17） |
| `arm_partial_*.csv` / `prior_variants.csv` | 臂级子段与先验加权（docs/16） |
| `A_k2_with_baf.csv` / `B_k3.csv` / `C_kappa_to_rho.csv` | 三步结果（docs/15） |
| `subclone_summary.csv` | CCF 汇总 |
