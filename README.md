# 胃癌 panel 亚克隆分解与克隆树（subclone）

> **术语与符号以 [`docs/00_术语与符号.md`](docs/00_术语与符号.md) 为唯一权威。**
> `w_k` = 克隆 $k$ 占**肿瘤细胞**的比例；`clone_k_pct` = 占**全样本**的比例（$100\rho w_k$）。

用 520 基因胃癌靶向 panel（27 例配对 T/N BAM）+ 文献 CNV 事件先验，
分解出**正常 + 若干肿瘤克隆**的比例与**系统树**，并给出**逐基因逐克隆的 CN 概率分布**。

**本目录自包含**（约 56 MB）：输入副本、脚本、结果、文档齐全。

---

## 0. 一条命令跑完

```bash
/root/miniconda3/bin/python scripts/50_pipeline.py            # 只补缺失步骤
/root/miniconda3/bin/python scripts/50_pipeline.py --force    # 全部重跑
```

输出 `data/panel27/final_report.csv`。

---

## 1. 当前能力

| 能力 | 状态 | 关键数字 |
|---|---|---|
| **纯度 ρ** | ✅ | BAF-LOH 独立估计，**26/27 例**；与 FACETS r=0.765 |
| **每样本克隆数 K** | ✅ | **26 例全部 K=2**（K=3 留出证据 0/26 强，中位仅 +0.5）；见 docs/53 |
| **系统树** | ✅ | 当前 K=2，全部 `(c1,c2)` |
| **等位特异性** | ✅ | BAF 逐位点混合（未定相 SNP 各 50/50），SNP 比例与深度联合似然 |
| **各克隆比例 $w$** | ⚠️ | 有，但是拟合参数，不是细胞比例 |
| **逐基因逐克隆 P(CN)** | ✅ | **全 520 基因都算**（含先验未覆盖的），永远给分布（`gene_cn_prob_v5.csv`）|
| **P(CN) 的可信度** | ✅ | 平均后验 0.696，后验≥0.8 占 44%，IHC 三例全对 |
| **绝对 CN 尺度** | ⚠️ | $c_{med}$ 固定为 2（数据偏好，见 docs/25）|
| **K≥4** | ❌ | R² 无增益，且 24/26 出现 $w=0.05$ 人造小克隆 |

**外部验证**：3 个 IHC 确认 MTAP 缺失的样本，全部判为 **CN=0**（后验 0.95–1.00）。

---

## 2. 数据流

```
data/external/baf_sites_27.tsv  ─┬─ 27_rho_from_baf.py ──► rho_from_loh_baf.csv  (ρ)
                                 └─ 28_baf_per_event.py ─► baf_per_event.csv

data/panel27/counts/counts.tsv
        │  29_build_r_matrix.py（调用 vendor/A2_normalize.py）
        ▼
data/panel27/r_matrix_fixed.tsv        每基因 r
        │  17_subclone_ccf.py
        ▼
data/panel27/subclone_ccf.csv          每样本 × 每事件
        │  18_baf_states.py
        ▼
data/panel27/baf_states.csv            等位状态
        │  69_combined_prior.py           ← 文献 + scDNA 合并先验
        │  85_joint_v2.py                 ← **联合模型（深度+BAF）+ 双向留出选 K（核心）**
        │  45_tree_k.py                   ← 子集和建树（备选结构）
        │  46_gene_hmm_tree.py            ← **逐基因逐克隆 P(CN)**
        ▼  50_pipeline.py
data/panel27/final_report.csv          ★ 最终报告
```

---

## 3. 脚本

### 当前主线（只跑这些）
| 脚本 | 作用 |
|---|---|
| `29_build_r_matrix.py` | counts → r_matrix |
| `27_rho_from_baf.py` | **纯度 ρ** |
| `28_baf_per_event.py` | 每事件 BAF |
| `17_subclone_ccf.py` | 事件偏差 |
| `18_baf_states.py` | 等位状态 |
| `42_k_sweep.py` | （历史）K 扫描 |
| `43_tree_subsets.py` | （历史）子集和 → 树 |
| `44_tree_constrained.py` | （历史）树约束 + 全长验证朝向，已不在主线 |
| **`45_tree_k.py`** | **clade 约束下选 K（支持 2/3/4）** |
| **`46_gene_hmm_tree.py`** | **逐基因逐克隆 P(CN)** |
| **`50_pipeline.py`** | **一条命令跑完全部** |

### 验证
| 脚本 | 作用 |
|---|---|
| `40_regression.py` | 17 项回归测试 |
| `39_holdout_events.py` | 事件留出验证（R²=0.713） |
| `00_verify_all.py` | 15 项数据检查 |

### 已作废（保留对照）
`23`（小信号近似）、`35`（σ 估错）、`37`（逐基因三角约束）、
`41`（K 用交叉验证但未加树约束）、`19–22/25/26/31–34/38`（被 45/46 取代）

### 方法学（scDNA / 伪 bulk，第一路线）
`03–12`：CopyKit、rcCAE、伪 bulk、NNLS、NMF、可辨识性证明、配对实验

---

## 4. 结果 ↔ 文档

| 文档 | 内容 |
|---|---|
| **`00`** | **术语与符号（唯一权威）** |
| `01–05` | 模型梳理、可辨识性证明、概念定义 |
| `06` | 老工具的精确数学 |
| `07–08` | 两个队列资产、配对关系 |
| `09–10` | 先验表构建与对齐 |
| `11–14` | 真实数据首轮尝试、BAF 接入、事件级枚举、克隆结构 |
| `15–17` | BAF 通道、K=3 失败、κ→ρ 与 c_med |
| `18–20` | 三组分分解、自适应 K v1、闭环扩展 |
| `21` | 审阅意见修订 v2 |
| `22` | 全基因归属与分辨率极限 |
| `23` | 整数对解法 |
| `24–25` | 距离加权 HMM、三角约束与纯合缺失 |
| `26` | 审阅修订 v3（三条 bug） |
| `27` | K 选择的口径问题 |
| `28` | K=1..5 扫描 |
| `29` | 建树（子集和模型） |
| `30` | 树约束 + 全基因组验证朝向 |
| `31` | 整合流水线与最终报告 |
| **`32`** | **K 升到 3 与每样本树** |
| **`33`** | **逐基因 CN 概率 + snr 解释** |

---

## 5. 关键文件

| 文件 | 内容 |
|---|---|
| `data/panel27/final_report.csv` | **★ 最终报告（27 行）** |
| `data/panel27/tree_k.csv` | 每样本 K × 拓扑 × w × R² |
| `data/panel27/gene_cn_prob.csv` | **★ 逐基因逐克隆 P(CN=0..4)+期望+熵（29,374 行）** |
| `data/panel27/gene_cn_tree.csv` | 逐基因的 MAP 克隆 CN |
| `data/panel27/rho_from_loh_baf.csv` | 纯度 ρ（26/27） |
| `data/panel27/r_matrix_fixed.tsv` | 每基因 r（14,040 行） |
| `data/prior/gastric_cnv_prior.csv` | 44 个事件先验表 |
| `data/panel27/FILES.md` | 每个数据文件的说明 |

---

## 6. 复现

```bash
cd /personal_fast_storage/subclone
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/root/miniconda3/bin/python scripts/50_pipeline.py --force
```

---

## 7. 外部依赖

**已复制进本目录**：`data/external/baf_sites_27.tsv`（1.4 MB）

**仅重建上游时需要**（产物已在本地）：
- `/projects/.../BeiZhong`：BAM pileup，只被 `16_run_multicov.py` 用
- `GC_zgca_hy_cnv_try/code_261204/resources/panel520.chr.bed`：只被 `13` 用

---

## 8. 已知边界（重要）

1. **$c_{med}$ 不可识别**——中心化后 `median(c̄)=c_med` 恒等成立。固定 **2**：
   在 CN≤3/≤4 限制下，$c_{med}=2$ 的整数格自洽率最高（docs/25）。
2. **$w$ 不是细胞比例**——它是"让拟合最好的混合系数"。要变成细胞比例需要独立锚。
3. **少数克隆判不出来**——$\mathrm{snr}=w/\sigma_{dose}$，$w<0.2$ 时 <1。
   $w<0.2$ 的克隆，其逐基因 CN 的最大概率只有 0.53（docs/33）。
4. **CN 上限 4**——超过 4 的高拷贝扩增概率被挤到 `P(CN4)`。
5. **K≥4 不可信**——24/26 出现 $w=0.05$ 人造小克隆。
6. **QC**：count_T 与 count_N 均需 ≥2000；GATA4(584/806)、HLA-C(328/72) 已剔除。
7. **v1/v2 结果作废**——只在 docs 中保留对照。

---

## 9. 不能对外说

| 说法 | 为什么不能 |
|---|---|
| "某样本有 K 个真实亚克隆" | $w$ 是拟合参数 |
| "$w$ 是细胞比例" | 同上 |
| "某基因在某克隆里一定是 CN=x" | 只有 $w>0.35$ 时最大概率才 >0.95 |
| "K=3 比 K=2 生物学上更对" | 只能说"三成分模型拟合显著更好" |

---

## 附：哪些数据没入库

为控制仓库体积，以下**原始数据**未纳入 git（`.gitignore` 已排除）：

| 数据 | 体积 | 说明 |
|---|---|---|
| `GC_scDNA_matrix.zip` | 111 MB | Stanford 胃癌 scDNA，6 样本 × 154,423 bin |
| `data/scdna_gc/extract/` | 11 GB | 上面这个 zip 解压后的 CNV 矩阵 |
| `GC_scRNA_filtered.zip` | 89 MB | 8 样本 × 33,538 基因（10X filtered）|
| `data/scrna_gc/GC_scRNA_filtered/` | 83 MB | 上面这个 zip 解压后的矩阵 |
| `data/scdna/copykit_BL1/cells_f32.bin` | 34 MB | 旧的 copykit 基准数据 |

**所有从这些数据派生出来的结果都已入库**（均 <3 MB）：

- `data/scdna_gc/*_clone_gene_cn.csv`（克隆 × 520 基因的 CN）
- `data/scdna_gc/validation.csv`（伪 bulk 验证）
- `data/baf_panelcnv/`（panelcnv 的 ρ 与逐基因 LOH）

**需要复现时**：把两个 zip 放回仓库根目录，`scripts/60_scdna_to_panel.py` 会自动解压并使用。
