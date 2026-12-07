# scDNA 数据收集（第一轮）

> 目标：拿到**每个细胞的拷贝数谱**，用于"伪造已知组成的 bulk"。
> 判断标准不是数据大不大，而是：能不能在 40 KB/s 级别的网络下真正落到本地。

---

## 1. 网络实测（2026-12-06，本机）

这一轮花了不少时间在"能不能下"上面，结论先写在这里，后面每次收数据都按这个走。

| 通道 | 实测 | 结论 |
|---|---|---|
| `ftp.ncbi.nlm.nih.gov`（GEO/SRA） | 单连接 **≈11 KB/s**，4 并行 ≈41 KB/s | 只适合抓 KB–MB 级小文件；BAM/FASTQ（GB 级）**不可行** |
| `eutils.ncbi.nlm.nih.gov`（esearch/esummary） | 通，但大响应会断 | 好用，注意分批 |
| `api.github.com` / `codeload.github.com` | 单连接 ≈15–20 KB/s，且**HTTP/2 经常 CANCEL** | 需 `--http1.1` + 重试 |
| **`gh-proxy.com`**（GitHub 镜像） | **≈125–219 KB/s，一次成功** | ✅ **首选** |
| `raw.githubusercontent.com` | 不通（000） | 用 gh-proxy 代 |
| `zenodo.org` / `api.figshare.com` | **403**（"unusual traffic"，地区性封锁） | ❌ 暂不可用 |
| `www.nature.com` / `cell.com` / OUP | 403/303 | 正文拿不到，只能靠 PMC / 摘要 |

一句话：**GitHub（走 gh-proxy）+ GEO 小文件** 是当前唯一可用的两条路。

---

## 2. 已到手的数据

### 2.1 CopyKit 示例集（主力）

| 项 | 值 |
|---|---|
| 来源 | `github.com/navinlabcode/copykit` → `data/copykit_obj_filt_rle.rda`（138 KB 级） |
| 细胞 | **790**（原始 1502，过滤后 790） |
| bin | **11268**（全基因组顺序索引） |
| 值 | 分段 **ratio**（二倍体 ≈ 1.0，全局 0.11–3.49，中位 0.94） |
| 每细胞分档 | 60–175 个 segment |
| 坐标 | ⚠️ **没有**。copykit 的 `hg19_rg` 骨架是 12205 bin，与本对象 11268 不一致（推测去掉了低覆盖 bin），只保留顺序 |
| 本地 | `data/scdna/copykit_BL1/cells_f32.bin` + `cells_meta.json` |

细胞名形如 `PMTC6LiverC100DL1S2_S100_L001_R1_001`，是 PDX/肝转移模型的单细胞文库编号。
文档里称其为 "BL1 example dataset"。

**结构检查**（`scripts/03_explore_scdna.py`）：

- 每个细胞的全局 mean ratio 都 ≈1.000（0.996–1.004）→ **数据已按细胞做过总量归一化**；
- 跨细胞逐 bin CV 中位 0.068；
- PCA：PC1 仅 9.6%，前 3 轴 21.6% → 没有压倒性的批次主成分；
- KMeans silhouette：**k=3 最优（0.435）**，簇大小 691 / 70 / 29；
- 三个簇的平均谱两两差异 0.055–0.084（约 14–21% 的 bin 偏离 0.25 以上）。

**判断**：有主克隆 + 两个小亚克隆，比例约 87 : 9 : 4，属于"亚克隆信号弱但真实"的情形 —— 恰好是我们想练的那种，不是白送。

### 2.2 rcCAE 示例集（raw read counts，备用）

| 项 | 值 |
|---|---|
| 来源 | `github.com/zhyu-lab/rccae` → `data/example.txt`（2.7 MB） |
| 细胞 | **500** |
| bin | **1380**，500 kb，⚠️ **只有 chr1–3** |
| 值 | **整数 read count**，每 bin 中位 202，每细胞中位 10.2 万 reads（chr1–3） |
| 附赠 | 每个 bin 的 GC content 与 mappability |
| 本地 | `data/scdna/rccae_10x_chr123/counts.npz` + `meta.json` |

**价值**：有**整数计数**，可以真实地模拟深度、Poisson 噪声、GC 偏倚；也是 10x Genomics 的 scDNA（合并 BAM 计数）。
**局限**：只有 chr1–3，染色体级事件覆盖不全。

### 2.3 拿到但暂不用

| 数据 | 内容 | 为什么先不用 |
|---|---|---|
| SCARLET `data/CRC2/CRC2.csv`（66 KB） | 结直肠 scDNA 的**突变位点** variant/total 计数，非 CN | 是 SNV/CCF 路线，不是 CN 分解 |

---

## 3. 看过但排除的候选

| 来源 | 规模 | 排除原因 |
|---|---|---|
| GEO `GSE142750` | RAW.tar 352 MB | 实际是 **scRNA**（barcodes/genes/matrix），不是 scDNA；且 352 MB / 11 KB/s ≈ 9 小时 |
| `GSE261713`（单细胞基因组+转录组，乳腺） | RAW.tar 4.7 GB | 体积不可接受 |
| `zenodo 7517412`（TreeAlign，scDNA + CN profiles，76 MB） | — | Zenodo 403 |
| 胃癌 `P5931` scDNA/scRNA | — | 原始数据在 dbGaP（phs001711/001818，受控访问） |
| `seasoncloud/Alleloscope` | 458 MB | 体量偏大；但它是**等位基因特异 CN + 克隆**，值得作为后续目标（见 §5） |
| `hung-ching-chang/scCNVBench` | 160 MB | 待评估 |
| `TiedemannLab/sciCNV` | 10 MB | 是 CTC（循环肿瘤细胞），不是原发瘤 |
| `PRJNA498809`（NCI-N87 scDNA，1005 cells × 154423 bins） | 原始 10x 数据 GB 级 | 只有原始 reads，没有现成矩阵 |

---

## 4. "伪造 bulk" 的接口

两个数据集形态不同，但都能落到同一个抽象：

```
cells x bins  的矩阵 M，外加
  - bin 的基因组顺序 / 坐标（copykit 只有顺序）
  - 每细胞测序深度 d_i（copykit 已归一化，无绝对深度）
```

伪造 bulk 就是：

$$
M_{\text{bulk}} = \sum_{i} w_i \, M_i , \qquad w_i \ge 0,\ \sum_i w_i = 1
$$

- **copykit**（ratio）：直接线性加权即可，加权后仍是 ratio；
- **rccae**（counts）：先按细胞深度归一化成 ratio，再按目标总深度 `D` 重采样成 Poisson 计数：

$$
y_b \sim \mathrm{Poisson}\!\left(D \cdot \frac{\sum_i w_i c_{i,b}}{\sum_i w_i \sum_b c_{i,b}}\right)
$$

这样"真值"是**我们自己设定的 w**，算法要把它恢复出来。

---

## 5. 下一轮要补的两类数据

1. **第二个全基因组 scDNA 数据集**（换癌种/换平台），用来验证不是只对 copykit 有效。
   优先看 `scCNVBench`（160 MB，能用 gh-proxy 拉到 ≈15 分钟）。
2. **带等位基因特异信息的 scDNA**（Alleloscope 一类）。
   原因：v0.1 模型里那些 `A/B`、`C/D`、`E/F` 等位基因标签，本质上需要 allele-specific CN 才讲得通；
   只有总 CN 的话，"等位基因"只是一个形式标签。这决定了后面能不能做真正的
   "克隆 + 等位基因"联合分解，而不只是"混合比例"。
