#!/usr/bin/env Rscript
# 把 CopyKit 的示例 scCNA 对象（RLE 分段比值）转成机器可读的二进制矩阵。
#
# 输入: /tmp/copykit_data/copykit_obj_filt_rle.rda  (790 cells x 11268 bins, segment ratio)
# 输出: data/scdna/copykit_BL1/cells_f32.bin   float32, 行优先 (cell-major)
#       data/scdna/copykit_BL1/cells_meta.json 细胞名、bin 数、取值说明
#
# 用法: Rscript scripts/convert_copykit.R <rda_dir> <out_dir>

args <- commandArgs(trailingOnly = TRUE)
rda_dir <- if (length(args) >= 1) args[1] else "/tmp/copykit_data"
out_dir <- if (length(args) >= 2) args[2] else "data/scdna/copykit_BL1"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

e <- new.env()
load(file.path(rda_dir, "copykit_obj_filt_rle.rda"), envir = e)
obj <- get("copykit_obj_filt_rle", envir = e)

cells <- names(obj)
lens <- sapply(obj, function(z) sum(z$lengths))
stopifnot(length(unique(lens)) == 1L)
nbins <- as.integer(unique(lens))

mat <- matrix(NA_real_, nrow = length(cells), ncol = nbins,
              dimnames = list(cells, NULL))
for (i in seq_along(obj)) {
  v <- inverse.rle(obj[[i]])
  stopifnot(length(v) == nbins)
  mat[i, ] <- v
}

# float32 行优先写出
con <- file(file.path(out_dir, "cells_f32.bin"), "wb")
writeBin(as.vector(t(mat)), con, size = 4L, endian = "little")
close(con)

meta <- list(
  dataset = "copykit_example",
  source = "github.com/navinlabcode/copykit, data/copykit_obj_filt_rle.rda",
  n_cells = length(cells),
  n_bins = nbins,
  value_type = "segment_ratio",
  value_note = "CopyKit 的 RLE 分段比值, 二倍体约 1.0; 与拷贝数成线性关系, bulk 可直接按比例加权平均",
  bin_coords_available = FALSE,
  bin_coords_note = "copykit 的 hg19_rg 骨架有 12205 个 bin, 与本对象的 11268 不一致(推测去掉了低覆盖 bin), 因此只保留顺序索引",
  cells = cells,
  row_major = TRUE,
  dtype = "float32"
)
jsonlite_ok <- requireNamespace("jsonlite", quietly = TRUE)
if (jsonlite_ok) {
  jsonlite::write_json(meta, file.path(out_dir, "cells_meta.json"),
                       auto_unbox = TRUE, pretty = TRUE)
} else {
  cat("WARN: jsonlite 不可用, 用 dput 写 meta\n")
  dput(meta, file.path(out_dir, "cells_meta.R"))
}

cat(sprintf("wrote %d cells x %d bins -> %s\n", length(cells), nbins, out_dir))
cat(sprintf("ratio range: %.3f .. %.3f, median %.3f\n",
            min(mat, na.rm = TRUE), max(mat, na.rm = TRUE),
            median(mat, na.rm = TRUE)))
