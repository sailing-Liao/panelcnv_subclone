#!/usr/bin/env python3
"""
把 rcCAE 仓库的示例 scDNA 数据转成 npz。

原始文件格式 (rccae/data/example.txt):
    #bin size = 500000
    chr,gc-content,mappability,cell1,cell2,...
    1,0.424,0.0796,90,104,...
本文件只覆盖 chr1-3，500 kb bin，500 个细胞，值是每个 bin 的 read count。

输出 data/scdna/rccae_10x_chr123/{counts.npz,meta.json}
用法: python3 scripts/04_import_rccae.py /tmp/rccae_example.txt
"""
import json
import os
import sys

import numpy as np

IN = sys.argv[1] if len(sys.argv) > 1 else "/tmp/rccae_example.txt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/scdna/rccae_10x_chr123"


def main():
    with open(IN, encoding="utf-8") as fh:
        header_note = fh.readline().strip()
        cols = fh.readline().strip().split(",")
        cells = cols[3:]
        rows = [ln.rstrip("\n").split(",") for ln in fh if ln.strip()]

    arr = np.array([[float(x) for x in r] for r in rows], dtype=np.float64)
    chrom = arr[:, 0].astype(int)
    gc = arr[:, 1]
    mapp = arr[:, 2]
    counts = arr[:, 3:]

    assert counts.shape[1] == len(cells), (counts.shape, len(cells))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "counts.npz"),
                        counts=counts.astype(np.float32),
                        chrom=chrom, gc=gc.astype(np.float32),
                        mappability=mapp.astype(np.float32))

    meta = {
        "dataset": "rccae_10x_example",
        "source": "github.com/zhyu-lab/rccae, data/example.txt",
        "file_header": header_note,
        "bin_size_bp": 500_000,
        "chromosomes": sorted(set(chrom.tolist())),
        "n_cells": len(cells),
        "n_bins": int(counts.shape[0]),
        "value_type": "read_count",
        "value_note": "每个细胞每个 bin 的 read 数（10x Genomics scDNA，合并 BAM 计数）",
        "note": "只覆盖 chr1-3；cells 以 cell1..cellN 匿名标记",
        "cells": cells,
    }
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"cells={len(cells)} bins={counts.shape[0]} chr={meta['chromosomes']}")
    print(f"counts: min={counts.min():.0f} med={np.median(counts):.0f} "
          f"max={counts.max():.0f} mean={counts.mean():.1f}")
    print(f"per-cell total reads: med={np.median(counts.sum(1)):.0f} "
          f"min={counts.sum(1).min():.0f} max={counts.sum(1).max():.0f}")
    print(f"bins per chr: {np.bincount(chrom)[1:].tolist()}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
