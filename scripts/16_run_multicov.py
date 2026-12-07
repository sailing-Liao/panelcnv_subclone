#!/usr/bin/env python3
"""
A1 的可恢复版本：逐对跑 bedtools multicov，结果落到永久目录，中断可续跑。

原脚本 code_261204/A_normalize/count_reads.sh 用 mktemp 存中间结果，
进程一被 kill 就 rm -rf 全丢；这里改成每对写一个文件、已存在就跳过。

用法:
  /root/miniconda3/bin/python scripts/16_run_multicov.py [--jobs 12]
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

PAIRS = "data/panel27/pairs27.tsv"
BED = "data/panel/panel520.NC.fixed.bed"
RAW = "data/panel27/counts/raw"
MERGED = "data/panel27/counts/counts.tsv"


def run_one(pid, tumor, normal):
    out = os.path.join(RAW, f"{pid}.tsv")
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return pid, "skip"
    tmp = out + ".part"
    cmd = ["bedtools", "multicov", "-q", "1",
           "-bams", tumor, normal, "-bed", BED]
    with open(tmp, "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.DEVNULL)
    if r.returncode != 0 or os.path.getsize(tmp) < 1000:
        if os.path.exists(tmp):
            os.remove(tmp)
        return pid, "fail"
    os.replace(tmp, out)
    return pid, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)

    pairs = [l.rstrip("\n").split("\t") for l in open(PAIRS) if l.strip()]
    print(f"[A1] {len(pairs)} 对, jobs={a.jobs}, BED={BED}")
    done, fail = 0, []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(run_one, p, t, n): p for p, t, n in pairs}
        for i, f in enumerate(as_completed(futs), 1):
            pid, st = f.result()
            if st == "fail":
                fail.append(pid)
            if st != "skip":
                done += 1
            print(f"  [{i:2d}/{len(pairs)}] {pid} {st}", flush=True)
    print(f"[A1] 新完成 {done}, 失败 {len(fail)}: {fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
