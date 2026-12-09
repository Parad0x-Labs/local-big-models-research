#!/usr/bin/env python3
"""SSD read cost for a big GGUF file, uncached (macOS F_NOCACHE): 16 KiB random reads at queue depth 1 and 8,
and 1.3 MiB contiguous reads (one expert slice for one layer) at QD1 and QD8. Random offsets in the expert region, never repeated."""
import os, fcntl, time, random, json, sys
from concurrent.futures import ThreadPoolExecutor
# usage: python3 ssd_read_cost.py <model.gguf>   (file must be larger than 1 GiB)
F = sys.argv[1]; fd = os.open(F, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)   # F_NOCACHE
size = os.fstat(fd).st_size; rng = random.Random(7); used = set()
def offs(n, blk):
    out = []
    while len(out) < n:
        o = rng.randrange(1 << 30, size - blk) // 16384 * 16384
        if o // (1 << 20) in used: continue
        used.add(o // (1 << 20)); out.append(o)
    return out
def run(n, blk, qd):
    o = offs(n, blk); t0 = time.perf_counter()
    if qd == 1:
        for x in o: os.pread(fd, blk, x)
    else:
        with ThreadPoolExecutor(qd) as ex: list(ex.map(lambda x: os.pread(fd, blk, x), o))
    dt = time.perf_counter() - t0
    return {'n': n, 'blk_KiB': blk // 1024, 'qd': qd, 'ms_per_read': round(dt * 1000 / n, 3), 'MB_s': round(n * blk / dt / 1e6, 1)}
res = [run(400, 16384, 1), run(400, 16384, 8), run(60, 1363968, 1), run(60, 1363968, 8), run(84, 16384, 1)]
print(json.dumps(res, indent=1))
json.dump(res, open('ssd-read-cost.json', 'w'), indent=1)
