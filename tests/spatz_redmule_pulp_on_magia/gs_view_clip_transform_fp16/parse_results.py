#!/usr/bin/env python3
# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
"""Summarize a gs_view_clip_transform_fp16 GVSoC run.   usage: python3 parse_results.py run.log"""
import re, sys, statistics as st

MAC, BPG = 32, 6 + 18          # RedMulE MAC per Gaussian; L2 bytes per Gaussian (3 fp16 in, 9 x 2 B out)
log = open(sys.argv[1], errors="ignore").read()
hdr = re.search(r"\] NT=(\d+) CB=(\d+) KT=(\d+) Spatz=(\d+)/", log)
R = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", m[1])) | {"ok": m[2] == "PASS"}
     for m in re.finditer(r"\[t\d+\] gs_s2h (total=.*?) (PASS|FAIL)", log)]
if not hdr or not R:
    sys.exit("no result lines (did the run finish?)")
nt, cb, kt, s = (int(hdr[i]) for i in (1, 2, 3, 4))
tot = st.mean(r["total"] for r in R); mx = max(r["total"] for r in R); cpg = tot / nt
print(f"# gs_view_clip_transform_fp16: NT={nt}, CB={cb}, RedMulE tile KT={kt}, near flags Spatz {s}/{kt}\n")
print(f"PASS {sum(r['ok'] for r in R)}/{len(R)} tiles, bad {sum(r['bad'] for r in R)}")
print(f"RedMulE vs fp16-operand math: worst |err|/S {max(r['err_e6'] for r in R)/1e6:.1e} (tolerance 4e-3)")
print(f"fp16 pipeline vs fp32 pipeline: worst |diff|/S {max(r['dev_e6'] for r in R)/1e6:.1e}, "
      f"near flags flipped {sum(r['flips'] for r in R)}")
print(f"cycles/Gaussian {cpg:.2f} (mean), slowest tile {mx} cycles")
print(f"per tile {MAC/cpg:.2f} RedMulE MAC/cycle, L2 traffic {BPG/cpg:.1f} B/cycle")
print(f"mesh {1000*len(R)*nt/mx:.0f} Gaussians per kcycle")
print(f"CV32 per Gaussian: waiting RedMulE {st.mean(r['rmw'] for r in R)/nt:.2f}, "
      f"in DMA {st.mean(r['dma'] for r in R)/nt:.2f}, waiting flags {st.mean(r['flw'] for r in R)/nt:.2f} c/G")
