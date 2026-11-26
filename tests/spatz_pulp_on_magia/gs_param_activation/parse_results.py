"""Summarize a gs_param_activation GVSoC run.   usage: python3 parse_results.py run.log"""
import re, sys, statistics as st

FLOP, BPG, PEAK = 95, 64, 24.0
log = open(sys.argv[1], errors="ignore").read()
hdr = re.search(r"\] NT=(\d+) CB=(\d+) Spatz=(\d+)/", log)
R = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", m[1])) | {"ok": m[2] == "PASS"}
     for m in re.finditer(r"\[t\d+\] gs_s1 (total=.*?) (PASS|FAIL)", log)]
if not hdr or not R:
    sys.exit("no result lines (did the run finish?)")
nt, cb, s = (int(hdr[i]) for i in (1, 2, 3))
tot = st.mean(r["total"] for r in R); mx = max(r["total"] for r in R); cpg = tot / nt
print(f"# gs_param_activation: NT={nt}, CB={cb}, Spatz {s}/{cb} ({100*s/cb:.0f}%)\n")
print(f"PASS {sum(r['ok'] for r in R)}/{len(R)} tiles, worst rel. error {max(r['nerr_e9'] for r in R)/1e9:.1e}, "
      f"int mismatches {sum(r['ibad'] for r in R)}")
print(f"cycles/Gaussian {cpg:.2f} (mean), slowest tile {mx} cycles")
print(f"per tile {FLOP/cpg:.2f} FLOP/cycle = {100*FLOP/cpg/PEAK:.1f}% of {PEAK:.0f}, L2 traffic {BPG/cpg:.1f} B/cycle")
print(f"mesh {1000*len(R)*nt/mx:.0f} Gaussians per kcycle")
print(f"CV32 in DMA {st.mean(r['dma'] for r in R)/nt:.2f} c/G, waiting for engines {st.mean(r['wait'] for r in R)/nt:.2f} c/G")
