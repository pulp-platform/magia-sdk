# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and expected results of the Spatz FP probe (fp_probe_spatz).

The probe runs single FP instructions on Spatz and checks each result bit for bit against
IEEE 754 with round-to-nearest-even, the behaviour the kernel goldens assume. It covers what
went wrong on MAGIA's RTL while GVSoC was right:

  CSR    frm and fflags at task entry (the dispatcher resets fcsr before every task)
  CMP    feq.h / flt.h / fle.h on FP16 operands loaded with flh
  CMPZ   feq.h against a zero made with fmv.h.x (gemm's alpha/beta test)
  LD     flh / fsh / fmv.x.h at 4-byte and 2-byte aligned addresses
  CVT    fcvt.h.s (dynamic rounding mode) on FP32 values at and around FP16 rounding ties;
         the same values through vfncvt.f.f.w
  FMA    fmadd.s / fnmsub.s, including products whose fused and unfused results differ
  RSQ    spatz_recip_f32 / spatz_sqrt_f32 and layernorm's 1/sqrt(var + eps)

All expected values come from numpy (correctly rounded conversions) and spatz_numerics
(bit-exact models of the helpers, one rounding per instruction).

Regenerate with /usr/bin/python3.12 generator.py.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common"))
import spatz_numerics as sn  # noqa: E402

F16 = np.float16
F32 = np.float32
EPS = F32(1e-3)  # layernorm's epsilon, as FP32


def b16(x):
    return int(np.asarray(x, F16).view(np.uint16))


def b32(x):
    return int(np.asarray(x, F32).view(np.uint32))


INF16 = F16(np.inf)

# FP16 compare pairs: gemm's alpha and beta against 0, signed zeros, maxpool-like orderings
CMP = [
    (1.5, 0.0), (0.5, 0.0), (0.0, 0.0), (-0.0, 0.0), (0.0, -0.0),
    (3.0, 2.5), (2.5, 3.0), (-1.0, -2.0), (-2.0, -1.0), (-1.0, 1.0),
    (1.0, 1.0), (65504.0, INF16), (6.1035e-05, 0.0), (5.96e-08, 0.0),
    (0.0001, 0.00011), (-3.0, -3.0),
]

# flh/fsh sources: five consecutive halfwords, so alternately 4- and 2-byte aligned
LD = [1.5, -2.25, 65504.0, -0.0, 5.96e-08]

# FP32 -> FP16 narrowing: ties to even, just above and below ties, overflow, subnormals
U = 2.0 ** -10  # FP16 ulp at 1.0
CVT = [
    1.0 + U / 2,                    # tie -> 1.0 (even)
    1.0 + 3 * U / 2,                # tie -> 1.0 + 2u (even)
    1.0 + U / 2 + 2.0 ** -20,       # above the tie -> up
    1.0 + U / 2 - 2.0 ** -20,       # below the tie -> down
    -(1.0 + U / 2),                 # negative tie -> -1.0
    -(1.0 + U / 2 + 2.0 ** -20),    # negative, above the tie in magnitude -> away from 0
    0.1, -0.1, 1.0 / 3.0, -2.0 / 3.0,
    65519.0,                        # rounds down to 65504
    65520.0,                        # rounds up to Inf
    2.0 ** -25,                     # half the smallest subnormal: tie -> 0
    3.0 * 2.0 ** -25,               # tie between 1 and 2 subnormal ulps -> 2 (even)
    12345.678, -7.0e-3,
]

# fmadd.s / fnmsub.s triples (a, b, c)
E = 2.0 ** -12
FMA = [
    (1.0 + E, 1.0 + E, -1.0),       # a*b = 1 + 2^-11 + 2^-24: fused keeps the 2^-24
    (1.0 + E, 1.0 - E, -1.0),       # a*b = 1 - 2^-24
    (3.0, 1.0 / 3.0, -1.0),         # the Newton residual of the reciprocal
    (0.1, 10.0, -1.0),
    (1.0e10, 1.0e-10, -1.0),
    (-1.5, 2.5, 3.75),
]

# Reciprocal / sqrt inputs: variances like layernorm's, and the extremes it can see
RSQ = [0.9, 1.3, 3.0, 1.0e-3, 1.0e4, 7.0e-6, 250.0, 65504.0]


def main():
    rng = np.random.default_rng(0)
    fma = FMA + [tuple(rng.uniform(-4.0, 4.0, 3)) for _ in range(6)]

    out = []  # (name, expected word)

    out += [("frm at task entry", 0), ("fflags at task entry", 0)]

    cmp_a = [F16(a) for a, _ in CMP]
    cmp_b = [F16(b) for _, b in CMP]
    for a, b in zip(cmp_a, cmp_b):
        w = int(a == b) | int(a < b) << 1 | int(a <= b) << 2
        out.append((f"feq|flt<<1|fle<<2 .h {b16(a):04x} vs {b16(b):04x}", w))
    for a in cmp_a:
        out.append((f"feq.h {b16(a):04x} vs fmv.h.x zero", int(a == F16(0.0))))

    ld = [F16(v) for v in LD]
    for v in ld:
        out.append((f"flh+fmv.x.h {b16(v):04x} (low 16 bits)", b16(v)))

    cvt = [F32(v) for v in CVT]
    with np.errstate(over="ignore"):  # 65520 overflows to Inf on purpose
        cvt_exp = [b16(np.asarray(v, F32).astype(F16)) for v in cvt]
    for v, e in zip(cvt, cvt_exp):
        out.append((f"fcvt.h.s {b32(v):08x}", e))

    fma32 = [tuple(F32(x) for x in t) for t in fma]
    for a, b, c in fma32:
        out.append((f"fmadd.s {b32(a):08x} {b32(b):08x} {b32(c):08x}", b32(sn.fma32(a, b, c))))
    for a, b, c in fma32:
        out.append((f"fnmsub.s {b32(a):08x} {b32(b):08x} {b32(c):08x}", b32(sn.fma32(-a, b, c))))

    rsq = [F32(v) for v in RSQ]
    for v in rsq:
        out.append((f"spatz_recip_f32 {b32(v):08x}", b32(sn.recip_f32(v))))
    for v in rsq:
        out.append((f"spatz_sqrt_f32 {b32(v):08x}", b32(sn.sqrt_f32(v))))
    for v in rsq:
        out.append((f"1/sqrt(x+eps) {b32(v):08x}", b32(sn.recip_f32(sn.sqrt_f32(F32(v + EPS))))))

    n_cmp, n_ld, n_cvt, n_fma, n_rsq = len(CMP), len(LD), len(CVT), len(fma), len(RSQ)
    offs = {}
    o = 0
    for k, n in [("CSR", 2), ("CMP", n_cmp), ("CMPZ", n_cmp), ("LD", n_ld), ("CVT", n_cvt),
                 ("FMA", 2 * n_fma), ("RSQ", 3 * n_rsq)]:
        offs[k] = o
        o += n
    assert o == len(out)

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.h")
    with open(path, "w") as f:
        f.write("// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.\n")
        f.write("// Licensed under the Apache License, Version 2.0, see LICENSE for details.\n")
        f.write("// SPDX-License-Identifier: Apache-2.0\n\n")
        f.write("/* Automatically generated header file, do not edit by hand. */\n")
        f.write("/* Regenerate with: python3 generator.py */\n")
        f.write("#ifndef DATA_H_\n#define DATA_H_\n\n#include <stdint.h>\n\n")
        defs = {"N_CMP": n_cmp, "N_LD": n_ld, "N_CVT": n_cvt, "N_FMA": n_fma, "N_RSQ": n_rsq,
                "N_OUT32": len(out), "RSQ_EPS_BITS": f"0x{b32(EPS):08x}u"}
        defs.update({f"OFF_{k}": v for k, v in offs.items()})
        for k, v in defs.items():
            f.write(f"#define {k:<14} {v}\n")
        f.write("\n/* clang-format off */\n")

        def arr(ctype, name, vals, width):
            f.write(f"static const {ctype} {name}[] = {{\n")
            for i in range(0, len(vals), 8):
                f.write("    " + ", ".join(f"0x{v:0{width}x}u" for v in vals[i:i + 8]) + ",\n")
            f.write("};\n\n")

        arr("uint16_t", "CMP_A", [b16(v) for v in cmp_a], 4)
        arr("uint16_t", "CMP_B", [b16(v) for v in cmp_b], 4)
        arr("uint16_t", "LD_IN", [b16(v) for v in ld], 4)
        arr("uint32_t", "CVT_IN", [b32(v) for v in cvt], 8)
        arr("uint16_t", "VCVT_EXP", cvt_exp, 4)
        arr("uint32_t", "FMA_IN", [b32(x) for t in fma32 for x in t], 8)
        arr("uint32_t", "RSQ_IN", [b32(v) for v in rsq], 8)
        arr("uint32_t", "OUT32_EXP", [w for _, w in out], 8)
        f.write("static const char *const OUT32_NAME[] = {\n")
        for name, _ in out:
            f.write(f'    "{name}",\n')
        f.write("};\n")
        f.write("/* clang-format on */\n\n#endif /* DATA_H_ */\n")
    print(f"data.h generated: {len(out)} scalar results, {n_cvt} vector conversions")


if __name__ == "__main__":
    main()
