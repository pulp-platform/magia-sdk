# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""Input data and golden model for the FP16 Spatz binary_bcast task test.

binary_bcast computes Y = A - B or Y = A / B with B broadcast per row: one row of B shared by
every row of A (ROW) or one scalar per row (SCALAR). Spatz has no divider, so the task divides
with the spatz_recip.h sequences; the golden replays them instruction by instruction
(tests/common/spatz_numerics.py), so the test is bit-exact:
  - vector path, SCALAR DIV: SPATZ_VFDIV_VF with spatz_recip_f16 of the row's scalar
  - vector path, ROW DIV:    SPATZ_VFDIV_VV
  - scalar path (odd row_len or a misaligned buffer): spatz_div_f16
SUB is a single FP16 subtraction on both paths.

EVEN_COLS = 150 is two full e16/m4 chunks (VLMAX 64 at VLEN 256) plus a 22-element tail;
ODD_COLS = 37 takes the scalar path. The MISALIGNED cases run the even shape with A and Y
shifted by one element (2-byte aligned), where the task also takes the scalar path: the
magia_v3 GVSoC model corrupted unit-stride vector accesses off a 4-byte boundary. The v4 model
does not, so on v4 these cases pin the scalar path's results rather than catch a missing guard.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common"))
import spatz_numerics as sn  # noqa: E402  (bit-exact Spatz division sequences)

EVEN_ROWS, EVEN_COLS = 4, 150
ODD_ROWS, ODD_COLS = 3, 37

assert EVEN_COLS > 2 * sn.VLMAX_E16_M4 and EVEN_COLS % sn.VLMAX_E16_M4 != 0

# (name, shape, mode, operation, path). mode/operation values as in binary_bcast_fp16_spatz_params.h.
ROW, SCALAR = 0, 1
SUB, DIV = 0, 1
CASES = [
    ("ROW_SUB_EVEN",    "EVEN", ROW,    SUB, "vector"),
    ("ROW_DIV_EVEN",    "EVEN", ROW,    DIV, "vector"),
    ("SCALAR_SUB_EVEN", "EVEN", SCALAR, SUB, "vector"),
    ("SCALAR_DIV_EVEN", "EVEN", SCALAR, DIV, "vector"),
    ("ROW_SUB_ODD",     "ODD",  ROW,    SUB, "scalar"),
    ("ROW_DIV_ODD",     "ODD",  ROW,    DIV, "scalar"),
    ("SCALAR_SUB_ODD",  "ODD",  SCALAR, SUB, "scalar"),
    ("SCALAR_DIV_ODD",  "ODD",  SCALAR, DIV, "scalar"),
    ("ROW_DIV_MISALIGNED",    "EVEN", ROW,    DIV, "scalar"),
    ("SCALAR_DIV_MISALIGNED", "EVEN", SCALAR, DIV, "scalar"),
]


def fmt(x):
    t = f"{float(x):.9g}"
    if "." not in t and "e" not in t and "n" not in t:
        t += ".0"
    return t + "f"


def emit(f, name, arr):
    v = [fmt(x) for x in np.asarray(arr).flatten()]
    f.write(f"static const float16 {name}[] = {{\n")
    for i in range(0, len(v), 8):
        f.write("    " + ", ".join(v[i:i + 8]) + ",\n")
    f.write("};\n\n")


def divisors(rng, n):
    """Divisors of both signs over several binades, |d| in [1/64, 64]: no zero (the task
    does not special-case it) and inside SPATZ_VFDIV_VV's accurate range [2^-10, 65504]."""
    mag = np.exp2(rng.uniform(-6.0, 6.0, n))
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    return (sign * mag).astype(np.float16)


def golden(a, b_row, b_scalar, mode, op, path):
    b = b_row[None, :] if mode == ROW else b_scalar[:, None]
    b = np.broadcast_to(b, a.shape)
    if op == SUB:
        return sn.add16(a, -b)
    if path == "scalar":
        return sn.div_f16(a, b)
    return sn.vfdiv_vf(a, b) if mode == SCALAR else sn.vfdiv_vv(a, b)


def main():
    rng = np.random.default_rng(0)
    data = {}
    for shape, rows, cols in (("EVEN", EVEN_ROWS, EVEN_COLS), ("ODD", ODD_ROWS, ODD_COLS)):
        data[shape] = (
            rng.uniform(-100.0, 100.0, (rows, cols)).astype(np.float16),
            divisors(rng, cols),
            divisors(rng, rows),
        )

    goldens = []
    for name, shape, mode, op, path in CASES:
        g = golden(*data[shape], mode, op, path)
        assert np.all(np.isfinite(g)), name
        goldens.append((name, g))


    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.h")
    with open(path, "w") as f:
        f.write("// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.\n")
        f.write("// Licensed under the Apache License, Version 2.0, see LICENSE for details.\n")
        f.write("// SPDX-License-Identifier: Apache-2.0\n\n")
        f.write("/* Automatically generated header file, do not edit by hand. */\n")
        f.write("/* Regenerate with: python3 generator.py */\n")
        f.write("#ifndef DATA_H_\n#define DATA_H_\n\n")
        f.write(f"#define EVEN_ROWS {EVEN_ROWS}\n#define EVEN_COLS {EVEN_COLS}\n")
        f.write(f"#define ODD_ROWS  {ODD_ROWS}\n#define ODD_COLS  {ODD_COLS}\n")
        f.write(f"#define NUM_CASES {len(CASES)}\n\n/* clang-format off */\n")
        for shape in ("EVEN", "ODD"):
            a, br, bs = data[shape]
            emit(f, f"A_{shape}", a)
            emit(f, f"B_ROW_{shape}", br)
            emit(f, f"B_SCALAR_{shape}", bs)
        for name, g in goldens:
            emit(f, f"G_{name}", g)
        f.write("/* clang-format on */\n\n")
        f.write("/* {name, even shape?, mode, operation, misaligned?, golden} */\n")
        f.write("#define BB_CASES \\\n")
        for name, shape, mode, op, _ in CASES:
            f.write(f"    {{\"{name}\", {int(shape == 'EVEN')}, {mode}u, {op}u, "
                    f"{int('MISALIGNED' in name)}, G_{name}}}, \\\n")
        f.write("\n#endif /* DATA_H_ */\n")
    print(f"data.h generated [{len(CASES)} cases]")


if __name__ == "__main__":
    main()
