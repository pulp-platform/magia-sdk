# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""Input data and golden model for the FP16 Spatz reducesum kernel test.

Reduces the middle axis of an outer x reduce x inner view. The kernel matches
MAPS's scalar implementation: each output accumulator is FP32, traverses rows
in ascending order, and rounds to FP16 only at the final store. Both the vector
path and the scalar fallback round that way, so one golden model covers both.

Two cases, one per path:

  case 0 (18 x 5 x 17): the innermost (contiguous) dimension is deliberately ODD.
      The Spatz VLSU corrupts vector accesses to addresses that are not 4-byte
      aligned, and an odd inner length puts every other row on a 2-byte address,
      so the kernel's alignment guard sends this shape to its scalar fallback.
      Without that guard this configuration is wrong on most elements.
  case 1 (18 x 8 x 136): even inner length, so the vector path. 136 is two full
      e16/m4 chunks plus a tail (VLMAX 64 at VLEN 256), and an even REDUCE_DIM
      exercises the odd leftover of the kernel's two-row unrolled loop. FP16
      accumulation would miss the golden on part of the outputs; the generator
      prints how many. (It was 18 x 32 x 150, too long for the RTL simulation in
      the CI's time limit.)
"""

import os

import numpy as np

CASES = [(18, 5, 17), (18, 8, 136)]   # (outer, reduce, inner)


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


def open_data(defines):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.h")
    f = open(path, "w")
    f.write("// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.\n")
    f.write("// Licensed under the Apache License, Version 2.0, see LICENSE for details.\n")
    f.write("// SPDX-License-Identifier: Apache-2.0\n\n")
    f.write("/* Automatically generated header file, do not edit by hand. */\n")
    f.write("/* Regenerate with: python3 generator.py */\n")
    f.write("#ifndef DATA_H_\n#define DATA_H_\n\n")
    for k, v in defines.items():
        f.write(f"#define {k:<12} {v}\n")
    f.write("\n/* clang-format off */\n")
    return f


def close_data(f):
    f.write("/* clang-format on */\n\n#endif /* DATA_H_ */\n")
    f.close()


def golden(X):
    """FP32 accumulator seeded with row 0, ascending adds, one rounding to FP16."""
    acc = X[:, 0].astype(np.float32)
    for r in range(1, X.shape[1]):       # same order as MAPS's scalar loop
        acc = acc + X[:, r].astype(np.float32)
    return acc.astype(np.float16)


def fp16_accumulated(X):
    acc = X[:, 0].copy()
    for r in range(1, X.shape[1]):
        acc = (acc + X[:, r]).astype(np.float16)
    return acc


def main():
    rng = np.random.default_rng(0)

    defines = {"NUM_CASES": len(CASES), "ULP_TOLL": 0}
    arrays = []
    max_out = 0
    for c, (outer, reduce, inner) in enumerate(CASES):
        X = rng.uniform(-2.0, 2.0, (outer, reduce, inner)).astype(np.float16)
        G = golden(X)
        diff = int(np.count_nonzero(fp16_accumulated(X) != G))
        print(f"case {c} [{outer}x{reduce}x{inner}]: FP16 accumulation would miss "
              f"{diff}/{G.size} outputs")
        defines.update({f"OUTER_DIM_{c}": outer, f"REDUCE_DIM_{c}": reduce,
                        f"INNER_DIM_{c}": inner, f"OUT_LEN_{c}": outer * inner})
        arrays += [(f"X{c}", X), (f"G{c}", G)]
        max_out = max(max_out, outer * inner)
    defines["MAX_OUT_LEN"] = max_out

    f = open_data(defines)
    for name, arr in arrays:
        emit(f, name, arr)
    close_data(f)
    print("data.h generated")


if __name__ == "__main__":
    main()
