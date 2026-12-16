# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""Input data and golden model for the FP16 Spatz sigmoid kernel test.

The kernel does not evaluate a true sigmoid. It computes the numerically stable form
e^min(x,0) / (1 + e^-|x|), with both exponentials from a Schraudolph-style fast exp,
exp(z) ~ bitcast_fp16(uint(COEF * z + BIAS)) with COEF = 2^10/ln2 and BIAS = 15 * 2^10,
and the division from SPATZ_VFDIV_VV (Spatz has no divider). The golden model replays
exactly that sequence in FP16 - each intermediate rounding, the truncating
float-to-unsigned conversion and the reciprocal's Newton steps (tests/common/
spatz_numerics.py) - so the test is bit-exact and pins the approximation instead of
tolerating it. The deviation from a true sigmoid is reported when regenerating; it is a
property of the kernel, not an error.

Both exp arguments are non-positive, so COEF * z + BIAS never exceeds BIAS: the fast exp
cannot overflow or come back negative, which the old 1 / (1 + e^-x) form did beyond
x = -11.09 (MobileViT-v2 feeds it inputs down to -898). The SENTINELS below sit on both
sides of where that form broke, and of the point where the conversion saturates to 0.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common"))
import spatz_numerics as sn  # noqa: E402  (bit-exact Spatz division/sqrt sequences)

LEN = 902

# Straddle the old form's sign-flip (-11.09) and NaN (-34) thresholds, and go well past
# both, on either side of zero. Placed at the front of X, which is hart 0's shard at
# every mesh size.
SENTINELS = [-1000.0, -898.0, -64.0, -34.5, -34.0, -33.0, -11.5, -11.09, -11.0,
             -10.9, -8.0, 0.0, 8.0, 11.09, 34.0, 900.0]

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


def main():
    rng = np.random.default_rng(0)

    X = rng.uniform(-40.0, 40.0, LEN).astype(np.float16)
    X[: len(SENTINELS)] = np.asarray(SENTINELS, dtype=np.float16)

    G = sn.sigmoid16(X)

    with np.errstate(over="ignore"):
        true_sigmoid = 1.0 / (1.0 + np.exp(-X.astype(np.float64)))
    max_dev = np.max(np.abs(G.astype(np.float64) - true_sigmoid))
    assert np.all(np.isfinite(G)) and np.all(G >= 0) and np.all(G <= 1)

    f = open_data({"VEC_LEN": LEN, "OUT_LEN": LEN, "ULP_TOLL": 0})
    emit(f, "X", X)
    emit(f, "G", G)
    close_data(f)
    print(f"data.h generated [LEN:{LEN}] - kernel deviates from the true sigmoid by up to "
          f"{max_dev:.4f}")


if __name__ == "__main__":
    main()
