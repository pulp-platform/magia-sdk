# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact numpy models of the Spatz division and square-root sequences in spatz_recip.h.

MAGIA's Spatz has no divider (no vfdiv, fdiv or fsqrt), so the tasks divide with a reciprocal
built from an integer-trick seed and Newton steps. The golden generators import this module to
model those sequences instruction by instruction: every helper rounds exactly once per
instruction, and the fused multiply-adds round once in total, as FPnew does.

Fused multiply-adds are computed in float64, where the product of two FP16 or two FP32 values
is exact; the sum is followed by an error-free TwoSum, and the error term settles the only case
float64 can get wrong, a sum that lands exactly on a rounding midpoint of the target format.

Usage from a generator (tests/spatz_on_magia/<test>/test_data/generator.py):

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../common'))
    import spatz_numerics as sn
"""

import numpy as np

F16 = np.float16
F32 = np.float32

# Spatz VLEN in bits: MAGIA's RTL, the magia_v4 GVSoC model (arch.py SPATZ_VLEN) and
# cmake/spatz_config.cmake all say 256. (The old magia_v3 GVSoC model ran with 512, which is
# what goldens generated before the move to main assumed.) Lane folds of the reductions
# depend on it, so every generator takes VLMAX from here.
SPATZ_VLEN = 256
VLMAX_E16_M8 = SPATZ_VLEN // 16 * 8   # 128 FP16 lanes
VLMAX_E16_M4 = SPATZ_VLEN // 16 * 4   # 64


def _round_exact(s, e, dtype):
    """Round the exact value s + e (s float64, |e| tiny) to `dtype`, nearest-even."""
    s = np.asarray(s, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        r = s.astype(dtype)
        # Neighbour of r on the side of s, and the midpoint between them (exact in float64).
        toward = np.where(s >= r.astype(np.float64), np.inf, -np.inf).astype(dtype)
        nb = np.nextafter(r, toward)
        mid = (r.astype(np.float64) + nb.astype(np.float64)) / 2.0
    # s on a midpoint: float64 rounded the true value onto it, so e says which side it was on.
    on_mid = (s == mid) & (e != 0) & np.isfinite(mid)
    if np.any(on_mid):
        up = e > 0
        hi = np.where(r.astype(np.float64) > nb.astype(np.float64), r, nb)
        lo = np.where(r.astype(np.float64) > nb.astype(np.float64), nb, r)
        r = np.where(on_mid, np.where(up, hi, lo), r)
    return r.astype(dtype)


def _fma(a, b, c, dtype):
    """a * b + c with a single rounding to `dtype` (a, b, c already of that type)."""
    a = np.asarray(a, dtype=dtype).astype(np.float64)
    b = np.asarray(b, dtype=dtype).astype(np.float64)
    c = np.asarray(c, dtype=dtype).astype(np.float64)
    p = a * b  # exact: 2*11 or 2*24 bits
    s = p + c
    bb = s - p  # TwoSum: s + e == p + c exactly
    e = (p - (s - bb)) + (c - bb)
    return _round_exact(s, e, dtype)


def fma16(a, b, c):
    return _fma(a, b, c, F16)


def fma32(a, b, c):
    return _fma(a, b, c, F32)


def mul16(a, b):
    """FP16 multiply (vfmul): the product is exact in float64, one rounding."""
    return (np.asarray(a, F16).astype(np.float64) * np.asarray(b, F16).astype(np.float64)).astype(F16)


def add16(a, b):
    """FP16 add (vfadd): the sum of two FP16 values is exact in float64, one rounding."""
    return (np.asarray(a, F16).astype(np.float64) + np.asarray(b, F16).astype(np.float64)).astype(F16)


def mul32(a, b):
    return (np.asarray(a, F32).astype(np.float64) * np.asarray(b, F32).astype(np.float64)).astype(F32)


def _bits32(x):
    return np.asarray(x, F32).view(np.uint32)


def _from_bits32(u):
    return np.asarray(u, np.uint32).view(F32)


# ---------------------------------------------------------------------------------------------
# Scalar sequences (spatz_recip_f32 & co.), vectorized over arrays of independent inputs.
# ---------------------------------------------------------------------------------------------

def recip_f32(x):
    """spatz_recip_f32: seed 0x7EF311C3 - bits(|x|), three Newton steps, sign of x."""
    x = np.asarray(x, F32)
    ax = np.abs(x)
    y = _from_bits32((np.uint32(0x7EF311C3) - _bits32(ax)).astype(np.uint32))
    one = F32(1.0)
    for _ in range(3):
        e = fma32(-ax, y, one)  # fnmsub.s e, ax, y, one
        y = fma32(y, e, y)      # fmadd.s  y, y, e, y
    return np.copysign(y, x).astype(F32)


def recip_f16(x):
    """spatz_recip_f16: (_Float16)spatz_recip_f32((float)x)."""
    return recip_f32(np.asarray(x, F16).astype(F32)).astype(F16)


def div_f32(n, d):
    """spatz_div_f32: q0 = n * y; r = n - d * q0 (fused); q = q0 + r * y (fused)."""
    n = np.asarray(n, F32)
    d = np.asarray(d, F32)
    y = recip_f32(d)
    q = mul32(n, y)
    r = fma32(-d, q, n)  # fnmsub.s r, d, q, n
    return fma32(r, y, q)  # fmadd.s q, r, y, q


def div_f16(n, d):
    """spatz_div_f16: (_Float16)spatz_div_f32((float)n, (float)d)."""
    return div_f32(np.asarray(n, F16).astype(F32), np.asarray(d, F16).astype(F32)).astype(F16)


def sqrt_f32(x):
    """spatz_sqrt_f32: Newton on 1/sqrt (seed 0x5F3759DF), then one fused correction step."""
    x = np.asarray(x, F32)
    half_x = mul32(F32(0.5), x)
    three_half = F32(1.5)
    y = _from_bits32((np.uint32(0x5F3759DF) - (_bits32(x) >> np.uint32(1))).astype(np.uint32))
    for _ in range(4):
        t = mul32(y, y)
        t = fma32(-half_x, t, three_half)  # fnmsub.s t, half_x, t, three_half
        y = mul32(y, t)
    s = mul32(x, y)
    h = mul32(F32(0.5), y)
    r = fma32(-s, s, x)  # fnmsub.s r, s, s, x
    s = fma32(r, h, s)   # fmadd.s s, r, h, s
    return np.where(x == 0, x, s).astype(F32)


# ---------------------------------------------------------------------------------------------
# Vector sequences (SPATZ_VFDIV_VF / SPATZ_VFDIV_VV), element-wise.
# ---------------------------------------------------------------------------------------------

def vfdiv_vf(n, d):
    """SPATZ_VFDIV_VF(q, n, a, d, y) with y = spatz_recip_f16(d): FP16 vn / d for a scalar d.

    `d` may also be an array broadcasting against `n` (one scalar divisor per row)."""
    n = np.asarray(n, F16)
    d = np.asarray(d, F16)
    y = recip_f16(d)
    q = mul16(n, y)             # vfmul.vf q, n, y
    a = mul16(n, y)             # vfmul.vf a, n, y
    a = fma16(-a, d, n)         # vfnmsub.vf a, d, n:  a = -(a * d) + n
    return fma16(y, a, q)       # vfmacc.vf q, y, a:   q = y * a + q


def vfdiv_vv(n, d):
    """SPATZ_VFDIV_VV(q, n, d, a, y): FP16 vn / vd element-wise."""
    n = np.asarray(n, F16)
    d = np.asarray(d, F16)
    scale, unscl = F16(2.0 ** -4), F16(2.0 ** 4)
    lo, hi, one = F16(2.0 ** -14), F16(4094.0), F16(1.0)
    a = np.abs(d)                                   # vfsgnjx.vv a, d, d
    a = mul16(a, scale)                             # vfmul.vf a, a, 2^-4
    a = np.fmax(a, lo)                              # vfmax.vf (minNum: a NaN operand loses)
    a = np.fmin(a, hi)                              # vfmin.vf
    y = (np.uint16(0x77A0) - a.view(np.uint16)).astype(np.uint16).view(F16)  # vrsub.vx
    for _ in range(2):
        q = fma16(-a, y, one)                       # vfnmsac.vv q, a, y  (q = 1)
        y = fma16(y, q, y)                          # vfmacc.vv y, y, q
    a = mul16(a, unscl)                             # vfmul.vf a, a, 2^4
    a = np.copysign(a, d).astype(F16)               # vfsgnj.vv a, a, d
    y = mul16(y, scale)                             # vfmul.vf y, y, 2^-4
    y = np.copysign(y, d).astype(F16)               # vfsgnj.vv y, y, d
    q = mul16(n, y)                                 # vfmul.vv q, n, y
    a = fma16(-a, q, n)                             # vfnmsub.vv a, q, n: a = -(a * q) + n
    return fma16(y, a, q)                           # vfmacc.vv q, y, a


# ---------------------------------------------------------------------------------------------
# Composite sequences of the kernels in magia-kernels.
# ---------------------------------------------------------------------------------------------

def fastexp16(z, coef, bias):
    """Schraudolph fast exp: vfmul.vf coef / vfadd.vf bias / vfcvt.rtz.xu.f.v, bits as FP16.

    The conversion truncates toward zero and saturates to [0, 65535]; NaN converts to 65535."""
    with np.errstate(over='ignore', invalid='ignore'):
        t = add16(mul16(z, F16(coef)), F16(bias)).astype(np.float64)
        u = np.where(np.isnan(t), 65535.0, np.clip(np.trunc(np.nan_to_num(t, nan=0.0)), 0, 65535))
    return u.astype(np.uint16).view(F16)


SIGMOID_COEF = F16(1477.0)
FASTEXP_BIAS = F16(15360.0)


def sigmoid16(x):
    """sigmoid_fp16_spatz_task: e^min(x,0) / (1 + e^-|x|), both exps fast, SPATZ_VFDIV_VV."""
    x = np.asarray(x, F16)
    with np.errstate(over='ignore', invalid='ignore'):
        num = fastexp16(np.fmin(x, F16(0.0)), SIGMOID_COEF, FASTEXP_BIAS)  # vfmin.vf x, 0
        neg_abs = np.fmin(x, (-x).astype(F16))                            # vfsgnjn, vfmin.vv
        den = add16(fastexp16(neg_abs, SIGMOID_COEF, FASTEXP_BIAS), F16(1.0))
        return vfdiv_vv(num, den)
