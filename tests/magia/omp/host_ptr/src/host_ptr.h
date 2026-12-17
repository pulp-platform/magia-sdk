// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// host_ptr.h - data shared by the host and the device in test_omp_host_ptr.
//
// The descriptor lives in host memory (L2 here) and the device reaches it only
// through 64-bit __host pointers (mixed data model of the CV32 LLVM 23,
// patches 0001-0006). Its layout is the LP64 one of the RTEMS host:
//   - on the device (clang, -D__HERO_DEV) the pointer members are
//     `T __host *`: 64 bits wide and 64-bit aligned (patch 0004);
//   - on the fake host of magia-sdk (32-bit GCC) they are uint64_t, which
//     gives the same layout by hand;
//   - the RTEMS host (64-bit GCC) has its own copy with plain pointers, see
//     cpu-benchmarks-collection target/cheshire/ports/rtems/test_omp_host_ptr.
// HP_OFF_* are the LP64 offsets: both sides check them with _Static_assert.

#ifndef HOST_PTR_H
#define HOST_PTR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __HERO_DEV
#define HOST_PTR(T) T __host *
#else
#define HOST_PTR(T) uint64_t
#endif

#define HP_N       64u                    // floats in src / dst
#define HP_TAG     0xA5u                  // 8-bit load
#define HP_MAGIC   0x0123456789ABCDEFull  // 64-bit load; its bytes and half-words are read too
#define HP_TAGGED  0xCAFE000000001000ull  // host pointer with a non-zero upper half, never dereferenced
#define HP_TAGGED_IDX 3u                  // out_tagged = (uint64_t)(tagged + 3)
#define HP_NATIVE_VAL 0x5A5A1234u         // stored through a native pointer cast to __host
#define HP_BLK_WORDS 16u                  // 64-byte blocks for memcpy / memmove / memset
#define HP_BLKS      3u                   // blk[0] input, cleared; blk[1] = blk[0] + 1; blk[2] = blk[1]
// Upper half of the host addresses given by the fake host (descriptor, src,
// dst, blk): checked on every access by host_access_tagged.c. The RTEMS host
// gives plain L2 addresses (upper half 0, no check).
#define HP_HOST_HI   0x0000005Au

// Bits of out_status, one per check done on the device by tile 0
#define HP_ST_MAGIC   (1u << 0)  // 64-bit load through a __host pointer
#define HP_ST_TAG     (1u << 1)  // 8-bit load
#define HP_ST_MEMCPY  (1u << 2)  // host -> device block copy (memcpy from addrspace(1))
#define HP_ST_NATIVE  (1u << 3)  // native pointer cast to __host (zext), store, read back natively
#define HP_ST_TONAT   (1u << 4)  // __host pointer cast to native (trunc), load
#define HP_ST_SRC_PTR (1u << 5)  // pointer member read from host memory, 64 bits
#define HP_ST_ALL     0x3Fu

struct hp_blk {
    uint32_t w[HP_BLK_WORDS];
};

struct hp_desc {
    uint32_t n;                     //  0
    HOST_PTR(float) src;            //  8: input, read by all tiles
    uint8_t tag;                    // 16
    HOST_PTR(float) dst;            // 24: dst[i] = src[i] * f + tag, split among the tiles
    HOST_PTR(uint32_t) tagged;      // 32: HP_TAGGED, only pointer arithmetic on it
    uint64_t magic;                 // 40: HP_MAGIC
    HOST_PTR(struct hp_blk) blk;    // 48: HP_BLKS blocks, see HP_BLKS
    uint64_t src_copy;              // 56: src again, as an integer (checks HP_ST_SRC_PTR)
    // Outputs, written by tile 0
    uint64_t out_d;                 // 64: firstprivate double d, stored as a double
    uint64_t out_k;                 // 72: ~k, k firstprivate uint64_t
    uint64_t out_tagged;            // 80: (uint64_t)(tagged + HP_TAGGED_IDX)
    uint32_t out_status;            // 88: HP_ST_* of the checks that passed
    uint16_t out_h[2];              // 92: 16-bit stores: n + 0x1000, magic half-word 1
    uint8_t out_b[4];               // 96: 8-bit stores: magic bytes 0..3
    uint32_t out_f_bits;            // 100: firstprivate float f (passed by value)
};                                  // 104

// LP64 layout, checked on every side
#define HP_OFF_SRC        8
#define HP_OFF_TAG        16
#define HP_OFF_DST        24
#define HP_OFF_TAGGED     32
#define HP_OFF_MAGIC      40
#define HP_OFF_BLK        48
#define HP_OFF_OUT_D      64
#define HP_OFF_OUT_STATUS 88
#define HP_OFF_OUT_B      96
#define HP_SIZEOF_DESC    104

_Static_assert(offsetof(struct hp_desc, src) == HP_OFF_SRC, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, tag) == HP_OFF_TAG, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, dst) == HP_OFF_DST, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, tagged) == HP_OFF_TAGGED, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, magic) == HP_OFF_MAGIC, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, blk) == HP_OFF_BLK, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, out_d) == HP_OFF_OUT_D, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, out_status) == HP_OFF_OUT_STATUS, "hp_desc: LP64 layout");
_Static_assert(offsetof(struct hp_desc, out_b) == HP_OFF_OUT_B, "hp_desc: LP64 layout");
_Static_assert(sizeof(struct hp_desc) == HP_SIZEOF_DESC, "hp_desc: LP64 layout");

// Host reference for src[i] (small integers: exact in float)
static inline float hp_src_value(uint32_t i)
{
    return (float)(i % 13u);
}

// Initial content of blk[0]
static inline uint32_t hp_blk_value(uint32_t i)
{
    return 0x01010101u * (i + 1u);
}

// host_access_tagged.c (built with GCC, called by the kernel and read by the
// fake host): the upper half expected for L2 host addresses, 0 = no tag
void hp_set_host_hi(uint32_t hi);
#ifndef __HERO_DEV
extern volatile uint32_t hp_host_hi_checked; // 1 once an access was checked against the tag
extern volatile uint32_t hp_host_hi_errors;  // accesses with a lost or wrong upper half
extern volatile uint64_t hp_host_hi_err_addr; // first of them
extern const char *volatile hp_host_hi_err_op;
#endif

#endif // HOST_PTR_H
