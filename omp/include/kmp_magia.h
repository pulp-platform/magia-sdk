// kmp_magia.h - multi-tile OpenMP team of the MAGIA device runtime.
//
// The target region runs on tile 0 (initial thread). "#pragma omp parallel"
// forks to the control cores of all the tiles of the mesh (one thread per
// tile, thread id = hartid) and FractalSync provides the mesh-wide barrier.

#pragma once

#include <stdint.h>

// Mesh-wide barrier (FractalSync). No-op with a single tile.
void omp_magia_barrier(void);

// Tiles 1..N-1: wait for "omp parallel" regions forked by tile 0 and run them.
// Returns when tile 0 calls kmp_workers_exit().
int kmp_worker_loop(void);

// Tile 0: release the worker tiles at the end of the program.
void kmp_workers_exit(void);

// printf callable from the kernels compiled by the HERO clang (the SDK printf
// is static). Not serialized: concurrent calls from different tiles interleave.
int omp_magia_printf(const char *fmt, ...);
