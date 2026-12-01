// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Francesco Seratini <francesco.seratini@chips.it>
//
// kmp_magia.h - SPMD OpenMP team of the MAGIA device runtime.
//
// Every tile runs the target region (SPMD, as in HERO): one thread per tile,
// thread id = hartid. FractalSync provides the mesh-wide barrier.
// Included by the runtime (omp/src) and by the device kernels of the tests
// (HERO: pulp_get_core_id() / pulp_barrier()).

#pragma once

// Thread id (= hartid) and number of threads (= number of tiles)
int omp_get_thread_num(void);
int omp_get_num_threads(void);

// Mesh-wide barrier (FractalSync). No-op with a single tile.
void omp_magia_barrier(void);
