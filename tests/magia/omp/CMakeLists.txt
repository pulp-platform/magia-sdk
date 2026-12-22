# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Francesco Seratini <francesco.seratini@chips.it>
#
# Tests for the device-side OpenMP runtime (omp/).

# The kernels are generated from "#pragma omp target": requires the HERO toolchain
# (omp_tc=hero15) or the CV32 LLVM 23 clang (omp_tc=llvm23)
if(HERO_FOUND)
  add_subdirectory(offload)
  add_subdirectory(axpy)
  add_subdirectory(axpy_dma)
  add_subdirectory(matvec)
  add_subdirectory(gesummv)
  add_subdirectory(gesummv_dma)
  add_subdirectory(mathf)
  add_subdirectory(globals)
  # 64-bit __host pointers: mixed data model of the CV32 LLVM 23 only
  if(OMP_TOOLCHAIN STREQUAL "llvm23")
    add_subdirectory(host_ptr)
  endif()
  # Plain OpenMP pointers in the target regions (translated by the host
  # libomptarget): 32-bit unqualified device pointers of the CV32 LLVM 23 only
  if(OMP_TOOLCHAIN STREQUAL "llvm23")
    add_subdirectory(implicit_ptr)
    add_subdirectory(axpy_implicit)
  endif()
else()
  message(STATUS "[MAGIA-SDK] OpenMP toolchain '${OMP_TOOLCHAIN}' not found (HERO: ${HERO_INSTALL}, "
                 "CV32 LLVM: ${CV32_LLVM_INSTALL}): skipping the OpenMP tests "
                 "(omp_tc=hero15 needs HERO_INSTALL and CV32_LLVM_INSTALL, omp_tc=llvm23 only "
                 "CV32_LLVM_INSTALL with clang, see omp/hero_magia.cmake)")
endif()
