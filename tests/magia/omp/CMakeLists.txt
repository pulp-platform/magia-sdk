# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Francesco Seratini <francesco.seratini@chips.it>
#
# Tests for the device-side OpenMP runtime (omp/).

# The kernels are generated from "#pragma omp target": requires the HERO toolchain
if(HERO_FOUND)
  add_subdirectory(offload)
  add_subdirectory(axpy)
  add_subdirectory(axpy_dma)
  add_subdirectory(matvec)
  add_subdirectory(gesummv)
  add_subdirectory(gesummv_dma)
  add_subdirectory(mathf)
else()
  message(STATUS "[MAGIA-SDK] HERO toolchain not found (${HERO_INSTALL}) or CV32 llc not found "
                 "(${CV32_LLVM_INSTALL}): skipping the OpenMP tests "
                 "(set HERO_INSTALL and CV32_LLVM_INSTALL, see omp/hero_magia.cmake)")
endif()
