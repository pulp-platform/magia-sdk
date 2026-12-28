# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Francesco Seratini <francesco.seratini@chips.it>
#
# OpenMP offload of a kernel calling math.h functions (sinf, cosf).
# src/kernels_mathf.c holds the HERO target region, compiled by the HERO chain
# (omp_hero_kernels() in omp/hero_magia.cmake). src/test_mathf.c is the fake
# host; main() and the device loop are in the omptarget library.
#
#   make build tiles=1 spatz=0 test=test_omp_mathf
#   make run   tiles=1 platform=gvsoc test=test_omp_mathf
#
# The SDK links with -nostdlib and has no libm: sinf/cosf come from the picolibc
# built for rv32imc_zfinx (suggested by A. Dequino), whose math functions use
# the CV32E40P FPU. Its errno is thread-local, but in this build the math
# functions never set errno (_WANT_MATH_ERRNO undefined), so no TLS setup is
# needed. Only the members actually referenced are pulled from the archive:
# printf, memcpy, ... keep coming from the SDK runtime.
# Point PICOLIBC_MATH_LIBC to another libc.a to compare, e.g. the soft-float
# .../picolibc/riscv/rv32imc/lib/libc.a.

set(PICOLIBC_MATH_LIBC
    "/opt/riscv/llvm-20.1.8-2dcfd2d/picolibc/riscv/rv32imc_zfinx/lib/libc.a"
    CACHE FILEPATH "picolibc libc.a providing the math.h functions of the OpenMP kernels")

set(TEST_NAME test_omp_mathf)

set(KERNELS_OBJ ${CMAKE_CURRENT_BINARY_DIR}/kernels_mathf.o)
omp_hero_kernels(${KERNELS_OBJ}
  ${CMAKE_CURRENT_LIST_DIR}/src/kernels_mathf.c)

set(HOST_SRC ${CMAKE_CURRENT_LIST_DIR}/src/test_mathf.c)

add_executable(${TEST_NAME} ${HOST_SRC} ${KERNELS_OBJ})

# Workaround for the CORE-V GCC xcvmem ICE: see OMP_ISA in omp/CMakeLists.txt.
# UBSan (make build ubsan=1) on the host sources only, not on the runtime
# sources (crt0.S, io.c, trap.c, ubsan_minimal.c) compiled into the test.
set(HOST_SRC_OPTIONS -march=${OMP_ISA} ${MAGIA_UBSAN_FLAGS})
set_source_files_properties(${HOST_SRC} PROPERTIES COMPILE_OPTIONS "${HOST_SRC_OPTIONS}")

# picolibc after the SDK libraries, so that it only resolves what they leave
# undefined (the math functions); gcc last for any helper picolibc may need.
target_link_libraries(${TEST_NAME} PUBLIC omptarget runtime ${PICOLIBC_MATH_LIBC})
if(NOT COMPILER_NAME STREQUAL "LLVM") # compiler-rt is already linked by `runtime`
  target_link_libraries(${TEST_NAME} PUBLIC gcc)
endif()

add_custom_command(
        TARGET ${TEST_NAME}
        POST_BUILD
        COMMAND ${CMAKE_OBJDUMP} -dhS ${OBJDUMP_ARCH_FLAGS} $<TARGET_FILE:${TEST_NAME}> > $<TARGET_FILE:${TEST_NAME}>.s)
