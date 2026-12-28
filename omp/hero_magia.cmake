# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Francesco Seratini <francesco.seratini@chips.it>
#
# HERO toolchain used to compile the "#pragma omp target" regions into device
# code for MAGIA (CV32E40P control core, rv32imc). CMake port of the HERO flow:
#   - hero-tools/apps/omp/common/devices.mk and default.mk (compilation chain)
#   - HeroDevice.cpp (-hero1-* options)
# LLVM is not modified: all options are passed on the command line.
# Variables are CACHE because omp_hero_kernels() is called from the test
# directories, which do not see the normal variables of omp/.
#
# HERO sources: https://github.com/FondazioneChipsIT/hero-tools (branch 0.2.x,
# tested with commit 9059094). In the comments of omp/ and tests/magia/omp/,
# "hero-tools/<path>" refers to a file of this repository.
#
# Toolchain build: source hero-tools/scripts/setenv.sh && make hero-tc-llvm -> hero-tools/install

# HERO_INSTALL defaults to a local path of the author's machine: point it to
# your hero-tools/install, e.g. `export HERO_INSTALL=<path>` before `make build`
# (or `cmake -DHERO_INSTALL=<path>`).
if(DEFINED ENV{HERO_INSTALL})
  set(_hero_default "$ENV{HERO_INSTALL}")
else()
  set(_hero_default "/data2/fseratini/HERO2/install")
endif()
set(HERO_INSTALL "${_hero_default}" CACHE PATH "HERO toolchain install dir (clang/llc/hc-omp-pass)")

set(HERO_CLANG "${HERO_INSTALL}/bin/clang" CACHE INTERNAL "")
set(HERO_COB "${HERO_INSTALL}/bin/clang-offload-bundler" CACHE INTERNAL "")
set(HERO_HOP "${HERO_INSTALL}/bin/hc-omp-pass" CACHE INTERNAL "")            # runs the HERCULES passes
# Old backend: LLVM 15 from HERO. With zfinx it turns C float arithmetic into
# soft-float calls (__mulsf3, __addsf3, ...).
# set(HERO_LLC "${HERO_INSTALL}/bin/llc" CACHE INTERNAL "")

# Previous backend: llc from LLVM 20.1.8, which generates zfinx FP instructions
# from C, but has no CORE-V hardware loops (xcvhwlp) and no cv32e40p tuning.
# set(LLVM20_INSTALL "/opt/riscv/llvm-20.1.8-2dcfd2d" CACHE PATH "LLVM 20 install dir (llc for the device kernels)")
# set(HERO_LLC "${LLVM20_INSTALL}/bin/llc" CACHE INTERNAL "")

# Current backend: llc from the CV32 LLVM toolchain of G. Tagliavini (EEESlab
# llvm-project, branch xcv_support, LLVM 23).
# It supports all the CORE-V extensions (hardware loops, post-increment
# load/store, MAC, SIMD) and the cv32e40p scheduling model.
# Only the last step (llc) changes: clang, offload-bundler and hc-omp-pass stay on
# LLVM 15. The new llc reads the textual IR produced by the HERO chain (verified
# on axpy/matvec/gesummv/mathf/offload, 1 tile and 2x2 mesh, GVSoC), but IR
# compatibility across LLVM versions is not guaranteed. Long-term fix: port the
# HERO patches to it.
#
# How to get it (only bin/llc is used; tested with commit a2b25ab41):
#   git clone -b xcv_support https://github.com/EEESlab/llvm-project.git
#   cmake -S llvm-project/llvm -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
#         -DLLVM_TARGETS_TO_BUILD=RISCV -DCMAKE_INSTALL_PREFIX=<install dir>
#   ninja -C build install
# then point CV32_LLVM_INSTALL to <install dir>: `export CV32_LLVM_INSTALL=<path>`
# before `make build` (or `cmake -DCV32_LLVM_INSTALL=<path>`). The default is a
# local path of the author's machine, as for HERO_INSTALL.
if(DEFINED ENV{CV32_LLVM_INSTALL})
  set(_cv32_default "$ENV{CV32_LLVM_INSTALL}")
else()
  set(_cv32_default "/data2/fseratini/cv32-toolchain/cv32-toolchain")
endif()
set(CV32_LLVM_INSTALL "${_cv32_default}"
    CACHE PATH "CV32 LLVM toolchain install dir (llc for the device kernels)")
set(HERO_LLC "${CV32_LLVM_INSTALL}/bin/llc" CACHE INTERNAL "")
# -mcpu=cv32e40p: cv32e40p scheduling model (its feature set is only the integer
#   xcv extensions; the full ISA comes from HERO_MAGIA_LLC_ATTR below).
# -cvhwloop-pad-short-bodies: also turn loops shorter than 3 instructions into
#   hardware loops, padding them with a nop.
set(HERO_LLC_FLAGS -mcpu=cv32e40p -cvhwloop-pad-short-bodies CACHE INTERNAL "")

# TODO(RTEMS host): replace the HERO Linux host triple with the RTEMS one once
# the host side of kernels_omp.c is compiled and used (discarded today).
set(HERO_HOST_TRIPLE "riscv64-hero-linux-gnu" CACHE INTERNAL "")
set(HERO_DEV_TRIPLE "riscv32-hero-hero1-elf" CACHE INTERNAL "")

# Device ISA: rv32imc + zfinx (CV32E40P FPU, floats in integer registers).
# The attributes must also be passed to llc, otherwise it marks the object as
# plain rv32i (no RVC flag) and objdump cannot decode it.
# NOTE: LLVM 15 accepts zfinx but does not generate FP instructions from C:
# float arithmetic becomes soft-float calls (__mulsf3, ...). Hot loops use
# zfinx inline asm (e.g. fmadd.s on integer registers).
# With a newer llc (see HERO_LLC above) C float arithmetic is compiled to
# native zfinx instructions, so the inline asm is no longer needed.
# HERO_MAGIA_MARCH goes to the LLVM 15 clang, which knows no xcv extension: it
# stays rv32imc_zfinx. HERO_MAGIA_LLC_ATTR goes to llc and matches the SDK ISA
# for the CV32E40P (ISA in the top-level CMakeLists.txt).
set(HERO_MAGIA_MARCH "rv32imc_zfinx" CACHE INTERNAL "")
# set(HERO_MAGIA_LLC_ATTR "+m,+c,+zfinx" CACHE INTERNAL "")   # with the LLVM 20 llc
set(HERO_MAGIA_LLC_ATTR "+m,+c,+zfinx,+zhinxmin,+xcvalu,+xcvbi,+xcvbitmanip,+xcvhwlp,+xcvmac,+xcvmem,+xcvsimd,+xcvelw"
    CACHE INTERNAL "")

# Used for headers only (stdint.h), no library is linked from it.
# TODO: switch to an rv32imc-ilp32 sysroot.
set(HERO_MAGIA_SYSROOT "${HERO_INSTALL}/rv32imafd-ilp32d/riscv32-unknown-elf"
    CACHE PATH "Device sysroot for the HERO clang (headers only)")

# ---------------------------------------------------------------------------
# Toolchain for the device kernels: `make build omp_tc=hero15|llvm23`
# (cmake -DOMP_TOOLCHAIN=...).
#   llvm23 (default): clang and llc of the CV32 LLVM 23 toolchain (CV32_LLVM_INSTALL),
#     built with the mixed data model patches 0001-0006 (64-bit host /
#     32-bit RV32 device). They replace the HERO chain:
#       - 64-bit host -> 32-bit device offloading (0003): no HERO driver
#       - kernel arguments as 64-bit slots (0005): same buffer as the
#         OmpKernelWrapper wrapper, the kernel takes a pointer to it
#       - host pointer legalizer in llc (0001, 0002): replaces
#         OmpHostPointerLegalizer, only for __host pointers
#       - __host/__device predefined (0006): __device is empty
#     Unqualified pointers are native 32-bit device pointers (with HERO they
#     are 64-bit host pointers): fine for MAGIA, where mapped data are in L2.
#     The offload table is in "llvm_offload_entries" (OMP_TC_LLVM23 in
#     omp_offload_entries.h, targets/magia/link.ld).
#     HERO_INSTALL is not used.
#   hero15: HERO LLVM 15 clang + hc-omp-pass, then the CV32 llc (previous
#     default, kept for comparison).
# ---------------------------------------------------------------------------
set(OMP_TOOLCHAIN "llvm23" CACHE STRING "Toolchain for the OpenMP device kernels (hero15|llvm23)")
set_property(CACHE OMP_TOOLCHAIN PROPERTY STRINGS hero15 llvm23)
if(NOT OMP_TOOLCHAIN MATCHES "^(hero15|llvm23)$")
  message(FATAL_ERROR "[MAGIA-SDK] OMP_TOOLCHAIN='${OMP_TOOLCHAIN}': use hero15 or llvm23")
endif()

set(OMP_LLVM23_CLANG "${CV32_LLVM_INSTALL}/bin/clang" CACHE INTERNAL "")
set(OMP_LLVM23_DEV_TRIPLE "riscv32-unknown-elf" CACHE INTERNAL "")
# Host side of the kernel sources: compiled only to get the offload metadata
# (kernel names), then discarded (--offload-device-only).
# TODO(RTEMS host): use the RTEMS triple once the host side is used.
set(OMP_LLVM23_HOST_TRIPLE "riscv64-unknown-elf" CACHE INTERNAL "")
# Headers only (stdint.h, stdio.h declarations): newlib of the SDK GCC, i.e.
# the GCC found by the toolchain file (CMAKE_C_COMPILER, resolved from PATH).
# Nothing is hard-coded: the path is asked to that GCC at configure time
# (-print-sysroot), with <gcc prefix>/../<triple> as fallback, e.g.
# ~/riscv-corev/bin/riscv64-unknown-elf-gcc -> ~/riscv-corev/riscv64-unknown-elf.
# Override with -DOMP_LLVM23_SYSROOT=<dir containing include/stdio.h>.
# compiler=LLVM: still the newlib headers of riscv64-unknown-elf-gcc, from PATH
# (the SDK Makefile takes objdump and objcopy from there as well): the picolibc
# headers of the SDK clang clash with the clang offload wrappers of stdio.h.
set(_omp_gcc "${CMAKE_C_COMPILER}")
if(COMPILER_NAME STREQUAL "LLVM")
  find_program(OMP_NEWLIB_GCC riscv64-unknown-elf-gcc)
  set(_omp_gcc "${OMP_NEWLIB_GCC}")
endif()
if(NOT DEFINED CACHE{OMP_LLVM23_SYSROOT})
  execute_process(COMMAND ${_omp_gcc} -print-sysroot
                  OUTPUT_VARIABLE _omp_sysroot OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET RESULT_VARIABLE _omp_rc)
  if(NOT _omp_rc EQUAL 0 OR NOT EXISTS "${_omp_sysroot}/include/stdio.h")
    get_filename_component(_omp_gcc_dir "${_omp_gcc}" DIRECTORY)
    get_filename_component(_omp_gcc_name "${_omp_gcc}" NAME)
    string(REGEX REPLACE "-gcc(-[0-9.]+)?$" "" _omp_gcc_prefix "${_omp_gcc_name}")
    get_filename_component(_omp_sysroot "${_omp_gcc_dir}/../${_omp_gcc_prefix}" ABSOLUTE)
  endif()
  set(OMP_LLVM23_SYSROOT "${_omp_sysroot}"
      CACHE PATH "Device sysroot for the LLVM 23 clang (headers only)")
endif()
if(OMP_TOOLCHAIN STREQUAL "llvm23" AND NOT EXISTS "${OMP_LLVM23_SYSROOT}/include/stdio.h")
  message(WARNING "[MAGIA-SDK] OMP_LLVM23_SYSROOT='${OMP_LLVM23_SYSROOT}' has no include/stdio.h: "
                  "the OpenMP kernels will not compile. Pass -DOMP_LLVM23_SYSROOT=<newlib dir>.")
endif()
# Full SDK ISA and CPU, also to clang: it writes them in the target-features
# of each function, which llc uses instead of -mattr.
set(OMP_LLVM23_MARCH "${ISA}" CACHE INTERNAL "")

# Read by tests/magia/omp to decide whether to build the tests: the whole chain
# must be there (hero15: HERO clang + hc-omp-pass and the CV32 llc;
# llvm23: clang and llc of the CV32 LLVM 23)
if(OMP_TOOLCHAIN STREQUAL "llvm23")
  if(EXISTS "${OMP_LLVM23_CLANG}" AND EXISTS "${HERO_LLC}")
    set(HERO_FOUND TRUE CACHE INTERNAL "HERO toolchain found")
  else()
    set(HERO_FOUND FALSE CACHE INTERNAL "HERO toolchain found")
  endif()
elseif(EXISTS "${HERO_CLANG}" AND EXISTS "${HERO_HOP}" AND EXISTS "${HERO_LLC}")
  set(HERO_FOUND TRUE CACHE INTERNAL "HERO toolchain found")
else()
  set(HERO_FOUND FALSE CACHE INTERNAL "HERO toolchain found")
endif()
message(STATUS "[MAGIA-SDK] OpenMP device toolchain : ${OMP_TOOLCHAIN} (found: ${HERO_FOUND})")

# Device headers shared by all kernels (hero_64_magia.h)
set(HERO_OMP_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/include" CACHE INTERNAL "")

# omp_hero_kernels(<out_obj> <src.c> [<extra_include_dir> ...])
#
# Builds <out_obj> from <src.c> with the same chain as hero-tools/apps/omp/common/default.mk:
#   1) clang -emit-llvm          -> <base>.ll             (host + device bundle)
#   2) clang-offload-bundler     -> <base>-hero1.ll       (device only)
#   3) OmpKernelWrapper          -> <base>-hero1.TMP.1.ll (f(uint64_t argbuf) wrappers)
#   4) OmpHostPointerLegalizer   -> <base>-hero1.TMP.2.ll (host accesses -> hero_load/store)
#   5) llc                       -> <out_obj>             (rv32imc)
# Intermediate files are kept in the test build directory for inspection.
#
# With OMP_TOOLCHAIN=llvm23 the chain is (same <out_obj>):
#   1) clang 23 --offload-device-only -S -emit-llvm -> <base>-llvm23.ll (device only)
#   2) llc (same as step 5 above)                   -> <out_obj>
function(omp_hero_kernels out_obj src)
  get_filename_component(base "${src}" NAME_WE)
  set(b "${CMAKE_CURRENT_BINARY_DIR}/${base}")

  if(OMP_TOOLCHAIN STREQUAL "llvm23")
    set(dev ${OMP_LLVM23_DEV_TRIPLE})
    # -Xopenmp-target: device compilation only. __HERO_DEV is kept so that the
    # kernel sources stay shared with the HERO chain.
    set(dev_flags
      -Xopenmp-target=${dev} -march=${OMP_LLVM23_MARCH}
      -Xopenmp-target=${dev} -mcpu=cv32e40p
      -Xopenmp-target=${dev} -D__HERO_DEV
      -Xopenmp-target=${dev} -I${HERO_OMP_INCLUDE}
    )
    foreach(inc_dir ${ARGN})
      list(APPEND dev_flags -Xopenmp-target=${dev} -I${inc_dir})
    endforeach()
    foreach(f ${MAGIA_UBSAN_FLAGS})
      list(APPEND dev_flags -Xopenmp-target=${dev} ${f})
    endforeach()

    # -Wno-unused-value: the "(volatile T)x;" statements of the HERO kernels
    add_custom_command(
      OUTPUT  ${b}-llvm23.ll
      COMMAND ${OMP_LLVM23_CLANG} -fopenmp -fopenmp-targets=${dev} --offload-device-only
              -target ${OMP_LLVM23_HOST_TRIPLE} --sysroot=${OMP_LLVM23_SYSROOT}
              -S -emit-llvm -O2 -Wno-unused-value ${dev_flags}
              ${src} -o ${b}-llvm23.ll
      DEPENDS ${src} ${HERO_OMP_INCLUDE}/hero_64_magia.h
      IMPLICIT_DEPENDS C ${src}
      COMMENT "[LLVM23] clang -fopenmp --offload-device-only ${base}.c"
      VERBATIM)

    # -riscv-host-pointers: llc replaces the data layout of the .ll with the
    # one of its target machine, which has address space 1 (__host pointers)
    # 64 bits wide only with this option (clang sets it through
    # TargetOptions::OffloadHostPointers, llc cannot). Without it __host
    # pointers silently become 32-bit and the host pointer legalizer
    # (patch 0002) does nothing: see tests/magia/omp/host_ptr.
    add_custom_command(
      OUTPUT  ${out_obj}
      COMMAND ${HERO_LLC} -filetype=obj -mattr=${HERO_MAGIA_LLC_ATTR} ${HERO_LLC_FLAGS}
              -riscv-host-pointers
              ${b}-llvm23.ll -o ${out_obj}
      DEPENDS ${b}-llvm23.ll
      COMMENT "[LLVM23] llc -> ${base}.o"
      VERBATIM)

    set_source_files_properties(${out_obj} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    return()
  endif()

  set(dev_flags
    --hero1-sysroot=${HERO_MAGIA_SYSROOT}
    -hero1-march=${HERO_MAGIA_MARCH}
    -hero1-D__HERO_DEV
    -hero1-I${HERO_OMP_INCLUDE}
  )
  foreach(inc_dir ${ARGN})
    list(APPEND dev_flags -hero1-I${inc_dir})
  endforeach()

  # UBSan on the device code only (make build ubsan=1): each flag goes to the
  # device compilation through -Xopenmp-target. The HERCULES passes keep the
  # __ubsan_handle_* calls (32-bit i8* data, same ABI as GCC).
  foreach(f ${MAGIA_UBSAN_FLAGS})
    list(APPEND dev_flags -Xopenmp-target=${HERO_DEV_TRIPLE} ${f})
  endforeach()

  add_custom_command(
    OUTPUT  ${b}.ll
    COMMAND ${HERO_CLANG} -c -emit-llvm -S -O2 -target ${HERO_HOST_TRIPLE}
            -fopenmp=libomp -fopenmp-targets=${HERO_DEV_TRIPLE} ${dev_flags}
            ${src} -o ${b}.ll
    DEPENDS ${src} ${HERO_OMP_INCLUDE}/hero_64_magia.h
    IMPLICIT_DEPENDS C ${src}             # headers next to the source (e.g. gesummv.h)
    COMMENT "[HERO] clang -fopenmp ${base}.c"
    VERBATIM)

  add_custom_command(
    OUTPUT  ${b}-hero1.ll ${b}-host.ll
    COMMAND ${HERO_COB} -inputs=${b}.ll -outputs=${b}-host.ll,${b}-hero1.ll -type=ll
            -targets=host-${HERO_HOST_TRIPLE},openmp-${HERO_DEV_TRIPLE} -unbundle
    DEPENDS ${b}.ll
    COMMENT "[HERO] clang-offload-bundler -unbundle"
    VERBATIM)

  add_custom_command(
    OUTPUT  ${b}-hero1.TMP.1.ll
    COMMAND ${CMAKE_COMMAND} -E env HERO_INSTALL=${HERO_INSTALL}
            ${HERO_HOP} ${b}-hero1.ll OmpKernelWrapper "HERCULES-omp-kernel-wrapper" ${b}-hero1.TMP.1.ll
    DEPENDS ${b}-hero1.ll
    COMMENT "[HERO] OmpKernelWrapper"
    VERBATIM)

  add_custom_command(
    OUTPUT  ${b}-hero1.TMP.2.ll
    COMMAND ${CMAKE_COMMAND} -E env HERO_INSTALL=${HERO_INSTALL}
            ${HERO_HOP} ${b}-hero1.TMP.1.ll OmpHostPointerLegalizer "HERCULES-omp-host-pointer-legalizer" ${b}-hero1.TMP.2.ll
    DEPENDS ${b}-hero1.TMP.1.ll
    COMMENT "[HERO] OmpHostPointerLegalizer"
    VERBATIM)

  add_custom_command(
    OUTPUT  ${out_obj}
    COMMAND ${HERO_LLC} -filetype=obj -mattr=${HERO_MAGIA_LLC_ATTR} ${HERO_LLC_FLAGS}
            ${b}-hero1.TMP.2.ll -o ${out_obj}
    DEPENDS ${b}-hero1.TMP.2.ll
    COMMENT "[HERO] llc -> ${base}.o"
    VERBATIM)

  set_source_files_properties(${out_obj} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
endfunction()
