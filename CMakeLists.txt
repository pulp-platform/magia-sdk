# Copyright 2024-2025 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Moritz Scherer <scheremo@iis.ee.ethz.ch>
# Viviane Potocnik <vivianep@iis.ee.ethz.ch>
# Philip Wiese <wiesep@iis.ee.ethz.ch>
# Alberto Dequino <alberto.dequino@unibo.it>

cmake_minimum_required(VERSION 3.13)

set(CMAKE_C_STANDARD 99)

set(CMAKE_C_COMPILER_WORKS 1)

set(CMAKE_EXPORT_COMPILE_COMMANDS TRUE)

set(CMAKE_EXE_LINKER_FLAGS_INIT "--specs=nosys.specs")
set(CMAKE_LINK_LIBRARY_USING_WHOLE_ARCHIVE
"-Wl,--whole-archive <LIBRARY> -Wl,--no-whole-archive"
)
set(CMAKE_LINK_LIBRARY_USING_WHOLE_ARCHIVE_SUPPORTED True)

set(CMAKE_EXPORT_COMPILE_COMMANDS 1)

if (COMPILER STREQUAL "GCC_PULP")
    set(CMAKE_TOOLCHAIN_FILE cmake/toolchain_gcc_pulp.cmake)
elseif (COMPILER STREQUAL "GCC_MULTILIB")
    set(CMAKE_TOOLCHAIN_FILE cmake/toolchain_gcc_multilib.cmake)
elseif (COMPILER STREQUAL "LLVM")
    set(CMAKE_TOOLCHAIN_FILE cmake/toolchain_llvm.cmake)
else()
    message(FATAL_ERROR "Compiler option not supported or set. Supported options are GCC and LLVM")
endif ()

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

project(magia-sdk LANGUAGES C ASM)

# Speed up rebuilds with ccache when available (opt-out via -DUSE_CCACHE=OFF).
option(USE_CCACHE "Use ccache to speed up (re)compilation if available" ON)
if (USE_CCACHE)
    find_program(CCACHE_PROGRAM ccache)
    if (CCACHE_PROGRAM)
        message(STATUS "[MAGIA-SDK] ccache                  : ${CCACHE_PROGRAM}")
        set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
        set(CMAKE_ASM_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    else()
        message(STATUS "[MAGIA-SDK] ccache                  : not found (disabled)")
    endif()
endif()

set(ABI ilp32)

# Address 0 is the first word of the L1
add_compile_options(-fno-delete-null-pointer-checks)

if (COMPILER STREQUAL "GCC_PULP")
    set(ISA rv32imcxgap9)
endif ()

# UBSan (make build ubsan=1). Applied only where MAGIA_UBSAN_FLAGS is used:
# omptarget, the OpenMP test host sources and the HERO device kernels
# (omp_hero_kernels). Not to hal, drivers or the runtime sources (crt0.S, io.c,
# trap.c, ubsan_minimal.c), which are compiled into every test. Failed checks
# are printed by targets/magia/src/ubsan_minimal.c (no UBSan runtime in the
# toolchains, -nostdlib).
if(UBSAN)
    set(MAGIA_UBSAN_FLAGS -fsanitize=undefined)
else()
    set(MAGIA_UBSAN_FLAGS "")
endif()

if (COMPILER STREQUAL "GCC_MULTILIB")
if ((CONTROL_CORE STREQUAL "CV32E40P") OR (CONTROL_CORE STREQUAL "CV32E40PX"))
    set(ISA rv32imac_xcvalu_xcvbi_xcvbitmanip_xcvhwlp_xcvmac_xcvmem_xcvsimd_xcvelw_zfinx_zhinxmin)
elseif (CONTROL_CORE STREQUAL "CV32E40X")
    set(ISA rv32imac_zfinx_zhinxmin)
endif ()
endif ()

if (COMPILER STREQUAL "LLVM")
    if ((CONTROL_CORE STREQUAL "CV32E40P") OR (CONTROL_CORE STREQUAL "CV32E40PX"))
        set(ISA rv32imac_zicsr_zifencei_zfinx_zhinx_xcvalu_xcvbf_xcvbi_xcvbitmanip_xcvelw_xcvhwlp_xcvmac_xcvmem_xcvsimd_xcvhv_xcvbfv)
    elseif (CONTROL_CORE STREQUAL "CV32E40X")
        message(FATAL_ERROR "LLVM compiler is not currently supported for control core X")
    endif ()
endif ()

if (COMPILER STREQUAL "LLVM")
    set(OBJDUMP_ARCH_FLAGS "")
else ()
    set(OBJDUMP_ARCH_FLAGS "-Mmarch=${ISA}")
endif ()


message(STATUS "[MAGIA-SDK] ABI                     : ${ABI}")
message(STATUS "[MAGIA-SDK] ISA                     : ${ISA}")
message(STATUS "[MAGIA-SDK] UBSAN                   : ${MAGIA_UBSAN_FLAGS}")
if (${DISASSEMBLE_LIBRARIES})
    message(STATUS "[MAGIA-SDK] DISASSEMBLE_LIBRARIES : ON")
else()
    message(STATUS "[MAGIA-SDK] DISASSEMBLE_LIBRARIES : OFF")
endif()

# Set host-specific flags
set(MESH_ARCH   "riscv32")
set(MESH_FAMILY "riscv32")
set(MESH_ENDIAN "little")
set(MESH_SYSTEM "unknown")

include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)

# Spatz support
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spatz_config.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spatz_helpers.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/bootrom_helpers.cmake)

# PULP cluster support
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/pulp_config.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/pulp_helpers.cmake)

################################################################################
# Add subdirectories                                                           #
################################################################################

# Targets have to be included before the other folders to make them available
# Depending on the target, following static libraries have to added by the targets
add_subdirectory(targets)

# Include other subdirectories
add_subdirectory(hal)
# add_subdirectory(devices)
add_subdirectory(drivers)
add_subdirectory(mglib)
add_subdirectory(omp)
add_subdirectory(kernels)

################################################################################
# Testing                                                                      #
################################################################################
if (TESTPATH STREQUAL "")
    add_subdirectory(tests)
else()
    add_subdirectory(${TESTPATH} ${TEST_BUILD_BINARY_DIR})
endif()
