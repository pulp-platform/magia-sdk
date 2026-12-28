/*
 * Copyright (C) 2018-2019 ETH Zurich and University of Bologna
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * SPDX-License-Identifier: Apache-2.0
 */

SEARCH_DIR(.)
__DYNAMIC  =  0;
ENTRY(_start)
MEMORY
{
    instrram    : ORIGIN = 0x8c000000, LENGTH = 0x8000    /* L2_BASE */
    dataram     : ORIGIN = 0x8c010000, LENGTH = 0xF00000  /* MAGIA: data at 0x8C010000 */
    stack       : ORIGIN = 0x000F0000, LENGTH = 0x0C000   /* private stack (STACK_START): CV32/PULP below Spatz [0xFC000, 0x100000) */
}

/* Stack information variables.
 * Spatz owns [0xFC000, 0x100000) in the private stack (_stack_start = 0xFFFF8
 * in spatz_program.ld); this region stops at 0xFC000 to avoid overlap.
 * Each hart gets _stack_slice_size bytes; crt0 computes:
 *   sp = stack - local_id * _stack_slice_size
 * Slot 0 = CV32 main core, slots 1..8 = PULP cluster cores. */
_stack_slice_size = 0x800;                       /* 2 KB per hart */
_stack_hart_count = 9;                           /* 1 main + 8 PULP cores */
_min_stack        = _stack_slice_size * _stack_hart_count;  /* 18 KB total */
_stack_len        = LENGTH(stack);
_stack_start      = ORIGIN(stack) + LENGTH(stack);
ASSERT(_min_stack <= _stack_len, "Configured stacks exceed stack memory");

/* We have to align each sector to word boundaries as our current s19->slm
 * conversion scripts are not able to handle non-word aligned sections. */

PHDRS
{
    text PT_LOAD;
    data PT_LOAD;
    l2ext PT_LOAD;
}

SECTIONS
{
    .vectors :
    {
        . = ALIGN(4);
        KEEP(*(.vectors))
    } > instrram :text

    /* crt0.S points mtvec at the trap table at the start of .vectors; CV32E40P
     * keeps only mtvec[31:8], so the table must be 256-byte aligned. */
    ASSERT((__magia_vectors & 0xFF) == 0, "__magia_vectors (mtvec) must be 256-byte aligned")

    .text : {
        . = ALIGN(4);
        _stext = .;
        *(.text)
        _etext  =  .;
        __CTOR_LIST__ = .;
        LONG((__CTOR_END__ - __CTOR_LIST__) / 4 - 2)
        *(.ctors)
        LONG(0)
        __CTOR_END__ = .;
        __DTOR_LIST__ = .;
        LONG((__DTOR_END__ - __DTOR_LIST__) / 4 - 2)
        *(.dtors)
        LONG(0)
        __DTOR_END__ = .;
        *(.lit)
        *(.shdata)
        _endtext = .;
    }  > instrram :text

    /* Spatz embedded binary - inlined from header file */
    /* Positioned right after CV32 .text in instrram */

    . = ALIGN(4);
    _spatz_binary_start = .;

    .spatz_binary : {
        KEEP(*(.spatz_binary))
    } > instrram :text

    _spatz_binary_end = .;
    _spatz_binary_size = _spatz_binary_end - _spatz_binary_start;

    /* PULP embedded binary - inlined from header file (magia-sdk flow).
       CV32E40P stores mtvec as mtvec_addr_i[31:8], so keep the PULP
       boot address and trap base in the same 256-byte page. */
    .pulp_binary ALIGN(256) : {
        _pulp_binary_start = .;
        KEEP(*(.pulp_binary))
        _pulp_binary_end = .;
    } > instrram :text

    _pulp_binary_size = _pulp_binary_end - _pulp_binary_start;

    /*--------------------------------------------------------------------*/
    /* Global constructor/destructor segment                              */
    /*--------------------------------------------------------------------*/

    .preinit_array     :
    {
      PROVIDE_HIDDEN (__preinit_array_start = .);
      KEEP (*(.preinit_array))
      PROVIDE_HIDDEN (__preinit_array_end = .);
    } > dataram :data

    .init_array     :
    {
      PROVIDE_HIDDEN (__init_array_start = .);
      KEEP (*(SORT(.init_array.*)))
      KEEP (*(.init_array ))
      PROVIDE_HIDDEN (__init_array_end = .);
    } > dataram :data

    .fini_array     :
    {
      PROVIDE_HIDDEN (__fini_array_start = .);
      KEEP (*(SORT(.fini_array.*)))
      KEEP (*(.fini_array ))
      PROVIDE_HIDDEN (__fini_array_end = .);
    } > dataram :data

    .data : {
        . = ALIGN(4);
        sdata  =  .;
        _sdata  =  .;
        *(.data);
        *(.data.*)
        edata  =  .;
        _edata  =  .;
    } > dataram :data

    .rodata : {
        . = ALIGN(4);
        *(.rodata);
        *(.rodata.*)
        /* Names of the offload entries (LLVM 23 clang, omp_tc=llvm23) */
        *(.llvm.rodata.offloading)
    } > dataram :data

    /* OpenMP offload table (HERO clang): one entry per "#pragma omp target"
     * kernel. KEEP: with --gc-sections nobody on the device references
     * __start/__stop_omp_offloading_entries, so the table and the
     * __omp_offloading_* kernels would be discarded; the RTEMS host reads
     * the kernels from the .symtab of this ELF.
     * (from rr/omp-offload-host, Riccardo) */
    omp_offloading_entries : {
        . = ALIGN(4);
        KEEP(*(omp_offloading_entries))
    } > dataram :data

    /* Same table when the kernels are compiled by the LLVM 23 clang
     * (omp_tc=llvm23, omp/hero_magia.cmake): since LLVM 20 the section is
     * llvm_offload_entries and its entries are 8-byte aligned. */
    llvm_offload_entries : {
        . = ALIGN(8);
        KEEP(*(llvm_offload_entries))
    } > dataram :data

    .shbss :
    {
        . = ALIGN(4);
        *(.shbss)
    } > dataram :data

    .bss :
    {
        . = ALIGN(4);
        _bss_start = .;
        *(.bss)
        *(.bss.*)
        *(.sbss)
        *(.sbss.*)
        *(COMMON)
        _bss_end = .;
    } > dataram :data

    .l2ext : {
        . = ALIGN(64);
        *(.l2ext)
        *(.l2ext.*)
    } > dataram :l2ext

    /* Per-tile-aliased scratch (private to each tile, unlike the shared-L2 .bss).
     * Placed above the stack top so the downward-growing stack never reaches it.
     * Zeroed by every hart in crt0 (see _tile_bss_start/_tile_bss_end). */
    _tile_bss_size = 0x400;   /* 1 KiB per-tile scratch */
    .tile_bss (NOLOAD): {
        . = ALIGN(4);
        _tile_bss_start = . ;
        *(.tile_bss)
        *(.tile_bss.*)
        . = _tile_bss_start + _tile_bss_size ;   /* fixed 1 KiB reservation */
        _tile_bss_end = . ;
    } > stack :NONE

    /* Stack placed at the TOP of the CV32/PULP region so crt0 can compute
     * per-hart SP = stack - local_id * _stack_slice_size. */
    .stack ORIGIN(stack) + LENGTH(stack) - _min_stack - _tile_bss_size (NOLOAD): {
        . = ALIGN(4);
        _stack_bottom = .;
        . = . + _min_stack ;
        . = ALIGN(4);
        stack = . ;
        _stack = . ;
    } > stack :NONE
}