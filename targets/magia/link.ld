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
    instrram    : ORIGIN = 0xcc000000, LENGTH = 0x8000
    dataram     : ORIGIN = 0xcc010000, LENGTH = 0xF00000  /* MAGIA: data at 0xCC010000 */
    stack       : ORIGIN = 0x00010000, LENGTH = 0x0C000   /* CV32/PULP stacks below Spatz [0x1C000, 0x20000) */
}

/* Stack information variables.
 * Spatz owns [0x1C000, 0x20000) in the tile SPM (sp = 0x1FFF8, set in spatz_crt0.S); this
 * region stops at 0x1C000 to avoid overlap. The stack pointers are absolute, set by each crt0:
 *   .tile_bss    0x10000 - 0x10400  (1 KB, see .tile_bss below)
 *   PULP stacks  0x17400 - 0x1B400  (8 x 2 KB, sp = 0x1B400 - local_id * 2 KB, pulp_crt0.S)
 *   CV32 stack   0x1B400 - 0x1C000  (3 KB, sp = _stack_start, crt0.S)
 * The symbols below only size the .stack reservation; no crt0 reads them except _stack_start. */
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
       CV32E40PX stores mtvec as mtvec_addr_i[31:8], so keep the PULP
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
     * Placed at the bottom of the stack region (0x10000), far below the lowest stack
     * (0x17400), so the downward-growing stacks never reach it.
     * Zeroed by every control core in crt0 (see _tile_bss_start/_tile_bss_end). */
    _tile_bss_size = 0x400;   /* 1 KiB per-tile scratch */
    .tile_bss (NOLOAD): {
        . = ALIGN(4);
        _tile_bss_start = . ;
        *(.tile_bss)
        *(.tile_bss.*)
        . = _tile_bss_start + _tile_bss_size ;   /* fixed 1 KiB reservation */
        _tile_bss_end = . ;
    } > stack :NONE

    /* Reserves _min_stack bytes near the top of the region (0x17400 - 0x1BC00) so that nothing
     * else is placed where the stacks are. The actual stack pointers are set by crt0.S and
     * pulp_crt0.S (see the layout at the top of this file). */
    .stack ORIGIN(stack) + LENGTH(stack) - _min_stack - _tile_bss_size (NOLOAD): {
        . = ALIGN(4);
        _stack_bottom = .;
        . = . + _min_stack ;
        . = ALIGN(4);
        stack = . ;
        _stack = . ;
    } > stack :NONE
}