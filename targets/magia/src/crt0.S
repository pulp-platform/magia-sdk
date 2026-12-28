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

/*
 * Authors: Germain Haugou, ETH (germain.haugou@iis.ee.ethz.ch)
 *          Francesco Conti, ETHZ & UNIBO
 */

#include "addr_map/tile_addr_map.h"

  .section .text
  .global _start
_start:

  # Manually reset (latch-based) registers of the RF
  addi x1, x0, 0
  addi x2, x0, 0
  addi x3, x0, 0
  addi x4, x0, 0
  addi x5, x0, 0
  addi x6, x0, 0
  addi x7, x0, 0
  addi x8, x0, 0
  addi x9, x0, 0
  addi x10, x0, 0
  addi x11, x0, 0
  addi x12, x0, 0
  addi x13, x0, 0
  addi x14, x0, 0
  addi x15, x0, 0
  addi x16, x0, 0
  addi x17, x0, 0
  addi x18, x0, 0
  addi x19, x0, 0
  addi x20, x0, 0
  addi x21, x0, 0
  addi x22, x0, 0
  addi x23, x0, 0
  addi x24, x0, 0
  addi x25, x0, 0
  addi x26, x0, 0
  addi x27, x0, 0
  addi x28, x0, 0
  addi x29, x0, 0
  addi x30, x0, 0
  addi x31, x0, 0

  # Cluster PEs will also starts here to avoid aligning another entry point
  # Just re-route them to the right entry
  csrr    a0, mhartid
  andi    a1, a0, 0x1f
  srli    a0, a0, 5
  # Control-core IRQ inputs are disconnected; use EU polling / event loads.
  csrci   mstatus, 8
  csrw    mie, zero

  # Trap vector: the .vectors table (32 x jal _magia_trap_entry, see below).
  # CV32E40P keeps only mtvec[31:8] (vectored mode): .vectors must be 256-byte
  # aligned (link.ld). mscratch != 0 marks a hart already in the trap handler.
  la      t0, __magia_vectors
  ori     t0, t0, 1
  csrw    mtvec, t0
  csrw    mscratch, zero

#if defined(__riscv_f) && defined(__cv32e40p__)
  li      t0, 0x2000
  csrrs   zero, mstatus, t0
#endif

#if CLEAR_BSS == 1
  # clear the bss segment
  csrr    t2, mhartid
  bnez    t2, skip_bss_clear
  la      t0, _bss_start
  la      t1, _bss_end
1:
  sw      zero, 0(t0)
  addi    t0, t0, 4
  bltu    t0, t1, 1b

skip_bss_clear:
#endif

# clear the per-tile .tile_bss on every hart (per-tile aliased memory, so
  # each control core must zero its own copy - unlike the shared-L2 .bss above)
  la      t0, _tile_bss_start
  la      t1, _tile_bss_end
  bgeu    t0, t1, 3f
2:
  sw      zero, 0(t0)
  addi    t0, t0, 4
  bltu    t0, t1, 2b
3:

  /* Stack initialization: top of the CV32 stack band (link.ld), grows down.
   * Must use _stack_start (region top), NOT `stack` (region bottom + _min_stack),
   * otherwise sp starts near the floor and underflows past STACK_START. */
  la   x2, _stack_start

.section .text

  // On all other chips we simply pass 0.
  addi  a0, x0, 0
  addi  a1, x0, 0

  // Jump to main program entry point (argc = a0, argv = a1).
  la    t2, main
  jalr  x1, t2
  mv    s0, a0

  /* If program returns from main, call exit routine */
  mv   a0, s0
  la   t2, exit
  jalr  x1, t2

  .global _init
  .global _fini
_init:
_fini:
  # These don't have to do anything since we use init_array/fini_array.
  ret

  # magia_exit_code(a0 = code): ends the hart as a return from main (trap.c,
  # ubsan_minimal.c). Never returns.
  .global magia_exit_code
magia_exit_code:
  mv   s0, a0

exit:
 csrr    a0, mhartid
 andi    s0, s0, 0x7ff
 li      a1, TEST_END_ADDR
 li      a2, 0x800
 xor     s0, s0, a2
 add     a1, a1, a0
 add     a1, a1, a0
 sh      s0, 0(a1)
# park the core for good, asleep: no event (or interrupt) may wake it, so
# that a pending one (e.g. a completion pulse that no wait consumed) neither
# makes it run past exit nor spin in the loop below
 csrw    mie, zero
#if defined(CV32E40P) || defined(CV32E40PX) 
 li      a1, EU_BASE     # EU_CORE_MASK
 sw      zero, 0(a1)
exit_park:
 cv.elw	 zero, 0x38(a1)  # EU_CORE_EVENT_WAIT
 j       exit_park
#elif defined(CV32E40X)
exit_park:
 wfi
 j       exit_park
#endif

  # Trap entry (all exceptions and interrupts, from the .vectors table).
  # sp is reset to the top of the tile stack: the trap never returns. A trap
  # inside the handler (mscratch already set) parks the hart.
  .global _magia_trap_entry
_magia_trap_entry:
  csrr    t0, mscratch
  bnez    t0, 2f
  li      t0, 1
  csrw    mscratch, t0
  la      sp, _stack_start
  csrr    a0, mcause
  csrr    a1, mepc
  csrr    a2, mtval
  la      t1, magia_trap_handler
  jalr    ra, t1
2:
  j       2b

.section .vectors, "ax"
.option norvc;

  # Vectored trap table at mtvec: exceptions use entry 0, interrupt n entry n
  # (interrupts are disabled at boot, the other entries are a safety net).
  .global __magia_vectors
__magia_vectors:
  .rept 32
  jal x0, _magia_trap_entry
  .endr

  .org 0x80
  jal x0, _start