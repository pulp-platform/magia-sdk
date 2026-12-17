/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * MAGIA control core trap handler (Chips-IT).
 *
 * crt0.S points mtvec at the .vectors table (32 entries, vectored mode as in
 * CV32E40P): every exception, and any interrupt, jumps to _magia_trap_entry,
 * which resets sp and calls magia_trap_handler() with mcause, mepc and mtval.
 * Before, mtvec was left at the boot page, whose first 0x80 bytes are zero (an
 * illegal instruction): any trap looped there silently.
 *
 * The handler prints
 *
 *   [MAGIA trap] hart <n> mcause=0x<..> (<cause>) mepc=0x<..> mtval=0x<..>
 *
 * on the GVSoC stdout (PRINT_ADDR), then ends the hart as exit() does: it writes
 * the exit code to the test-end mailbox (TEST_END_ADDR + 2 * hartid, value
 * (code & 0x7ff) ^ 0x800) and sleeps. Exit codes:
 *
 *   MAGIA_EXIT_TRAP | (mcause & 0x1f) [| 0x20 for an interrupt]   0x700..0x73f
 *   MAGIA_EXIT_UBSAN (ubsan_minimal.c, unrecoverable check)        0x6ff
 *   MAGIA_EXIT_HOST_ADDR (omp/src/rv32_host_api.c, __host access
 *                         above 4 GiB: MAGIA has no address extension) 0x6fe
 *
 * printf() is not used: it is ~12 KB of the 32 KB instrram and the handler must
 * also work in tests that do not link it. This file must NOT be built with
 * -fsanitize=undefined.
 */

#include <stdint.h>

#include "addr_map/tile_addr_map.h"
#include "magia_trap.h"

/* Optimize for size: the 32 KB instrram is shared with the test code. */
#pragma GCC optimize("Os")

static inline uint32_t trap_hartid(void)
{
    uint32_t id;
    __asm__ volatile("csrr %0, mhartid" : "=r"(id));
    return id;
}

void magia_putc(char c)
{
    *(volatile uint8_t *)(PRINT_ADDR) = (uint8_t)c;
}

void magia_puts(const char *s)
{
    if (s == 0) {
        s = "(null)";
    }
    while (*s != '\0') {
        magia_putc(*s++);
    }
}

void magia_puthex(uint32_t v)
{
    int shift;

    magia_puts("0x");
    for (shift = 28; shift >= 0; shift -= 4) {
        magia_putc("0123456789abcdef"[(v >> shift) & 0xf]);
    }
}

void magia_putdec(uint32_t v)
{
    char buf[10];
    int n = 0;

    do {
        buf[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v != 0 && n < (int)sizeof(buf));
    while (n > 0) {
        magia_putc(buf[--n]);
    }
}

static const char *trap_cause_name(uint32_t mcause)
{
    if (mcause & 0x80000000u) {
        return "interrupt";
    }
    switch (mcause & 0x1f) {
    case 0:  return "instruction address misaligned";
    case 1:  return "instruction access fault";
    case 2:  return "illegal instruction";
    case 3:  return "breakpoint";
    case 4:  return "load address misaligned";
    case 5:  return "load access fault";
    case 6:  return "store address misaligned";
    case 7:  return "store access fault";
    case 11: return "ecall from M-mode";
    default: return "unknown exception";
    }
}

void magia_trap_handler(uint32_t mcause, uint32_t mepc, uint32_t mtval)
{
    uint32_t code = MAGIA_EXIT_TRAP | (mcause & 0x1f);

    if (mcause & 0x80000000u) {
        code |= 0x20;
    }

    magia_puts("[MAGIA trap] hart ");
    magia_putdec(trap_hartid());
    magia_puts(" mcause=");
    magia_puthex(mcause);
    magia_puts(" (");
    magia_puts(trap_cause_name(mcause));
    magia_puts(") mepc=");
    magia_puthex(mepc);
    magia_puts(" mtval=");
    magia_puthex(mtval);
    magia_puts(" -> exit code ");
    magia_puthex(code);
    magia_putc('\n');

    magia_exit_code(code);
}
