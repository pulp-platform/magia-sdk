/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * MAGIA control core trap handler and fatal exit (Chips-IT), see src/trap.c.
 */
#ifndef MAGIA_TRAP_H
#define MAGIA_TRAP_H

#include <stdint.h>

/* Exit codes written to the test-end mailbox ((code & 0x7ff) ^ 0x800). */
#define MAGIA_EXIT_TRAP   0x700u  /* | (mcause & 0x1f), | 0x20 for an interrupt */
#define MAGIA_EXIT_UBSAN  0x6ffu  /* unrecoverable UBSan check (ubsan_minimal.c) */
#define MAGIA_EXIT_HOST_ADDR 0x6feu /* __host access above 4 GiB (omp/src/rv32_host_api.c) */

/* Ends the calling hart as exit(code) does (crt0.S): test-end mailbox + sleep. */
void magia_exit_code(uint32_t code) __attribute__((noreturn));

/* Called by _magia_trap_entry (crt0.S); prints the trap and exits. */
void magia_trap_handler(uint32_t mcause, uint32_t mepc, uint32_t mtval)
    __attribute__((noreturn));

/* Raw output on the GVSoC stdout (PRINT_ADDR), without printf. */
void magia_putc(char c);
void magia_puts(const char *s);
void magia_puthex(uint32_t v);
void magia_putdec(uint32_t v);

#endif /* MAGIA_TRAP_H */
