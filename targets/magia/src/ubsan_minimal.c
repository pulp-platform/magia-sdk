/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal UBSan runtime for the MAGIA control cores (Chips-IT).
 *
 * The MAGIA toolchains (CORE-V GCC, HERO clang) have no UBSan runtime and the
 * build is -nostdlib. Code built with -fsanitize=undefined (make build
 * ubsan=1: omptarget, the OpenMP test host code and, through the HERO clang,
 * the device kernels) calls the __ubsan_handle_* functions below when a check
 * fails. Both compilers use the compiler-rt ABI: a pointer to data that starts
 * with the source location, plus value handles. Each handler prints on the GVSoC
 * stdout (without printf, see trap.c):
 *
 *   UBSan: <check> at <file>:<line>:<column> (hart <n>)
 *
 * and returns (recover mode), except for the checks after which execution
 * cannot continue (__builtin_unreachable, missing return) and the *_abort
 * variants (-fno-sanitize-recover), which end the hart with exit code
 * MAGIA_EXIT_UBSAN (magia_trap.h).
 *
 * As in compiler-rt, a location is reported once: its column is set to ~0 after
 * the first report. rv32imc has no atomics: two harts hitting the same location
 * at the same time may both print it.
 *
 * With --gc-sections these functions cost nothing in a build without UBSan.
 * This file must NOT be built with -fsanitize=undefined.
 */

#include <stdint.h>

#include "magia_trap.h"

/* Optimize for size: the 32 KB instrram is shared with the test code. */
#pragma GCC optimize("Os")

struct ubsanmin_source_location {
    const char *file;
    uint32_t line;
    uint32_t column;
};

static uint32_t ubsanmin_reports;

/* Number of UBSan reports printed so far by this core. */
uint32_t ubsanmin_report_count(void);
uint32_t ubsanmin_report_count(void)
{
    return ubsanmin_reports;
}

static void ubsanmin_report(const char *check, struct ubsanmin_source_location *loc)
{
    uint32_t hart;

    if (loc != 0) {
        uint32_t column = *(volatile uint32_t *)&loc->column;

        if (column == UINT32_MAX) {
            return;
        }
        *(volatile uint32_t *)&loc->column = UINT32_MAX;

        __asm__ volatile("csrr %0, mhartid" : "=r"(hart));
        magia_puts("UBSan: ");
        magia_puts(check);
        magia_puts(" at ");
        magia_puts(loc->file != 0 ? loc->file : "<unknown>");
        magia_putc(':');
        magia_putdec(loc->line);
        magia_putc(':');
        magia_putdec(column);
    } else {
        __asm__ volatile("csrr %0, mhartid" : "=r"(hart));
        magia_puts("UBSan: ");
        magia_puts(check);
        magia_puts(" at <unknown location>");
    }
    magia_puts(" (hart ");
    magia_putdec(hart);
    magia_puts(")\n");
    ubsanmin_reports++;
}

static void ubsanmin_abort(void) __attribute__((noreturn));
static void ubsanmin_abort(void)
{
    magia_puts("UBSan: unrecoverable error, exit code ");
    magia_puthex(MAGIA_EXIT_UBSAN);
    magia_putc('\n');
    magia_exit_code(MAGIA_EXIT_UBSAN);
}

/*
 * The real prototypes have 1 to 3 arguments (data pointer + value handles).
 * Extra arguments in the definition are ignored: on RISC-V they are plain
 * integer registers.
 */
#define UBSANMIN_HANDLER(name, check)                                         \
    void __ubsan_handle_##name(void *data, void *a, void *b);                 \
    void __ubsan_handle_##name(void *data, void *a, void *b)                  \
    {                                                                         \
        (void)a; (void)b;                                                     \
        ubsanmin_report(check, data);                                         \
    }                                                                         \
    void __ubsan_handle_##name##_abort(void *data, void *a, void *b)          \
        __attribute__((noreturn));                                            \
    void __ubsan_handle_##name##_abort(void *data, void *a, void *b)          \
    {                                                                         \
        (void)a; (void)b;                                                     \
        ubsanmin_report(check, data);                                         \
        ubsanmin_abort();                                                     \
    }

/* Location in the second argument (the data holds the attribute location). */
#define UBSANMIN_HANDLER_LOC_ARG(name, check)                                 \
    void __ubsan_handle_##name(void *data, void *loc);                        \
    void __ubsan_handle_##name(void *data, void *loc)                         \
    {                                                                         \
        (void)data;                                                           \
        ubsanmin_report(check, loc);                                          \
    }                                                                         \
    void __ubsan_handle_##name##_abort(void *data, void *loc)                 \
        __attribute__((noreturn));                                            \
    void __ubsan_handle_##name##_abort(void *data, void *loc)                 \
    {                                                                         \
        (void)data;                                                           \
        ubsanmin_report(check, loc);                                          \
        ubsanmin_abort();                                                     \
    }

/* Checks after which execution cannot continue. */
#define UBSANMIN_HANDLER_NORETURN(name, check)                                \
    void __ubsan_handle_##name(void *data) __attribute__((noreturn));         \
    void __ubsan_handle_##name(void *data)                                    \
    {                                                                         \
        ubsanmin_report(check, data);                                         \
        ubsanmin_abort();                                                     \
    }

UBSANMIN_HANDLER(type_mismatch_v1, "type mismatch (null pointer, misaligned "
                                   "access or insufficient object size)")
UBSANMIN_HANDLER(type_mismatch, "type mismatch")
UBSANMIN_HANDLER(alignment_assumption, "alignment assumption violated")
UBSANMIN_HANDLER(add_overflow, "signed integer overflow in addition")
UBSANMIN_HANDLER(sub_overflow, "signed integer overflow in subtraction")
UBSANMIN_HANDLER(mul_overflow, "signed integer overflow in multiplication")
UBSANMIN_HANDLER(negate_overflow, "signed integer overflow in negation")
UBSANMIN_HANDLER(divrem_overflow, "division by zero or overflow in / or %")
UBSANMIN_HANDLER(shift_out_of_bounds, "shift out of bounds (exponent too large "
                                      "or negative, or shift of a negative value)")
UBSANMIN_HANDLER(out_of_bounds, "array index out of bounds")
UBSANMIN_HANDLER(vla_bound_not_positive, "variable length array bound not positive")
UBSANMIN_HANDLER(float_cast_overflow, "float to integer conversion overflow")
UBSANMIN_HANDLER(load_invalid_value, "load of an invalid value (bool or enum)")
UBSANMIN_HANDLER(implicit_conversion, "implicit conversion changed the value")
UBSANMIN_HANDLER(invalid_builtin, "invalid argument to a builtin (e.g. clz/ctz of 0)")
UBSANMIN_HANDLER(function_type_mismatch, "call through a function pointer of "
                                         "the wrong type")
UBSANMIN_HANDLER(nonnull_arg, "null pointer passed to a nonnull argument")
UBSANMIN_HANDLER(nullability_arg, "null pointer passed to a nonnull argument")
UBSANMIN_HANDLER(pointer_overflow, "pointer arithmetic overflow")
UBSANMIN_HANDLER_LOC_ARG(nonnull_return_v1, "null pointer returned from a "
                                            "returns_nonnull function")
UBSANMIN_HANDLER_LOC_ARG(nullability_return_v1, "null pointer returned from a "
                                                "returns_nonnull function")
UBSANMIN_HANDLER_NORETURN(builtin_unreachable, "__builtin_unreachable() reached")
UBSANMIN_HANDLER_NORETURN(missing_return, "end of a value-returning function "
                                          "reached without return")
