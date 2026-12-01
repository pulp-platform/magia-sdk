// kernels_omp_parallel_sumvec.c - like kernels_omp_sumvec.c, but the body of
// the target region uses "#pragma omp parallel" + "#pragma omp for" so that
// the work is split across ALL the tiles of the MAGIA mesh.
// ===========================================================================
//
// Requires the multi-tile device runtime of PR #77 (omptarget_magia.c +
// kmp_magia.c): __kmpc_fork_call, __kmpc_for_static_init_4,
// __kmpc_for_static_fini, __kmpc_barrier, omp_get_thread_num/num_threads.
// It does NOT link with the current single-tile runtime (no __kmpc_*).
//
// Execution on the device (N = NUM_HARTS tiles):
//   - tile 0 runs the target region on the L2 stack (omp_call_on_stack), so
//     C[] and partial[] live in L2 and their addresses are valid on every tile;
//   - "omp parallel" -> __kmpc_fork_call: tile 0 publishes microtask + &A, &B,
//     &C, &partial in kmp_fork (L2), FORK barrier, every tile runs the
//     microtask with tid = hartid, JOIN barrier;
//   - "omp for" (static) -> __kmpc_for_static_init_4: tile t gets a contiguous
//     chunk of [0, N); implicit barrier at the end of the loop.
//
// No "reduction(+:sum)": it would need __kmpc_reduce/__kmpc_end_reduce and
// __kmpc_critical, not implemented in kmp_magia.c. Each tile writes its
// partial sum in partial[tid], tile 0 adds them after the join.

#ifdef __HERO_DEV
#include <stdint.h>
#include "hero_64_magia.h"
#else
typedef unsigned int uint32_t;
#endif

#include <omp.h>     // omp_get_thread_num / omp_get_num_threads (kmp_magia.c)

// Device prints: the SDK printf is static, kmp_magia.c exports omp_magia_printf.
// The host part of this file is discarded, so DEV_PRINTF is a no-op there.
// __device: without it the HERO clang treats fmt as a 64-bit host pointer
// (addrspace 1) and passes it in two registers, shifting every argument by one.
#ifdef __HERO_DEV
int omp_magia_printf(__device const char *fmt, ...);
#define DEV_PRINTF(...) omp_magia_printf(__VA_ARGS__)
#else
#define DEV_PRINTF(...) ((void)0)
#endif

#define N 128
#define MAX_TILES 16   // 4x4 mesh; partial[] has one slot per tile

#pragma omp begin declare target device_type(host)
int regions(void)   // host function
{
    int A[N];   /* input */
    int B[N];   /* input */
    int result = 0;

    /* A[i] = i, B[i] = 10 * i  ->  sum(A+B) = 11 * N*(N-1)/2 = 89408 */
    for (int i = 0; i < N; i++) {
        A[i] = i;
        B[i] = 10 * i;
    }

#pragma omp target device(1) map(to: A, B) map(from: result)
    {
        // Locals of the target region: on the L2 stack of tile 0, shared
        // with the other tiles through the microtask arguments.
        int C[N];
        int partial[MAX_TILES];
        int sum = 0;

        for (int t = 0; t < MAX_TILES; t++)
            partial[t] = 0;

        // &partial is an L2 address if the target region runs on the L2 stack
        DEV_PRINTF("[tile %d] target region start, &partial = 0x%08x\n",
                   omp_get_thread_num(), (unsigned)(unsigned long)partial);

#pragma omp parallel
        {
            int tid = omp_get_thread_num();   // = hartid = tile id
            int nth = omp_get_num_threads();
            int s = 0;                        // private: on the stack of each tile
            int lo = -1, hi = -1;             // iterations run by this tile

#pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                C[i] = A[i] + B[i];
                s += C[i];
                if (lo < 0)
                    lo = i;
                hi = i;
            }
            // implicit barrier of "omp for" (__kmpc_barrier)

            if (tid < MAX_TILES)
                partial[tid] = s;             // one slot per tile: no race

            // Ordered prints: the characters of different tiles would
            // interleave on the output, so tile t prints in round t. Every
            // tile runs the same number of barriers (nth).
            for (int t = 0; t < nth; t++) {
                if (t == tid)
                    DEV_PRINTF("[tile %d/%d] i = [%d..%d], partial = %d\n",
                               tid, nth, lo, hi, s);
#pragma omp barrier
            }
        }
        // JOIN barrier: every partial[] is written (fence before the barrier)

        for (int t = 0; t < MAX_TILES; t++)
            sum += partial[t];
        result = sum;

        DEV_PRINTF("[tile %d] target region end, sum = %d (expected 89408)\n",
                   omp_get_thread_num(), sum);
    }

    return result;
}
#pragma omp end declare target
