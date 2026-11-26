// gs_stage1_activation_stream -- stage 1 of the 3DGS preprocessing chain (activation of the raw 3DGS parameters)
// as a stream over the whole MAGIA v4 mesh, with the PULP cluster and Spatz of
// every tile working on the same chunk at once.
//
//   scale   = exp(raw_scale)                 3 rows
//   rot     = raw_rot / |raw_rot|            4 rows (w, x, y, z)
//   opacity = 1 / (1 + exp(-raw_opacity))    1 row
//

// Every tile runs its own stream on its own columns; tiles share no data, so
// there is no mesh barrier. Within a tile the CV32 starts Spatz (first
// GS_S1_SPATZ Gaussians of every chunk) and the PULP cluster (the rest) and
// waits for both completion events before the next chunk

#include <stdint.h>

#include "tile.h"
#include "idma.h"
#include "eventunit.h"

#include "gs_s1_params.h"
#include "gs_s1_data.h"
#include "gs_s1_pulp_task_bin.h"
#include "gs_s1_spatz_task_bin.h"

#define WAIT_MODE   WFE
#define L2_ROW      (GS_N_TOTAL * 4)        // bytes between two SoA rows in L2

__attribute__((section(".data.gs_s1_sink"), aligned(32)))
uint32_t gs_s1_sink_l2[GS_S1_NOUT][GS_N_TOTAL];

static inline uint32_t buf_in(uint32_t l1, uint32_t b)
{
    return l1 + GS_S1_L1_OFF_BUF + b * GS_S1_L1_BUF_SIZE;
}

static inline uint32_t buf_out(uint32_t l1, uint32_t b)
{
    return buf_in(l1, b) + GS_S1_NIN * 4 * GS_S1_CB;
}

static inline uint32_t src_col(uint32_t tid, uint32_t k)
{
    return (tid * 256u + k * GS_S1_CB) % (GS_N_TOTAL - GS_S1_CB);
}

static void dma_in(uint32_t dst, uint32_t col)
{
    idma_memcpy_2d(0, (uint32_t)&gs_s1_in_l2[0][col], dst, GS_S1_CB * 4u, L2_ROW, GS_S1_NIN);
    eu_idma_wait_a2o(WAIT_MODE);
}

static void dma_out(uint32_t src, uint32_t col)
{
    idma_memcpy_2d(1, (uint32_t)&gs_s1_sink_l2[0][col], src, GS_S1_CB * 4u, L2_ROW, GS_S1_NOUT);
    eu_idma_wait_o2a(WAIT_MODE);
}

/* Point both parameter blocks at buffer b and start both engines. The constant
 * part of the blocks was written once by params_init(). */
static void launch(volatile gs_s1_params_t *sp, volatile gs_s1_params_t *pp, uint32_t l1, uint32_t b)
{
    const uint32_t in = buf_in(l1, b), out = buf_out(l1, b);

    sp->in  = in;
    sp->out = out;
    pp->in  = in + GS_S1_SPATZ * 4u;
    pp->out = out + GS_S1_SPATZ * 4u;
    asm volatile("fence" ::: "memory");
#if GS_S1_SPATZ > 0
    spatz_run_task_with_params(GS_S1_SPATZ_TASK, (uint32_t)sp);
#endif
#if GS_S1_SPATZ < GS_S1_CB
    pulp_run_task_with_params(GS_S1_PULP_TASK, (uint32_t)pp);
#endif
}

static void wait_engines(void)
{
#if GS_S1_SPATZ > 0
    eu_spatz_wait(WAIT_MODE);
#endif
#if GS_S1_SPATZ < GS_S1_CB
    eu_pulp_wait(WAIT_MODE);
#endif
    asm volatile("fence" ::: "memory");
}

static void params_init(volatile gs_s1_params_t *p, uint32_t count)
{
    p->count  = count;
    p->stride = GS_S1_CB;
}

typedef struct {
    uint32_t cyc_total; // whole stream
    uint32_t cyc_dma;   // CV32 inside dma_in / dma_out
    uint32_t cyc_wait;  // CV32 waiting for the engines after its DMAs
} stream_stats_t;

static void run_stream(volatile gs_s1_params_t *sp, volatile gs_s1_params_t *pp, uint32_t l1, uint32_t tid, uint32_t nt, stream_stats_t *st)
{
    const uint32_t nch = nt / GS_S1_CB;
    uint32_t t0, t1, k;

    st->cyc_dma = 0;
    st->cyc_wait = 0;
    t0 = perf_get_cycles();
    dma_in(buf_in(l1, 0), src_col(tid, 0));
    for (k = 0; k < nch; k++) {
        const uint32_t b = k & 1u;
        launch(sp, pp, l1, b);
        t1 = perf_get_cycles();
        if (k + 1 < nch) {
            dma_in(buf_in(l1, b ^ 1u), src_col(tid, k + 1));
        }
        if (k > 0) {
            dma_out(buf_out(l1, b ^ 1u), src_col(tid, k - 1));
        }
        st->cyc_dma += perf_get_cycles() - t1;
        t1 = perf_get_cycles();
        wait_engines();
        st->cyc_wait += perf_get_cycles() - t1;
    }
    dma_out(buf_out(l1, (nch - 1) & 1u), src_col(tid, nch - 1));
    st->cyc_total = perf_get_cycles() - t0;
}

// Check of the last chunk
typedef struct {
    uint32_t bad;   // float elements over the tolerance (or NaN / inf)
    uint32_t ibad;  // integer elements that differ
    uint32_t nint;  // integer elements checked
    uint32_t nerr;  // worst relative error * 1e9
} check_t;

static inline float u2f(uint32_t u)
{
    union {
        uint32_t u;
        float f;
    } c;
    c.u = u;
    return c.f;
}

__attribute__((noinline)) static void check_last_chunk(uint32_t l1, uint32_t tid, check_t *ck)
{
    const uint32_t nch = GS_S1_NT / GS_S1_CB;
    const uint32_t col = src_col(tid, nch - 1);
    const uint32_t *o = (const uint32_t *)buf_out(l1, (nch - 1) & 1);
    uint32_t r, i;

    for (r = 0; r < GS_S1_NOUT; r++) {
        const uint32_t *er = &gs_s1_exp_l2[r][col];
        const uint32_t *orow = o + r * GS_S1_CB;

        if ((GS_S1_ISINT >> r) & 1) {
            for (i = 0; i < GS_S1_CB; i++) {
                ck->nint++;
                ck->ibad += orow[i] != er[i];
            }
            continue;
        }
        for (i = 0; i < GS_S1_CB; i++) {
            const float g = u2f(orow[i]), e = u2f(er[i]);
            float d = g - e, ae = e < 0 ? -e : e, ne;
            uint32_t n9;

            if ((orow[i] & 0x7F800000) == 0x7F800000) {
                ck->bad++;
                continue;
            }
            d = d < 0 ? -d : d;
            ne = d / (ae + gs_s1_floor[r]);
            n9 = ne > 4.0f ? 0xFFFFFFFFu : (uint32_t)(ne * 1e9f);
            if (n9 > ck->nerr) {
                ck->nerr = n9;
            }
            ck->bad += ne > 1e-5f;
        }
    }
}




int main(void)
{
    const uint32_t tid = get_hartid();
    const uint32_t l1  = get_l1_base(tid);
    volatile gs_s1_params_t *sp = (volatile gs_s1_params_t *)(l1 + GS_S1_L1_OFF_SPATZ_P);
    volatile gs_s1_params_t *pp = (volatile gs_s1_params_t *)(l1 + GS_S1_L1_OFF_PULP_P);
    stream_stats_t st;
    check_t ck = {0, 0, 0, 0};
    uint32_t fail, crash;

    perf_init();
    eu_init();
    idma_init();
    eu_idma_init(0);
    eu_spatz_init(0);
    eu_pulp_init(0);
    spatz_init(SPATZ_BINARY_START);
    pulp_init(PULP_BINARY_START);

    params_init(sp, GS_S1_SPATZ);
    params_init(pp, GS_S1_CB - GS_S1_SPATZ);

    if (tid == 0) {
        printf("[gs_stage1_activation_stream] NT=%u CB=%u Spatz=%u/%u, %u FLOP/G, %u+%u rows\n",
               GS_S1_NT, GS_S1_CB, GS_S1_SPATZ, GS_S1_CB, GS_S1_FLOP, GS_S1_NIN, GS_S1_NOUT);
    }

    run_stream(sp, pp, l1, tid, 2 * GS_S1_CB, &st);   // this part is to warm cache
    run_stream(sp, pp, l1, tid, GS_S1_NT, &st);

    check_last_chunk(l1, tid, &ck);
    crash = pulp_task_crashed() | spatz_get_exit_code();
    fail  = ck.bad != 0 || ck.ibad * 200 > ck.nint || crash != 0;

    printf("[t%u] gs_s1 total=%u dma=%u wait=%u cpg_x100=%u bad=%u ibad=%u nerr_e9=%u crash=%u %s\n",
           tid, st.cyc_total, st.cyc_dma, st.cyc_wait, st.cyc_total * 100 / GS_S1_NT,
           ck.bad, ck.ibad, ck.nerr, crash, fail ? "FAIL" : "PASS");

    return fail ? 1 : 0;
}

