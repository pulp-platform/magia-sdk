// gs_covariance3D -- stage 4 of the 3DGS preprocessing chain (3D covariance
// cov3D = R diag(s)^2 R^T of every Gaussian) as a stream over the whole MAGIA v4
// mesh, with the PULP cluster and Spatz of every tile working on the same chunk
// at once.
//
// Every tile runs its own stream on its own columns; tiles share no data, so
// there is no mesh barrier. Within a tile the CV32 starts Spatz (first
// GS_S4_SPATZ Gaussians of every chunk) and the PULP cluster (the rest) and
// waits for both completion events before the next chunk.

#include <stdint.h>

#include "tile.h"
#include "idma.h"
#include "eventunit.h"

#include "gs_s4_params.h"
#include "gs_s4_data.h"
#include "gs_s4_pulp_task_bin.h"
#include "gs_s4_spatz_task_bin.h"

#define WAIT_MODE   WFE
#define L2_ROW      (GS_N_TOTAL * 4)

__attribute__((section(".data.gs_s4_sink"), aligned(32)))
uint32_t gs_s4_sink_l2[GS_S4_NOUT][GS_N_TOTAL];

static inline uint32_t buf_in(uint32_t l1, uint32_t b)
{
    return l1 + GS_S4_L1_OFF_BUF + b * GS_S4_L1_BUF_SIZE;
}

static inline uint32_t buf_out(uint32_t l1, uint32_t b)
{
    return buf_in(l1, b) + GS_S4_NIN * 4 * GS_S4_CB;
}

static inline uint32_t src_col(uint32_t tid, uint32_t k)
{
    return (tid * 256u + k * GS_S4_CB) % (GS_N_TOTAL - GS_S4_CB);
}

static void dma_in(uint32_t dst, uint32_t col)
{
    idma_memcpy_2d(0, (uint32_t)&gs_s4_in_l2[0][col], dst, GS_S4_CB * 4u, L2_ROW, GS_S4_NIN);
    eu_idma_wait_a2o(WAIT_MODE);
}

static void dma_out(uint32_t src, uint32_t col)
{
    idma_memcpy_2d(1, (uint32_t)&gs_s4_sink_l2[0][col], src, GS_S4_CB * 4u, L2_ROW, GS_S4_NOUT);
    eu_idma_wait_o2a(WAIT_MODE);
}

static void launch(volatile gs_s4_params_t *sp, volatile gs_s4_params_t *pp, uint32_t l1, uint32_t b)
{
    const uint32_t in = buf_in(l1, b), out = buf_out(l1, b);

    sp->in  = in;
    sp->out = out;
    pp->in  = in  + GS_S4_SPATZ * 4;
    pp->out = out + GS_S4_SPATZ * 4;
    asm volatile("fence" ::: "memory");
#if GS_S4_SPATZ > 0
    spatz_run_task_with_params(GS_S4_SPATZ_TASK, (uint32_t)sp);
#endif
#if GS_S4_SPATZ < GS_S4_CB
    pulp_run_task_with_params(GS_S4_PULP_TASK, (uint32_t)pp);
#endif
}

static void wait_engines(void)
{
#if GS_S4_SPATZ > 0
    eu_spatz_wait(WAIT_MODE);
#endif
#if GS_S4_SPATZ < GS_S4_CB
    eu_pulp_wait(WAIT_MODE);
#endif
    asm volatile("fence" ::: "memory");
}

static void params_init(volatile gs_s4_params_t *p, uint32_t count)
{
    p->count  = count;
    p->stride = GS_S4_CB;
}

typedef struct {
    uint32_t cyc_total;
    uint32_t cyc_dma;
    uint32_t cyc_wait;
} stream_stats_t;



static void run_stream(volatile gs_s4_params_t *sp, volatile gs_s4_params_t *pp, uint32_t l1, uint32_t tid, uint32_t nt, stream_stats_t *st)
{
    const uint32_t nch = nt / GS_S4_CB;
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
    dma_out(buf_out(l1, (nch - 1) & 1), src_col(tid, nch - 1));
    st->cyc_total = perf_get_cycles() - t0;
}

typedef struct {
    uint32_t bad;
    uint32_t nerr;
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
    const uint32_t nch = GS_S4_NT / GS_S4_CB;
    const uint32_t col = src_col(tid, nch - 1);
    const uint32_t *o = (const uint32_t *)buf_out(l1, (nch - 1) & 1);
    uint32_t i,j;

    for (i = 0; i < GS_S4_CB; i++) {
        float dmax = u2f(gs_s4_exp_l2[0][col + i]), e3 = u2f(gs_s4_exp_l2[3][col + i]), e5 = u2f(gs_s4_exp_l2[5][col + i]);
        dmax = e3 > dmax ? e3 : dmax;
        dmax = e5 > dmax ? e5 : dmax;
        for (j = 0; j < GS_S4_NOUT; j++) {
            const uint32_t gb = o[j * GS_S4_CB + i];
            float d = u2f(gb) - u2f(gs_s4_exp_l2[j][col + i]), ne;
            uint32_t n9;

            if ((gb & 0x7F800000) == 0x7F800000) {
                ck->bad++;
                continue;
            }
            d  = d < 0 ? -d : d;
            ne = d / dmax;
            n9 = ne > 4.0f ? 0xFFFFFFFFu : (uint32_t)(ne * 1e9f);
            if (n9 > ck->nerr) {
                ck->nerr = n9;
            }
            ck->bad += ne > 2e-6f;
        }
    }
}

int main(void)
{
    const uint32_t tid = get_hartid();
    const uint32_t l1  = get_l1_base(tid);
    volatile gs_s4_params_t *sp = (volatile gs_s4_params_t *)(l1 + GS_S4_L1_OFF_SPATZ_P);
    volatile gs_s4_params_t *pp = (volatile gs_s4_params_t *)(l1 + GS_S4_L1_OFF_PULP_P);
    stream_stats_t st;
    check_t ck = {0, 0};
    uint32_t fail, crash;

    perf_init();
    eu_init();
    idma_init();
    spatz_init(SPATZ_BINARY_START);
    pulp_init(PULP_BINARY_START);

    params_init(sp, GS_S4_SPATZ);
    params_init(pp, GS_S4_CB - GS_S4_SPATZ);

    if (tid == 0) {
        printf("[gs_covariance3D] NT=%u CB=%u Spatz=%u/%u, %u FLOP/G, %u+%u rows\n",
               GS_S4_NT, GS_S4_CB, GS_S4_SPATZ, GS_S4_CB, GS_S4_FLOP, GS_S4_NIN, GS_S4_NOUT);
    }

    run_stream(sp, pp, l1, tid, 2 * GS_S4_CB, &st);
    run_stream(sp, pp, l1, tid, GS_S4_NT, &st);

    check_last_chunk(l1, tid, &ck);
    crash = pulp_task_crashed() | spatz_get_exit_code();
    fail  = ck.bad != 0 || crash != 0;

    printf("[t%u] gs_s4 total=%u dma=%u wait=%u cpg_x100=%u bad=%u nerr_e9=%u crash=%u %s\n",
           tid, st.cyc_total, st.cyc_dma, st.cyc_wait, st.cyc_total * 100 / GS_S4_NT,
           ck.bad, ck.nerr, crash, fail ? "FAIL" : "PASS");

    return fail ? 1 : 0;
}

