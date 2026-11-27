// gs_world_to_camera -- stage 2 of the 3DGS preprocessing chain 
// (fused world-to-view / world-to-clip transform and near-plane flag) as a stream over
// the whole MAGIA v4 mesh, with the PULP cluster and Spatz of every tile working
// on the same chunk at once.
//
//   [vx vy vz hx hy hz hw] = [x y z 1] * M   M = [V^T | (P V)^T], 4 x 7, 7 rows
//   near = vz > 0.2  (uint32 0 / 1)                                      1 row
//
// Every tile runs its own stream on its own columns; tiles share no data, so
// there is no mesh barrier. Within a tile the CV32 starts Spatz (first
// GS_S2_SPATZ Gaussians of every chunk) and the PULP cluster (the rest) and
// waits for both completion events before the next chunk.

#include <stdint.h>

#include "tile.h"
#include "idma.h"
#include "eventunit.h"

#include "gs_s2_params.h"
#include "gs_s2_data.h"
#include "gs_s2_pulp_task_bin.h"
#include "gs_s2_spatz_task_bin.h"

#define WAIT_MODE   WFE
#define L2_ROW      (GS_N_TOTAL * 4)

__attribute__((section(".data.gs_s2_sink"), aligned(32)))
uint32_t gs_s2_sink_l2[GS_S2_NOUT][GS_N_TOTAL];

static inline uint32_t buf_in(uint32_t l1, uint32_t b)
{
    return l1 + GS_S2_L1_OFF_BUF + b * GS_S2_L1_BUF_SIZE;
}

static inline uint32_t buf_out(uint32_t l1, uint32_t b)
{
    return buf_in(l1, b) + GS_S2_NIN * 4 * GS_S2_CB;
}

static inline uint32_t src_col(uint32_t tid, uint32_t k)
{
    return (tid * 256 + k * GS_S2_CB) % (GS_N_TOTAL - GS_S2_CB);
}
// the start point of the column in L2

static void dma_in(uint32_t dst, uint32_t col)
{
    idma_memcpy_2d(0, (uint32_t)&gs_s2_in_l2[0][col], dst, GS_S2_CB * 4, L2_ROW, GS_S2_NIN);
    eu_idma_wait_a2o(WAIT_MODE);
}

static void dma_out(uint32_t src, uint32_t col)
{
    idma_memcpy_2d(1, (uint32_t)&gs_s2_sink_l2[0][col], src, GS_S2_CB * 4, L2_ROW, GS_S2_NOUT);
    eu_idma_wait_o2a(WAIT_MODE);
}


static void launch(volatile gs_s2_params_t *sp, volatile gs_s2_params_t *pp, uint32_t l1, uint32_t b)
{
    const uint32_t in  = buf_in(l1, b);
    const uint32_t out = buf_out(l1, b);

    sp->in  = in;
    sp->out = out;
    pp->in  = in  + GS_S2_SPATZ * 4;
    pp->out = out + GS_S2_SPATZ * 4;
    asm volatile("fence" ::: "memory");
#if GS_S2_SPATZ > 0
    spatz_run_task_with_params(GS_S2_SPATZ_TASK, (uint32_t)sp);
#endif
#if GS_S2_SPATZ < GS_S2_CB
    pulp_run_task_with_params(GS_S2_PULP_TASK, (uint32_t)pp);
#endif
}

static void wait_engines(void)
{
#if GS_S2_SPATZ > 0
    eu_spatz_wait(WAIT_MODE);
#endif
#if GS_S2_SPATZ < GS_S2_CB
    eu_pulp_wait(WAIT_MODE);
#endif
    asm volatile("fence" ::: "memory");
}

static void params_init(volatile gs_s2_params_t *p, uint32_t count)
{
    uint32_t i;
    p->count  = count;
    p->stride = GS_S2_CB;
    for (i = 0; i < 4 * GS_S2_NM; i++) {
        p->m[i] = gs_s2_cam_m[i];
    }
}

typedef struct {
    uint32_t cyc_total; // whole stream
    uint32_t cyc_dma;   // CV32 inside the overlapped dma_in / dma_out of the loop
    uint32_t cyc_wait;  // CV32 waiting for the engines after its DMAs
} stream_stats_t;

static void run_stream(volatile gs_s2_params_t *sp, volatile gs_s2_params_t *pp, uint32_t l1, uint32_t tid, uint32_t nt, stream_stats_t *st)
{
    const uint32_t nch = nt / GS_S2_CB;
    uint32_t t0, t1, k;

    st->cyc_dma  = 0;
    st->cyc_wait = 0;
    t0 = perf_get_cycles();
    dma_in(buf_in(l1,0),src_col(tid,0)); // chunk0 to buf0

    for (k = 0; k < nch; k++) {
        uint32_t b = k & 1;
        launch(sp, pp, l1, b);
        t1 = perf_get_cycles();
        if (k + 1 < nch) {
            dma_in(buf_in(l1, b^1), src_col(tid, k + 1));   // k+1: prefetch the next chunk
        }
        if (k > 0) {
            dma_out(buf_out(l1, b^1), src_col(tid, k - 1)); // k-1: write back the last chunk
        }
        st->cyc_dma += perf_get_cycles() - t1;
        t1 = perf_get_cycles();
        wait_engines();
        st->cyc_wait += perf_get_cycles() - t1; // compute task time counter
    }
    dma_out(buf_out(l1, (nch - 1) & 1), src_col(tid, nch - 1));
    st->cyc_total = perf_get_cycles() - t0; // whole task time counter including dma
}

// Check the last chunk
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
    const uint32_t nch = GS_S2_NT / GS_S2_CB;
    const uint32_t col = src_col(tid, nch - 1);
    const uint32_t *o = (const uint32_t *)buf_out(l1, (nch - 1) & 1);
    uint32_t r, i;

    for (r = 0; r < GS_S2_NOUT; r++) {
        const uint32_t *er = &gs_s2_exp_l2[r][col];
        const uint32_t *orow = o + r * GS_S2_CB;

        if ((GS_S2_ISINT >> r) & 1) {
            for (i = 0; i < GS_S2_CB; i++) {
                ck->nint++;
                ck->ibad += orow[i] != er[i];
            }
            continue;
        }

        for (i = 0; i < GS_S2_CB; i++) {
            const float g = u2f(orow[i]), e = u2f(er[i]);
            float d = g - e, ae = e < 0 ? -e : e, ne;
            uint32_t n9;

            if ((orow[i] & 0x7F800000) == 0x7F800000) {
                ck->bad++;
                continue;
            }
            d = d < 0 ? -d : d;
            ne = d / (ae + gs_s2_floor[r]);
            n9 = ne > 4.0f ? 0xFFFFFFFFu : (uint32_t)(ne * 1e9f);
            if (n9 > ck->nerr) {
                ck->nerr = n9;
            }
            ck->bad += ne > 1e-4f;
        }
    }
}

int main(void)
{
    const uint32_t tid = get_hartid();
    const uint32_t l1  = get_l1_base(tid);
    volatile gs_s2_params_t *sp = (volatile gs_s2_params_t *)(l1 + GS_S2_L1_OFF_SPATZ_P);
    volatile gs_s2_params_t *pp = (volatile gs_s2_params_t *)(l1 + GS_S2_L1_OFF_PULP_P);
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

    params_init(sp, GS_S2_SPATZ); // spatz
    params_init(pp, GS_S2_CB - GS_S2_SPATZ); // pulp

    if (tid == 0) {
        printf("[gs_view_clip_transform] NT=%u CB=%u Spatz=%u/%u, %u FLOP/G, %u+%u rows\n",
               GS_S2_NT, GS_S2_CB, GS_S2_SPATZ, GS_S2_CB, GS_S2_FLOP, GS_S2_NIN, GS_S2_NOUT);
    }

    run_stream(sp, pp, l1, tid, 2 * GS_S2_CB, &st); // to test the accurate results, we should avoid some like:
                                                    // startup delay. So only test two chunk
    run_stream(sp, pp, l1, tid, GS_S2_NT, &st);

    check_last_chunk(l1, tid, &ck);
    crash = (pulp_task_crashed() | spatz_get_exit_code());
    fail  = (ck.bad != 0 || ck.ibad != 0 || crash != 0);

    printf("[t%u] gs_s2 total=%u dma=%u wait=%u cpg_x100=%u bad=%u ibad=%u nerr_e9=%u crash=%u %s\n",
           tid, st.cyc_total, st.cyc_dma, st.cyc_wait, st.cyc_total * 100 / GS_S2_NT,
           ck.bad, ck.ibad, ck.nerr, crash, fail ? "FAIL" : "PASS");

    return fail ? 1 : 0;
}

