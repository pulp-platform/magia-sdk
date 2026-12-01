// gs_view_clip_transform_fp16 -- stage 2 of the 3DGS preprocessing chain with
// fp16 operands, streamed over the whole MAGIA v4 mesh: RedMulE computes the
// view / clip transform as a tiled GEMM, Spatz and the PULP cluster the near
// flags (see include/gs_s2h_params.h).
//
// Every tile streams its own GS_S2H_NT Gaussians (no data shared, no barrier).
// Chunk k (buffer b = k & 1), tile j of GS_S2H_NTILE:
//     wait RedMulE (tile j)  ->  start RedMulE on tile j + 1
//     start Spatz + PULP: near flags of tile j
//     iDMA: tile j of chunk k + 1 in, tile j of chunk k - 1 out (other buffer)
//     wait Spatz + PULP
// so RedMulE, the flag engines and the iDMA overlap at tile granularity.
// The last chunk is checked in L1 on the CV32:
//   y      vs float math on the same fp16 operands, |err| / S <= 4e-3, with
//          S = sum_j |Wt_ij x_j| the scale of the dot product (about 8 fp16 ulp)
//   near   vs the fp16 view z it was computed from (exact)
// and compared, for information, with the fp32 pipeline of the earlier tests
// (deviation dev / S and near flags that flip).

#include <stdint.h>

#include "tile.h"
#include "idma.h"
#include "redmule.h"
#include "eventunit.h"

#include "gs_s2h_params.h"
#include "gs_s2h_data.h"
#include "gs_s2h_pulp_task_bin.h"
#include "gs_s2h_spatz_task_bin.h"

#define WAIT_MODE WFE
#define L2_ROW    (GS_N_TOTAL * 2)          // bytes between two fp16 SoA rows in L2

_Static_assert(sizeof(gs_s2h_params_t) <= GS_S2H_L1_OFF_PULP_P - GS_S2H_L1_OFF_SPATZ_P,
               "parameter block overlaps the next slot");

// L2 destination of the timed write-back. Never read: the 16 tiles write
// overlapping columns, so results are checked in L1.
__attribute__((section(".data.gs_s2h_sink"), aligned(32)))
uint16_t gs_s2h_sink_l2[GS_S2H_NOUT][GS_N_TOTAL];

static inline uint32_t buf(uint32_t l1, uint32_t b)
{
    return l1 + GS_S2H_L1_OFF_BUF + b * GS_S2H_L1_BUF_SIZE;
}

static inline uint32_t tile_in(uint32_t l1, uint32_t b, uint32_t j)
{
    return buf(l1, b) + j * GS_S2H_TILE_IN;
}

static inline uint32_t tile_out(uint32_t l1, uint32_t b, uint32_t j)
{
    return buf(l1, b) + GS_S2H_NTILE * GS_S2H_TILE_IN + j * GS_S2H_TILE_OUT;
}

// L2 column of chunk k of tile tid
static inline uint32_t src_col(uint32_t tid, uint32_t k)
{
    return (tid * 256u + k * GS_S2H_CB) % (GS_N_TOTAL - GS_S2H_CB);
}

static void dma_in_tile(uint32_t dst, uint32_t col)
{
    idma_memcpy_2d(0, (uint32_t)&gs_s2h_in_l2[0][col], dst, GS_S2H_KT * 2u, L2_ROW, GS_S2H_NIN);
    eu_idma_wait_a2o(WAIT_MODE);
}

static void dma_out_tile(uint32_t src, uint32_t col)
{
    idma_memcpy_2d(1, (uint32_t)&gs_s2h_sink_l2[0][col], src, GS_S2H_KT * 2u, L2_ROW, GS_S2H_NOUT);
    eu_idma_wait_o2a(WAIT_MODE);
}

static void redmule_tile(uint32_t l1, uint32_t b, uint32_t j)
{
    gs_s2h_redmule_matmul(l1 + GS_S2H_L1_OFF_WT, tile_in(l1, b, j), tile_out(l1, b, j),
                          GS_S2H_NY, 4, GS_S2H_KT);
}

// near flags of tile j: Spatz takes [0, SPATZ), PULP [SPATZ, KT)
static void flags_launch(volatile gs_s2h_params_t *sp, volatile gs_s2h_params_t *pp,
                         uint32_t l1, uint32_t b, uint32_t j)
{
    const uint32_t z = tile_out(l1, b, j) + 2u * 2u * GS_S2H_KT;     // row 2: view z
    const uint32_t f = tile_out(l1, b, j) + 8u * 2u * GS_S2H_KT;     // row 8: near

    sp->in  = z;
    sp->out = f;
    pp->in  = z + 2u * GS_S2H_SPATZ;
    pp->out = f + 2u * GS_S2H_SPATZ;
    asm volatile("fence" ::: "memory");
#if GS_S2H_SPATZ > 0
    spatz_run_task_with_params(GS_S2H_SPATZ_TASK, (uint32_t)sp);
#endif
#if GS_S2H_SPATZ < GS_S2H_KT
    pulp_run_task_with_params(GS_S2H_PULP_TASK, (uint32_t)pp);
#endif
}

static void flags_wait(void)
{
#if GS_S2H_SPATZ > 0
    eu_spatz_wait(WAIT_MODE);
#endif
#if GS_S2H_SPATZ < GS_S2H_KT
    eu_pulp_wait(WAIT_MODE);
#endif
    asm volatile("fence" ::: "memory");
}

// Wt into L1 once, and the constant row of ones of every IN tile of both buffers
static void l1_init(uint32_t l1)
{
    volatile uint16_t *wt = (volatile uint16_t *)(l1 + GS_S2H_L1_OFF_WT);
    uint32_t b, j, i;

    for (i = 0; i < 8 * 4; i++) {
        wt[i] = gs_s2h_wt[i / 4][i % 4];
    }
    for (b = 0; b < 2; b++) {
        for (j = 0; j < GS_S2H_NTILE; j++) {
            volatile uint16_t *one = (volatile uint16_t *)(tile_in(l1, b, j) + 3u * 2u * GS_S2H_KT);
            for (i = 0; i < GS_S2H_KT; i++) {
                one[i] = GS_S2H_ONE16;
            }
        }
    }
}

static void params_init(volatile gs_s2h_params_t *p, uint32_t count)
{
    p->count  = count;
    p->near16 = GS_S2H_NEAR16;
}

typedef struct {
    uint32_t total, dma, rm_wait, fl_wait;
} stream_stats_t;

static void run_stream(volatile gs_s2h_params_t *sp, volatile gs_s2h_params_t *pp,
                       uint32_t l1, uint32_t tid, uint32_t nt, stream_stats_t *st)
{
    const uint32_t nch = nt / GS_S2H_CB;
    uint32_t t0, t1, k, j;

    st->dma = st->rm_wait = st->fl_wait = 0;
    t0 = perf_get_cycles();
    for (j = 0; j < GS_S2H_NTILE; j++) {
        dma_in_tile(tile_in(l1, 0, j), src_col(tid, 0) + j * GS_S2H_KT);
    }
    for (k = 0; k < nch; k++) {
        const uint32_t b = k & 1u;

        redmule_tile(l1, b, 0);
        for (j = 0; j < GS_S2H_NTILE; j++) {
            t1 = perf_get_cycles();
            eu_redmule_wait(WAIT_MODE);
            st->rm_wait += perf_get_cycles() - t1;
            if (j + 1 < GS_S2H_NTILE) {
                redmule_tile(l1, b, j + 1);
            }
            flags_launch(sp, pp, l1, b, j);
            t1 = perf_get_cycles();
            if (k + 1 < nch) {
                dma_in_tile(tile_in(l1, b ^ 1u, j), src_col(tid, k + 1) + j * GS_S2H_KT);
            }
            if (k > 0) {
                dma_out_tile(tile_out(l1, b ^ 1u, j), src_col(tid, k - 1) + j * GS_S2H_KT);
            }
            st->dma += perf_get_cycles() - t1;
            t1 = perf_get_cycles();
            flags_wait();
            st->fl_wait += perf_get_cycles() - t1;
        }
    }
    for (j = 0; j < GS_S2H_NTILE; j++) {
        dma_out_tile(tile_out(l1, (nch - 1) & 1u, j), src_col(tid, nch - 1) + j * GS_S2H_KT);
    }
    st->total = perf_get_cycles() - t0;
}

/* ---------------- check of the last chunk ---------------- */
static inline float u2f(uint32_t u)
{
    union {
        uint32_t u;
        float f;
    } c;
    c.u = u;
    return c.f;
}

// fp16 bits -> float (normal, subnormal, zero; inf / NaN as large values)
static float h2f(uint16_t h)
{
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;

    if (e == 0) {
        v = (float)m * (1.0f / 16777216.0f);                 // m * 2^-24
        return s ? -v : v;
    }
    return u2f(s | ((e + 112u) << 23) | (m << 13));
}

static inline float fabs_(float x)
{
    return x < 0 ? -x : x;
}

typedef struct {
    uint32_t bad;       // y over the tolerance, wrong near flags
    uint32_t err_e6;    // worst |y - float(fp16 operands)| / S, x 1e6
    uint32_t dev_e6;    // worst |y - fp32 pipeline| / S, x 1e6
    uint32_t flips;     // near flags that differ from the fp32 pipeline
} check_t;

__attribute__((noinline)) static void check_last_chunk(uint32_t l1, uint32_t tid, check_t *ck)
{
    const uint32_t nch = GS_S2H_NT / GS_S2H_CB, b = (nch - 1) & 1u, col0 = src_col(tid, nch - 1);
    const volatile uint16_t *wt = (const volatile uint16_t *)(l1 + GS_S2H_L1_OFF_WT);
    float w[8][4];
    uint32_t i, r, c, j;

    for (i = 0; i < 8; i++) {
        for (c = 0; c < 4; c++) {
            w[i][c] = h2f(wt[i * 4 + c]);
        }
    }
    for (j = 0; j < GS_S2H_NTILE; j++) {
        const volatile uint16_t *x = (const volatile uint16_t *)tile_in(l1, b, j);
        const volatile uint16_t *y = (const volatile uint16_t *)tile_out(l1, b, j);
        for (i = 0; i < GS_S2H_KT; i++) {
            const uint32_t col = col0 + j * GS_S2H_KT + i;
            const float p[4] = {h2f(x[i]), h2f(x[GS_S2H_KT + i]), h2f(x[2 * GS_S2H_KT + i]), 1.0f};
            const int16_t z16 = (int16_t)y[2 * GS_S2H_KT + i];
            const uint32_t fl = y[8 * GS_S2H_KT + i];
            const uint32_t fl_ref = (z16 > (int16_t)GS_S2H_NEAR16) ? 1u : 0u;

            for (r = 0; r < GS_S2H_NY; r++) {
                float ref = 0.0f, s = 0.0f, got, e, d;
                for (c = 0; c < 4; c++) {
                    ref += w[r][c] * p[c];
                    s += fabs_(w[r][c] * p[c]);
                }
                got = h2f(y[r * GS_S2H_KT + i]);
                s = s > 1e-30f ? s : 1e-30f;
                e = fabs_(got - ref) / s;
                d = fabs_(got - u2f(gs_s2h_ref_l2[r][col])) / s;
                if (!(e <= 4e-3f)) {
                    ck->bad++;
                }
                e = e > 4.0f ? 4.0f : e;
                d = d > 4.0f ? 4.0f : d;
                if ((uint32_t)(e * 1e6f) > ck->err_e6) {
                    ck->err_e6 = (uint32_t)(e * 1e6f);
                }
                if ((uint32_t)(d * 1e6f) > ck->dev_e6) {
                    ck->dev_e6 = (uint32_t)(d * 1e6f);
                }
            }
            ck->bad += fl != fl_ref;
            ck->flips += fl != gs_s2h_near_l2[col];
        }
    }
}

int main(void)
{
    const uint32_t tid = get_hartid();
    const uint32_t l1  = get_l1_base(tid);
    volatile gs_s2h_params_t *sp = (volatile gs_s2h_params_t *)(l1 + GS_S2H_L1_OFF_SPATZ_P);
    volatile gs_s2h_params_t *pp = (volatile gs_s2h_params_t *)(l1 + GS_S2H_L1_OFF_PULP_P);
    stream_stats_t st;
    check_t ck = {0, 0, 0, 0};
    uint32_t crash, fail;

    perf_init();
    eu_init();
    idma_init();
    redmule_init();
    spatz_init(SPATZ_BINARY_START);
    pulp_init(PULP_BINARY_START);

    l1_init(l1);
    params_init(sp, GS_S2H_SPATZ);
    params_init(pp, GS_S2H_KT - GS_S2H_SPATZ);

    if (tid == 0) {
        printf("[gs_view_clip_transform_fp16] NT=%u CB=%u KT=%u Spatz=%u/%u, RedMulE 8x4xKT fp16, %u MAC/G\n",
               GS_S2H_NT, GS_S2H_CB, GS_S2H_KT, GS_S2H_SPATZ, GS_S2H_KT, GS_S2H_MAC);
    }

    run_stream(sp, pp, l1, tid, 2 * GS_S2H_CB, &st);   // warm-up: instruction caches
    run_stream(sp, pp, l1, tid, GS_S2H_NT, &st);

    check_last_chunk(l1, tid, &ck);
    crash = pulp_task_crashed() | spatz_get_exit_code();
    fail  = ck.bad != 0 || crash != 0;

    printf("[t%u] gs_s2h total=%u dma=%u rmw=%u flw=%u cpg_x100=%u bad=%u err_e6=%u dev_e6=%u flips=%u crash=%u %s\n",
           tid, st.total, st.dma, st.rm_wait, st.fl_wait, st.total * 100 / GS_S2H_NT,
           ck.bad, ck.err_e6, ck.dev_e6, ck.flips, crash, fail ? "FAIL" : "PASS");

    return fail ? 1 : 0;
}
