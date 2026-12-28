# Programming models: mglib, mgc, software barriers and NoC collectives

Besides the HAL and driver APIs (`hal/`, `drivers/`), tests can be written at two higher levels:

- **[mglib](../mglib/README.md)** is a C library on top of the HAL: asynchronous iDMA transfers
  (`mg_idma_*`, also row/column multicast) and RedMulE GEMM/MATMUL jobs (`mg_redmule_*`) tracked by
  software events (`mg_event_*`), with a WFE or polling wait mode. Hand-written examples are the
  `tests/magia/mesh/matmul/mm_*_mglib` tests.
- **[mgc](../mgc/README.md)** is a Python-syntax DSL and compiler that generates mglib C code from a
  description of the per-tile schedule: tile splits, L1 buffers, transfers, accelerator jobs and
  software pipelines. mgc is a submodule. The `.mgc` sources are in `kernels/mgc_kernels/<kernel>/`,
  together with the generated kernel; the tests that call them are in `tests/magia/mgc`, and build
  and run like any other test.

## mgc example

```sh
git submodule update --init mgc
python3 -m venv mgc/.venv && mgc/.venv/bin/pip install -r mgc/requirements.txt
mgc/.venv/bin/python mgc/mgcc.py kernels/mgc_kernels/mm_os/mm_os.mgc \
    --header tests/magia/mgc/mm_os_mgc/include/test.h \
    -o kernels/mgc_kernels/mm_os/src/mgc_mm_os.c --test tests/magia/mgc/mm_os_mgc/src/test.c
make build tiles=2 test=test_mm_os_mgc
make run tiles=2 test=test_mm_os_mgc platform=gvsoc
```

`mgc/scripts/mgc_sweep.py` runs the mgc tests over mesh and problem sizes on GVSoC and reports
cycles and accelerator utilization (see the [mgc README](../mgc/README.md#sweeps-scripts)).

## Software barriers

`targets/magia/include/utils/barrier_utils.h` provides barriers built with atomic operations
instead of the FractalSync hardware. They follow the same fractal tree and aggregates as
`fsync_sync_*`, and need a control core with atomics (`CV32E40PX` or `CV32E40X`). GVSoC does not
support them: its control core model has no atomics.

| Function | Synchronizes | FractalSync counterpart |
|---|---|---|
| `amo_barrier_global()` | every tile of the mesh | `fsync_sync_global()` |
| `amo_barrier_row()` | the tiles of the calling tile's row | `fsync_sync_row()` |
| `amo_barrier_column()` | the tiles of the calling tile's column | `fsync_sync_col()` |
| `amo_barrier_level(level)` | the calling tile's group at `level` of the horizontal tree | `fsync_sync_level(level, 0)` |
| `amo_barrier_diag()` | the tiles of the main diagonal | `fsync_sync_diag()` |
| `amo_barrier_sync_h(ids, n, bid)`, `amo_barrier_sync_v(ids, n, bid)` | the `n` tiles listed in `ids`, on the horizontal or vertical tree | `fsync_sync(ids, n, dir, bid)` |
| `amo_barrier_left()`, `amo_barrier_right()` | the calling tile and its left or right neighbour | `fsync_sync_left()`, `fsync_sync_right()` |
| `amo_barrier_up()`, `amo_barrier_down()` | the calling tile and its upper or lower neighbour | `fsync_sync_up()`, `fsync_sync_down()` |
| `amo_barrier_h(id, aggr)`, `amo_barrier_v(id, aggr)` | the levels set in `aggr` of the horizontal or vertical tree | `fsync(id, aggr)` |
| `get_gid_h(level, id)`, `get_gid_v(level, id)` | (group id of tile `id` at `level`) | `fsync_getgroup_level()` |

Differences from FractalSync:

- The barriers busy-wait until they are released: there is no event-unit or interrupt mode, so do
  not call `eu_fsync_wait()` after them.
- There are no dedicated neighbour links. Neighbours in different level-0 groups meet in the lowest
  tree group that holds both (tiles 1 and 2 meet at level 2), and `amo_barrier_sync_*` has no
  neighbour special case.
- `amo_barrier_level()` only uses the horizontal tree. For the vertical one, call
  `amo_barrier_v(id, 0xFFFFFFFF >> (31 - level))` with an odd id.
- The ring and plain-neighbour barriers (`fsync_hnbr()`, `fsync_hring()` and their vertical
  versions) have no counterpart.

`tile.h` includes the header with `CV32E40PX` and `CV32E40X`. The barriers order memory
(`fence rw, rw` on entry and exit), so data written before a barrier is visible to the other tiles
after it. Data written by iDMA or RedMulE is not covered: wait for their completion first.

The counters live in the top `AMO_BARRIER_SIZE` bytes (1 KiB) of each tile's L1, which `l1_alloc()`
never hands out. They are initialized by `amo_barrier_init()` (`targets/magia/src/amo_barrier.c`):
each tile zeroes its own counters, then the tiles synchronize through flags in L2, which hold their
initial value from the program image. This needs neither FractalSync nor atomics on L2. Who calls
it depends on the `amo_barrier` build option (see [Usage](usage.md#build-and-tests)):

- `amo_barrier=1` (default): with `CV32E40PX` and `CV32E40X`, `crt0` calls it on every tile before
  `main()`, so the barriers can be used from the first line of `main()`. Every tile then enters
  `main()` only after all the tiles have finished `crt0`, and every program pays a short start-up
  cost (zeroing 1 KiB of L1 per tile, plus the flag exchange), even without using the barriers. Do
  not call `amo_barrier_init()` again: it would zero the counters while other tiles may be using
  them.
- `amo_barrier=0`: `crt0` skips it, and a program that uses the barriers must call
  `amo_barrier_init()` itself, once, on every tile, before the first barrier.

`tests/magia/mesh/atomic/soft_barrier` checks a global, a row and a column barrier, each tile entering after
a different delay; it calls `amo_barrier_init()` itself when built with `amo_barrier=0`, so it runs
with both values.

Each counter is identified by the group's leader tile, the barrier id and the level; the horizontal
and vertical trees share them. A barrier must bring exactly two tiles to each counter it uses, so
two barriers that can reach the same counter must not run at the same time on different tiles. The
ids keep instances of the same function apart, and keep horizontal (even) and vertical (odd)
barriers apart where possible:

| Function | Barrier id |
|---|---|
| `amo_barrier_global()` | `MESH_Y_TILES` (1 on a 2x2 mesh) |
| `amo_barrier_row()`, `amo_barrier_left()`, `amo_barrier_right()` | `2 * (y % (MESH_Y_TILES / 2))` |
| `amo_barrier_column()`, `amo_barrier_up()`, `amo_barrier_down()` | `2 * (x % (MESH_X_TILES / 2)) + 1` |
| `amo_barrier_level(level)` | `level` |
| `amo_barrier_diag()` | 0 |
| `amo_barrier_sync_h()`, `amo_barrier_sync_v()` | `2 * bid`, `2 * bid + 1` |

Different functions can share an id: for example `amo_barrier_level(0)`, `amo_barrier_diag()` and
the row barrier of row 0 all use id 0. Do not run such barriers at the same time on disjoint groups
of tiles; barriers on overlapping groups are safe in any order.

Barrier ids must be lower than `AMO_BARRIER_IDS` (32), so `bid` must be lower than 16;
`amo_barrier_global()` uses id `MESH_Y_TILES`, so it does not fit a 32x32 mesh. On a 2x2 mesh,
`amo_barrier_global()` and `amo_barrier_column()` share id 1 and must not overlap.

## FlooNoC narrow collectives

The routers of the narrow NoC can replicate a write to a group of tiles, or merge the writes of a
group into one. `targets/magia/include/utils/collective_utils.h` (included by `tile.h`) wraps them
for a single 32-bit word. GVSoC does not model them (only the mask and opcode registers exist), so
they run on RTL only.

| Function | Group | What happens |
|---|---|---|
| `floo_narrow_mcast_row/column/mesh(word, addr)` | row, column or mesh | One tile writes `word`; every tile of the group receives it at the same L1 offset. |
| `floo_narrow_sync_row/column/mesh(word, addr)` | row, column or mesh | Every tile of the group writes to `addr`; the destination receives a single write once all of them have written, with bit 0 equal to the AND of their bit 0. |
| `floo_narrow_reduce_row/column(word, addr, op)` | row or column | Every tile of the group writes its operand to `addr`; the destination receives the reduction. |
| `floo_narrow_barrier_row/column/mesh(addr)` | row, column or mesh | Barrier: every tile of the group returns once all of them have called it. |

`addr` is a full L1 address (for example `get_l1_base(dst) + offset`). Its tile bits select the
destination and, with the mask, the group: the group is the destination's row, column or the whole
mesh. Every tile of a sync, reduction or barrier group must use the same `addr` (and `op`).

Each wrapper programs the tile's collective mask and opcode registers (`COLLECTIVE_MASK_OFFSET`,
`COLLECTIVE_OP_OFFSET`, also `floo_set_collective_mask()` and `floo_set_collective_op()`), then
stores the word to `COLLECTIVE_ADDR_OFFSET + addr`. Only stores to that `0xB...` window are
collectives, and they use the values left in the two registers, so nothing must change them in
between (for example an interrupt handler issuing other collectives).

Reductions:

- `op` is `INT_ADD`, `INT_MUL`, `INT_MINS`, `INT_MINU`, `INT_MAXS` or `INT_MAXU` (32-bit integers;
  `INT_MUL` keeps the low 32 bits). The `FP_*` opcodes exist but are disabled in the MAGIA RTL.
- There is no reduction over the whole mesh in one operation: reduce over the columns, then reduce
  the partial results over a row.
- The destination is not notified. It must know when the result has arrived, for example by
  setting the word to a value the result cannot take and polling it.

Stores are posted: a sender continues right after issuing one and does not know when the
destination has received it.

Barriers: the write response of a synchronization store reaches each sender only once every tile
of the group has stored. `floo_narrow_barrier_*()` issues a synchronization store and then a
`fence`, which waits for that response, so each tile is held until the whole group has arrived.
A `fence` before the store also makes it a memory barrier, like the AMO barriers: what a tile wrote
before the barrier is visible to the others after it (except data written by iDMA or RedMulE: wait
for their completion first). The core stalls in the `fence`; there is no event-unit mode.
The word at `addr` is overwritten by every barrier, so do not keep data there.

The tile holding the word affects the latency: the last tile to arrive is released after its store
has reached that tile and the response has come back, so the cost grows with the number of router
hops between them. A tile in the middle of the group (for a mesh barrier, a central tile such as
`GET_ID(MESH_Y_TILES / 2, MESH_X_TILES / 2)`; for a row or column barrier, its middle tile) keeps
the farthest tile closest, while a corner tile such as tile 0 is the slowest choice on meshes larger
than 2x2.

`tests/magia/mesh/noc/narrow_mcast`, `narrow_sync` and `narrow_reduce` test the three operations on
every group. `narrow_reduce` runs each integer opcode on a row, a column and the mesh (in two
steps), with a different operand on every tile, and checks the result against a software
reference. Between the steps they use the barriers of `mesh_sync.h` (see
[Mesh barriers](#mesh-barriers-mesh_synch)). `narrow_reduce_row` and `narrow_reduce_col` are
minimal checks of a single `INT_ADD` reduction over row 0 and over column 0.

`tests/magia/mesh/noc/narrow_barrier` checks the three barriers: in every round each tile writes the
round number into its L1, enters the barrier, and checks that every tile of its group has written
it, once with one tile of each group arriving late (each tile in turn) and then back to back. It
does not use FractalSync.

## Mesh barriers (mesh_sync.h)

The `fsync` build option, which includes FractalSync in the RTL model, is also passed to the
compiler as the macro `FSYNC` (see [Usage](usage.md#build-and-tests)).
`targets/magia/include/utils/mesh_sync.h` uses it to pick how its barriers are done, so that a
program written with them runs with both values. The tests use these barriers instead of calling
FractalSync directly, except the tests of a specific mechanism (`fsync_*`, `soft_barrier`,
`barrier_bench`, `narrow_barrier`).

| Function | `fsync=1` | `fsync=0` |
|---|---|---|
| `mesh_sync_global(mode)`, `mesh_sync_row(mode)`, `mesh_sync_col(mode)` | FractalSync | FlooNoC barrier (`floo_narrow_barrier_*()`) |
| `mesh_sync_left/right/up/down(mode)` | FractalSync | AMO barrier (`amo_barrier_*()`) |

- Include `utils/mesh_sync.h` (which is automatically included with tile.h) and call `mesh_sync_init()` once on every tile before the first
  barrier. It calls `fsync_init()` with `fsync=1`, and `amo_barrier_init()` with `fsync=0` and
  `amo_barrier=0` on a core with atomics.
- `mode` (`WFE` or `POLLING`) is the wait mode of `eu_fsync_wait()`, which follows the FractalSync
  barrier unless `STALLING=1`. The FlooNoC and AMO barriers busy-wait and ignore it.
- The FlooNoC barriers work with every control core and need no initialization. Their words are
  reserved in every tile's L1 at `L1_NOC_BARRIER_OFFSET`, right below the AMO counters, and
  `l1_alloc()` never hands them out. Each barrier uses the word of the group's middle tile (the
  central tile for the mesh barrier), the fastest choice.
- The neighbour barriers need a control core with atomics (`CV32E40PX` or `CV32E40X`) when
  `fsync=0`. On another core they print an error and end the program with exit code 1
  (`magia_exit()`, `crt0.S`).
- All of them order memory like the barriers above: what a tile wrote before the barrier is
  visible to the others after it, except data written by iDMA or RedMulE.

The mgc kernels (`kernels/mgc_kernels`) call FractalSync directly, so they still need `fsync=1` on
RTL.

On GVSoC, build with `fsync=1` (the default). GVSoC always models FractalSync, but neither
fallback: its control core has no atomics and its NoC does not model the collectives, so the
`fsync=0` barriers do not work there.
