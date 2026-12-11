# Programming models: mglib, mgc and software barriers

Besides the HAL and driver APIs (`hal/`, `drivers/`), tests can be written at two higher levels:

- **[mglib](../mglib/README.md)** is a C library on top of the HAL: asynchronous iDMA transfers
  (`mg_idma_*`, also row/column multicast) and RedMulE GEMM/MATMUL jobs (`mg_redmule_*`) tracked by
  software events (`mg_event_*`), with a WFE or polling wait mode. Hand-written examples are the
  `tests/magia/mesh/mm_*_mglib` tests.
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
`fsync_sync_*`, and need a control core with atomics (`CV32E40PX` or `CV32E40X`):

| Function | Synchronizes | FractalSync counterpart |
|---|---|---|
| `amo_barrier_global()` | every tile of the mesh | `fsync_sync_global()` |
| `amo_barrier_row()` | the tiles of the calling tile's row | `fsync_sync_row()` |
| `amo_barrier_column()` | the tiles of the calling tile's column | `fsync_sync_col()` |
| `amo_barrier_h(id, aggr)`, `amo_barrier_v(id, aggr)` | the levels set in `aggr` of the horizontal or vertical tree | `fsync_sync_level()` |

The header is not included by `tile.h`: include `utils/barrier_utils.h`. The barriers order memory
(`fence rw, rw` on entry and exit), so data written before a barrier is visible to the other tiles
after it. Data written by iDMA or RedMulE is not covered: wait for their completion first.

The counters live in the top `AMO_BARRIER_SIZE` bytes (1 KiB) of each tile's L1, which `l1_alloc()`
never hands out. The runtime does not initialize them: before the first barrier, every tile zeroes
its own counters, executes `fence rw, rw`, and synchronizes once with `fsync_sync_global()`.
`tests/magia/mesh/soft_barrier` does this, then checks global, row and column barriers back to
back.

Barrier ids must be lower than `AMO_BARRIER_IDS` (32); `amo_barrier_global()` uses id
`MESH_Y_TILES`, so it does not fit a 32x32 mesh. On a 2x2 mesh, `amo_barrier_global()` and
`amo_barrier_column()` share id 1 and must not overlap.
