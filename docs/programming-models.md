# Programming models: mglib and mgc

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
