# Profiling

## Cycle counters

To count cycles in your code, initialize the performance counters once with `perf_init()`, then read
them with `perf_get_cycles()`:

```c
perf_init();

int start = perf_get_cycles();
// code to profile
int end = perf_get_cycles();

printf("Cycles: %d\n", end - start);
```

On RTL you can also mark a region with the sentinel utilities, `sentinel_start()` and `sentinel_end()`.

The `profile_cmp`, `profile_cmi`, `profile_cmo` and `profile_snc` options enable the profiling
utilities for compute, input communication, output communication and synchronization (see
[Usage](usage.md#gvsoc-and-profiling)).

## GVSoC Perfetto profiling

The GVSoC model of MAGIA can be profiled with VCD tracing, converted to the Perfetto protobuf format
for visualization. Use the `run_profiling` target instead of `run`:

```sh
make run_profiling test=<test> tiles=<N>
```

This is `make run platform=gvsoc` with GVSoC's event tracing enabled. The VCD is streamed to the
converter (`scripts/gvsoc2perfetto-rs`, built with `cargo` on first use), so it never lands on disk.

- `profile_tile=<id>` restricts the trace to one tile (`--trace=tile-<id>-idma-ctrl-mm`).
- `gvsoc_trace=1` also dumps the instruction traces of the CV32 cores, one file per tile, to
  `$(GVSOC_WORK_DIR)/cv32_trace_tile<id>.log`.

The trace is written to `$(GVSOC_WORK_DIR)/trace.perfetto-trace` (default
`gvsoc_work/trace.perfetto-trace`); open it with [Perfetto](https://ui.perfetto.dev/) or the
[Perfetto Trace VSCode extension](https://marketplace.visualstudio.com/items?itemName=drain99.perfetto-trace).
`make debug_profiling test=<test>` converts an existing `$(GVSOC_WORK_DIR)/all.vcd` instead of running
the simulation.

![Example of Perfetto traces](../.img/perfetto_traces.png)
