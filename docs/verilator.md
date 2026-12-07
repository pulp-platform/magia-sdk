# Simulating with Verilator

`platform=verilator` runs the same RTL as `platform=rtl`, but on a
[Verilator](https://verilator.org) model instead of QuestaSim, with no simulator license needed. The
two flows share the entire software side: the SDK produces exactly the same `verif` ELF, `$readmemh`
stimuli and disassembly, and both drive the same `magia_tb` testbench with the same plusargs.

```sh
make MAGIA platform=verilator tiles=4        # build the model (minutes)
make build test=test_helloworld tiles=4      # build the test
make run test=test_helloworld platform=verilator tiles=4
```

`make MAGIA platform=verilator` applies the same parameter edits to the RTL as the QuestaSim build,
then Verilates instead of running `build-hw`. The mesh geometry is compiled into the model, so
**`tiles` must be the same for `MAGIA`, `build` and `run`**, and the model has to be rebuilt whenever
`tiles`, `control_core`, `fsync_mode` or the RTL itself changes. `make run` never rebuilds it, and
stops with an error if there is no model.

## Requirements

- A MAGIA checkout containing the Verilator flow (`verilator/verilator.mk`), see
  [Setup](setup.md#magia-rtl-checkout).
- Verilator >= 5.046: earlier versions miss the hierarchical-block fixes the flow depends on.

## Where the model is

MAGIA builds the model into a directory that depends on the mesh and on the control core, but
`make run` always looks in `$(MAGIA_RTL_DIR)/verilator/build/obj_dir` (only the binary name is chosen
automatically). For the other models, pass `MAGIA_VERILATOR_BIN_DIR`:

| Model | Directory | Binary |
|---|---|---|
| Mesh (`tiles` >= 2), CV32E40P | `verilator/build/obj_dir` (default) | `Vmagia_tb` |
| Mesh, CV32E40X | `verilator/build-cv32e40x/obj_dir` | `Vmagia_tb` |
| Single tile (`tiles=1`), CV32E40P | `verilator/build-tile/obj_dir` | `Vmagia_tile_tb` |
| Single tile, CV32E40X | `verilator/build-tile-cv32e40x/obj_dir` | `Vmagia_tile_tb` |

```sh
make run test=test_helloworld platform=verilator tiles=1 \
     MAGIA_VERILATOR_BIN_DIR=$MAGIA_RTL_DIR/verilator/build-tile/obj_dir
```

To remove a Verilator build: `make rtl-clean platform=verilator`. Without `platform=verilator` this
runs the QuestaSim `hw-clean-all`, which deletes `.bender` and so invalidates any Verilator model
built from the same checkout.

## Options

| Option | Default | Description |
|---|---|---|
| `verilator_jobs` | `16` | Parallelism used to *build* the model. Unrelated to simulation speed. |
| `verilator_threads` | `4` | Threads the *simulation* runs on. Compiled into the model, so it only has an effect on `make MAGIA platform=verilator`. |
| `MAGIA_VERILATOR_BIN_DIR` | `$(MAGIA_RTL_DIR)/verilator/build/obj_dir` | Directory of the model, see the table above. |
| `TESTBENCH_NAME` | `Vmagia_tb` | Name of the model binary; set to `Vmagia_tile_tb` automatically with `tiles=1`. |
| `gui` | `0` | `1` dumps an FST waveform of the run to `<test>.fst` in the run directory and prints `gtkwave` and `surfer` commands at the end. There is no interactive window as with QuestaSim. Dumping is off otherwise and costs nothing. |
| `VERILATOR_FST` | `<test>.fst` | Name of the waveform file. |

`fast_sim` is QuestaSim-only and is ignored.

## Outputs

All in `$(MAGIA_RTL_DIR)/sw/tests/<test>/`:

- **stdout**, also teed to `transcript_verilator`. Printing from the tiles appears as `[mhartid N] ...`.
- `trace_core_<hartid>.log`, one per core.
- `logs/trace_hart_<N>.dasm`, the traces of the Spatz (Snitch) cores.
- `<test>.fst`, the waveform, if `gui=1` was given.
- `build/` with the ELF and the stimuli, exactly as in the `rtl` flow. No `modelsim.ini`/`work`
  symlinks are created: the verilated model is self-contained.

## Pass or fail

Pass/fail is decided by the testbench's end-of-simulation line rather than by the exit code alone,
because the model also exits 0 when it runs out of events without reaching `$finish`:

```sh
./scripts/sim_ret_errors_verilator.sh $MAGIA_RTL_DIR/sw/tests/test_helloworld/transcript_verilator
```

It exits 0 on success, 1 on a failing simulation, 2 if the log is missing, and 3 if the simulation
never reported an end-of-simulation line (hung or killed). `scripts/sim_ret_errors.sh`, used by the CI
for QuestaSim, looks for QuestaSim's `Errors:` line and does not work on Verilator logs.

## Hung runs and waveforms

- **Nothing in `make run` bounds a hung run.** If a tile never signals end-of-computation, the
  simulation waits forever and the log keeps growing. Stop it with Ctrl-C. The model itself accepts
  `+STOP_AT=<time>` (in simulation time units) to end the run before that time; to use it, run the
  model binary directly, with the command line `make run` prints.
- **Stopping a waveform run.** The first SIGINT or SIGTERM (Ctrl-C) stops the simulation at the next
  time slot and closes the FST properly. A second signal, or SIGKILL, kills it at once and leaves the
  FST unclosed: its signal hierarchy then stays in the `<dump>.fst.hier` companion file, and such a
  dump only reads in place (it loses every signal name if moved).
