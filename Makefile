# Copyright (C) 2025 ETH Zurich and University of Bologna
#
# Licensed under the Solderpad Hardware License, Version 0.51
# (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: SHL-0.51
#
# Authors: Victor Isachi <victor.isachi@unibo.it>
# Alberto Dequino <alberto.dequino@unibo.it>
#
# Magia-sdk Makefile

SHELL 			:= /bin/bash

# In-place sed that works with both GNU sed and BSD/macOS sed (whose -i needs an
# explicit, possibly empty, backup suffix).
SED_INPLACE		:= $(shell sed --version >/dev/null 2>&1 && echo "sed -i" || echo "sed -i ''")

include scripts/deps.env

# Magia SDK. Home.
# At least it used to be until I fucked everything up.
MAGIA_SDK_HOME 	?= .
# Directory where to build the test binary.
# If not set, the SDK directory will be used as target.
CURR_DIR		?= $(shell pwd)
CMAKE_BUILDDIR  ?= $(CURR_DIR)/build
BIN_ABS_PATH	?= $(CMAKE_BUILDDIR)/bin
# MAGIA Directory.
# By default, Magia-SDK assumes that MAGIA is its parent directory.
# If that's not the case, export this variable to the correct path.
MAGIA_RTL_DIR 	?= ..
BUILD_DIR 		?= $(MAGIA_RTL_DIR)/sw/tests/$(test)
BIN 			?= $(BUILD_DIR)/build/verif
MAGIA_DIR_ABS	?= $(abspath $(MAGIA_RTL_DIR))
BUILD_DIR_ABS	?= $(MAGIA_DIR_ABS)/sw/tests/$(test)
# GVSOC directory.
# Magia-SDK builds Gvsoc emulator by default on its own directory.
# Also searches for the installed binaries when using the 'run' command in this directory.
GVSOC_DIR 		?= $(MAGIA_SDK_HOME)/gvsoc
GVSOC_ABS_PATH	?= $(abspath $(GVSOC_DIR))
# Prebuilt Verilator model. Built in the MAGIA repo with `make verilate`;
# SDK doesn't modify this model.
TESTBENCH_NAME      ?= Vmagia_tb
MAGIA_VERILATOR_BIN_DIR	?= $(MAGIA_DIR_ABS)/verilator/build/obj_dir
# Waveform a verilator run dumps under gui=1, relative to the test build dir the
# model runs in. Dumping is off otherwise and costs nothing.
VERILATOR_FST	?= $(test).fst
# Build parallelism, and threads compiled into the model. Passed to the MAGIA
# repo's verilator flow by `make MAGIA platform=verilator`.
verilator_jobs		?= 16
verilator_threads	?= 4
# Which simulator `MAGIA` and `rtl-clean` act on. `run` reads `platform` directly
# and still demands it explicitly; these two default to rtl so that invocations
# predating platform= keep working unchanged.
hw_platform	:= $(if $(platform),$(platform),rtl)
# Simulator inputs, relative to the test build dir. Same contract for questasim
# and verilator: both drive the magia_tb testbench in the MAGIA repo, so these
# mirror its own defaults.
inst_hex_name	?= build/stim_instr.txt
data_hex_name	?= build/stim_data.txt
itb_file		?= build/verif.itb
inst_entry		?= 0xCC000000
data_entry		?= 0xCC010000
boot_addr		?= 0xCC000080
build_mode		?= update
fsync_mode		?= stall
mesh_dv			?= 1
fast_sim		?= 0
eval			?= 0
stalling		?= 0
# Non-memory mapped components haven't been tested in the latest versions
fsync_mm		?= 1
idma_mm			?= 1
redmule_mm		?= 1
profile_cmp		?= 0
profile_cmi		?= 0
profile_cmo		?= 0
profile_snc		?= 0

enable_node_profiling	?=
NODE_PROFILING_FLAGS	:= $(if $(enable_node_profiling),-DENABLE_NODE_PROFILING,)
# Export-hierarchy depth used to group the network nodes into layers, e.g. at 2
# '/layers.0/blocks.0/conv1/c/Conv' belongs to layer '/layers.0/blocks.0'.
layer_depth		?= 2

target_platform ?= magia
control_core 	?= CV32E40P
compiler 		?= GCC_MULTILIB
gui 			?= 0
tiles 			?= 2
spatz			?= 1
# ubsan=1: UBSan on omptarget, the OpenMP test host code and the HERO device
# kernels (CMake UBSAN); failed checks are printed by targets/magia/src/ubsan_minimal.c
ubsan			?= 0
# 1: OpenMP tests with the fake host on tile 0 (GVSoC alone, no RTEMS host)
omp_self_test	?= 0
# Toolchain for the OpenMP device kernels (omp/hero_magia.cmake): llvm23 (default) = clang and
# llc of the CV32 LLVM 23 (CV32_LLVM_INSTALL); hero15 = HERO LLVM 15 clang + hc-omp-pass + CV32 llc
omp_tc			?= llvm23
clear_bss		?= 0
# 1 (default): dummy load after every vector store in the Spatz tasks (RTL VFU/VLSU deadlock workaround,
# see targets/magia/include/utils/spatz_vst_fence.h)
spatz_vst_fence	?= 1
# 1 (default): FPU drain before FP instructions of a shorter-latency op group in the Spatz tasks (RTL VFU
# chaining deadlock workaround, see targets/magia/include/utils/spatz_fpu_fence.h)
spatz_fpu_fence	?= 1
# 1 (default): dummy store after every strided/indexed vector load in the Spatz tasks (RTL chaining on a
# partially written VRF word, see targets/magia/include/utils/spatz_vld_fence.h)
spatz_vld_fence	?= 1
verbose			?= 0
pulp_cores		?= 8
l2_size			?=
# Optional L2 size of the gvsoc target (bytes, decimal or 0x..., multiple of
# 4 KiB, up to ~1 GiB), e.g. l2_size=0x10000000 for 256 MiB: passed to gvsoc in
# decimal as the l2_size target parameter, both when building and running it
comma := ,
L2_SIZE_PARAM := $(if $(l2_size),$(comma)l2_size=$(shell printf '%d' $(l2_size)))
pulp_cluster	:= $(shell [ $(pulp_cores) -gt 0 ] && echo 1 || echo 0)

# These variables are defined empty by default, they are used when compiling and running from outside
# the Magia-SDK folder.
test_path				?=
TEST_BUILD_BINARY_DIR 	?=

LLVM_CMAKE			?= cmake
LLVM_DIR			?= llvm
LLVM_REPO			?= git@github.com:pulp-platform/llvm-project.git
LLVM_COMMIT			?= b494f2d8dde88723026db8ec16ac6c7ee1e140ca
LLVM_INSTALL_DIR	?= $(CURR_DIR)/llvm/install
LLVM_JOBS			?= 8

tiles_2 		:= $(shell echo $$(( $(tiles) * $(tiles) )))
tiles_log    	:= $(shell awk 'BEGIN { printf "%.0f", log($(tiles_2))/log(2) }')
tiles_log_real  := $(shell awk 'BEGIN { printf "%.0f", log($(tiles))/log(2) }')

GVRUN ?= $(GVSOC_DIR)/install/bin/gvrun
CMAKE ?= cmake

GVSOC_WORK_DIR ?= $(MAGIA_SDK_HOME)/gvsoc_work

ifeq ($(target_platform), magia)
GVRUN_TARGET		:= $(target_platform)_v4:n_tiles_x=$(tiles),n_tiles_y=$(tiles),nb_pulp_cores=$(pulp_cores)
else
GVRUN_TARGET		:= $(target_platform)_v4
endif

GVRUN_COMMON_ARGS ?= --work-dir $(GVSOC_WORK_DIR) --attr $(target_platform)_v4/spatz_romfile=$(BIN_ABS_PATH)/bootrom/spatz_init.bin --trace-level=trace --trace=kill-module
GVRUN_ARGS ?= $(GVRUN_COMMON_ARGS) run
# VCD events dumped by run_profiling: only the signals kept by GVSOC2PERFETTO_INCLUDE (dumping
# everything costs ~0.5 GB per simulated ms). gvsoc compiles each --event as a POSIX *basic* regex
# (no +, |, ? or groups) matched against the trace path; profile_events='.*' dumps everything.
profile_events ?= \
	$(foreach s,busy asm func active_pc,'/tile-[0-9]*-cv32-core/$(s)$$' '/tile-[0-9]*-snitch-spatz/$(s)$$') \
	$(foreach s,busy fsm_state,'/tile-[0-9]*-redmule/$(s)$$') \
	$(foreach s,fe/stream0/busy me/queue be/busy,'/tile-[0-9]*-idma-[a-z0-9]*/$(s)$$') \
	$(foreach s,active label,'-snitch-spatz/ara/$(s)$$' '-snitch-spatz/ara/v[a-z]*/$(s)$$') \
	$(foreach s,stalled_queue_[a-z]* req req_size req_is_write,'/magia-noc/[a-z]*_router_[0-9]*_[0-9]*/$(s)$$') \
	$(foreach s,narrow_req wide_req,'/magia-noc/ni_[0-9]*_[0-9]*/$(s)$$') \
	$(foreach s,req_addr req_size req_is_write,'/L2-mem/$(s)$$')
GVRUN_PROFILE_ARGS ?= $(GVRUN_COMMON_ARGS) --vcd $(foreach e,$(profile_events),--event=$(e)) run
# ID of the specific tile you want to write traces of, currently writes the memory mapped idma-ctrl
profile_tile		?=
PROFILE_TILE_ARG	= $(if $(profile_tile),--trace=tile-$(profile_tile)-idma-ctrl-mm,)
gvsoc_trace			?= 0
GVSOC_TRACE_IDS		= $(shell seq 0 $$(( $(tiles_2) - 1 )))
# NB: the trace file path is resolved relative to the GVSoC work-dir (like all.vcd), so it is a bare filename.
GVSOC_TRACE_ARG		= $(if $(filter 1,$(gvsoc_trace)),$(foreach t,$(GVSOC_TRACE_IDS),--trace='tile-$(t)-cv32-core/insn:cv32_trace_tile$(t).log'),)

# GVSOC VCD to Perfetto converter scripts (Python version kept but unused currently)
GVSOC2PERFETTO_SCRIPT  ?= scripts/gvsoc2perfetto.py
GVSOC2PERFETTO_DIR     ?= scripts/gvsoc2perfetto-rs
GVSOC2PERFETTO_BIN     ?= $(GVSOC2PERFETTO_DIR)/target/release/gvsoc2perfetto
GVSOC2PERFETTO_VCD     ?= $(GVSOC_WORK_DIR)/all.vcd
GVSOC2PERFETTO_OUT     ?= $(GVSOC_WORK_DIR)/trace.perfetto-trace
# Per-tile: CV32E40P core, light_redmule, both idma channels (axi2obi/obi2axi:
# frontend stream busy, midend queue depth, backend busy), Snitch+Spatz (scalar core + Spatz/ara
# vector unit). Chip-level: NoC mesh routers/network-interfaces, L2 traffic.
GVSOC2PERFETTO_INCLUDE ?= (?x) \
	tile-\d+-cv32-core\.(busy|asm|func|active_pc)$$ \
  | tile-\d+-redmule\.(busy|fsm_state)$$ \
  | tile-\d+-idma-(axi2obi|obi2axi)\.(fe\.stream0\.busy|me\.queue|be\.busy)$$ \
  | tile-\d+-snitch-spatz\.(busy|asm|func|active_pc)$$ \
  | tile-\d+-snitch-spatz\.ara\.(active|label)$$ \
  | tile-\d+-snitch-spatz\.ara\.(vfpu|vlsu|vslide)\.(active|label)$$ \
  | magia-noc\.(req|rsp|wide)_router_\d+_\d+\.(stalled_queue_\w+|req_is_write)$$ \
  | magia-noc\.(req|rsp|wide)_router_\d+_\d+\.req(_size)?$$ \
  | magia-noc\.ni_\d+_\d+\.(narrow_req|wide_req)$$ \
  | L2-mem\.(req_addr|req_size|req_is_write)$$
# Extra converter arguments (shell-quoted), e.g. --pc-in/--or/--keep to reduce the trace to a few bits
GVSOC2PERFETTO_EXTRA   ?=

.PHONY: gvsoc build format run_profiling gvsoc2perfetto clean rtl-clean set_mesh

# Build the Rust VCD->Perfetto converter (cargo tracks its own incremental state).
gvsoc2perfetto: $(GVSOC2PERFETTO_BIN)
$(GVSOC2PERFETTO_BIN): $(GVSOC2PERFETTO_DIR)/src/main.rs $(GVSOC2PERFETTO_DIR)/Cargo.toml $(GVSOC2PERFETTO_DIR)/Cargo.lock
	cargo build --release --manifest-path $(GVSOC2PERFETTO_DIR)/Cargo.toml

format:
	@bash scripts/ci/format-changed.sh apply

clean:
	rm -rf build/

# Note: hw-clean-all also removes .bender, which invalidates any verilator model
# built from the same checkout.
rtl-clean:
ifeq ($(hw_platform), verilator)
	cd $(MAGIA_RTL_DIR) 		&& \
	make clean-verilate
else
	cd $(MAGIA_RTL_DIR) 		&& \
	make hw-clean-all
endif
	rm -rf $(MAGIA_RTL_DIR)/sw/tests/test_*

build:
ifeq ($(tiles), )
	$(error tiles option is empty!)
endif
	@t=$(MAGIA_SDK_HOME)/targets/$(target_platform)/include/addr_map/tile_config.h; \
	printf '// Auto-generated by `make build tiles=N` -- do not edit by hand.\n// Default: 2x2 mesh. Regenerate with: make build tiles=<N>\n#define MESH_X_TILES %d\n#define MESH_Y_TILES %d\n#define MAX_SYNC_LVL %d\n#define MESH_2_POWER %d\n#define PULP_CORE_COUNT %d\n' $(tiles) $(tiles) $(tiles_log) $(tiles_log_real) $(pulp_cores) > $$t.tmp; \
	if cmp -s $$t.tmp $$t; then rm -f $$t.tmp; else mv $$t.tmp $$t; echo "Regenerated $$t"; fi
	@echo $(CMAKE_BUILDDIR)
	$(CMAKE) -DTARGET_PLATFORM=$(target_platform) \
			 -DTILES=$(tiles) \
			 -DEVAL=$(eval) \
			 -DSTALLING=$(stalling) \
			 -DFSYNC_MM=$(fsync_mm) \
			 -DIDMA_MM=$(idma_mm) \
			 -DREDMULE_MM=$(redmule_mm) \
			 -DCOMPILER=$(compiler) \
			 -DCMAKE_C_FLAGS="$(NODE_PROFILING_FLAGS)" \
			 -DCONTROL_CORE=$(control_core) \
			 -DPROFILE_CMP=$(profile_cmp) \
			 -DPROFILE_CMI=$(profile_cmi) \
			 -DPROFILE_CMO=$(profile_cmo) \
			 -DPROFILE_SNC=$(profile_snc) \
			 -DSPATZ_TESTS=$(spatz) \
			 -DUBSAN=$(ubsan) \
			 -DOMP_SELF_TEST=$(if $(filter 1,$(omp_self_test)),ON,OFF) \
			 -DOMP_TOOLCHAIN=$(omp_tc) \
			 -DSPATZ_VST_FENCE=$(spatz_vst_fence) \
			 -DSPATZ_FPU_FENCE=$(spatz_fpu_fence) \
			 -DSPATZ_VLD_FENCE=$(spatz_vld_fence) \
			 -DPULP_TESTS=$(pulp_cluster) \
			 -DPULP_CORE_COUNT=$(pulp_cores) \
			 -DPULP_CLUSTER=$(pulp_cluster) \
			 -DTESTPATH=$(test_path) \
			 -DTEST_BUILD_BINARY_DIR=$(TEST_BUILD_BINARY_DIR) \
			 -DCLEAR_BSS=$(clear_bss) \
			 -B $(CMAKE_BUILDDIR) $(if $(filter 1,$(verbose)),--trace-expand,)
	$(CMAKE) --build $(CMAKE_BUILDDIR) $(if $(filter 1,$(verbose)),--verbose,) $(if $(test),--target $(test),) -- --no-print-directory

set_mesh:
ifeq ($(tiles), 1)
	$(eval mesh_dv=0)
	$(eval TESTBENCH_NAME=Vmagia_tile_tb)
endif

$(GVSOC_WORK_DIR):
	mkdir -p $(GVSOC_WORK_DIR)

# SREC -> $readmemh stimuli, replacing the parse_s19.pl | s19tomem.py pipeline.
# Single file, so rustc directly rather than a cargo project.
RUSTC			?= rustc
S19TOMEM_SRC	?= scripts/s19tomem.rs
S19TOMEM_BIN	?= $(CMAKE_BUILDDIR)/tools/s19tomem

$(S19TOMEM_BIN): $(S19TOMEM_SRC)
	mkdir -p $(dir $@)
	$(RUSTC) -O -o $@ $<

# Turn the CMake-built ELF into everything an RTL simulator needs, under
# $(MAGIA_RTL_DIR)/sw/tests/$(test)/build/: the ELF itself as `verif`, the
# $readmemh instruction/data images, and the disassembly the core tracer reads.
# Shared by platform=rtl and platform=verilator -- both drive the same magia_tb.
ifeq ($(compiler), GCC_MULTILIB)
OBJDUMP ?= riscv64-unknown-elf-objdump
OBJCOPY ?= riscv64-unknown-elf-objcopy
else
OBJDUMP ?= riscv32-unknown-elf-objdump
OBJCOPY ?= riscv32-unknown-elf-objcopy
endif

.PHONY: rtl_stimuli
rtl_stimuli: $(S19TOMEM_BIN)
ifndef test
	$(error Proper formatting is: make rtl_stimuli test=<test_name>)
endif
	mkdir -p $(BUILD_DIR_ABS)/build
	cp $(BIN_ABS_PATH)/$(test) $(BUILD_DIR_ABS)/build/verif
	$(OBJCOPY) --srec-len 1 --output-target=srec $(BIN) $(BIN).s19
	$(S19TOMEM_BIN) $(BIN).s19 $(BUILD_DIR_ABS)/build/stim_instr.txt $(BUILD_DIR_ABS)/build/stim_data.txt
	$(OBJDUMP) -d -S -Mmarch=$(ISA) $(BIN) > $(BIN).dump
	$(OBJDUMP) -d -l -s -Mmarch=$(ISA) $(BIN) > $(BIN).objdump
	python3 scripts/objdump2itb.py $(BIN).objdump > $(BIN).itb

.PHONY: run
run: set_mesh $(GVSOC_WORK_DIR)
	@echo 'Magia is available at https://github.com/pulp-platform/MAGIA.git'
	@echo 'please run "source setup_env.sh" in the magia folder before running this script'
	@echo 'and make sure the risc-v objdump binary is visible on path using "which riscv32-unknown-elf-objdump".'
ifndef test
	$(error Proper formatting is: make run test=<test_name> platform=rtl|verilator|gvsoc)
endif
	@test -f "$(CMAKE_BUILDDIR)/bin/$(test)" || { echo "error: No test found with name: $(test)" >&2; exit 1; }
ifndef platform
	$(error Proper formatting is: make run test=<test_name> platform=rtl|verilator|gvsoc)
endif
ifeq ($(platform), gvsoc)
	$(GVRUN) --target=$(GVRUN_TARGET) --param binary=$(BIN_ABS_PATH)/$(test) $(GVRUN_ARGS) --trace=tile-$(t)-cv32-core/insn
else ifeq ($(platform), rtl)
	$(MAKE) rtl_stimuli test=$(test)
	cd $(BUILD_DIR_ABS)													&& \
	cp -sf "$(MAGIA_DIR_ABS)/sim/modelsim.ini" modelsim.ini    			&& \
	ln -sfn "$(MAGIA_DIR_ABS)/sim/work" work
	cd $(MAGIA_RTL_DIR) 												&& \
	make run test=$(test) gui=$(gui) mesh_dv=$(mesh_dv) fast_sim=$(fast_sim) core=$(control_core)
else ifeq ($(platform), verilator)
	@test -x "$(MAGIA_VERILATOR_BIN_DIR)/$(TESTBENCH_NAME)" || {								\
	  echo "error: no Verilator model at $(MAGIA_VERILATOR_BIN_DIR)/$(TESTBENCH_NAME)" >&2;	\
	  echo "       build it in the MAGIA repo first:" >&2;				\
	  echo "         make verilate core=CV32E40P mesh_dv=1" >&2;		\
	  exit 1; }
	$(MAKE) rtl_stimuli test=$(test) core=$(control_core)
# No modelsim.ini/work symlinks: the verilated model is self-contained. Run it
# straight rather than via the MAGIA repo's `make verilate-run`, whose `all`
# prerequisite would try to recompile the test from sources that only exist for
# tests living in that repo.
	set -o pipefail												 	 && \
	cd $(BUILD_DIR_ABS)												 	 && \
	$(MAGIA_VERILATOR_BIN_DIR)/$(TESTBENCH_NAME)											\
	  +INST_HEX=$(inst_hex_name)										\
	  +DATA_HEX=$(data_hex_name)										\
	  +INST_ENTRY=$(inst_entry)											\
	  +DATA_ENTRY=$(data_entry)											\
	  +BOOT_ADDR=$(boot_addr)											\
	  +itb_file=$(itb_file)												\
	  $(if $(filter 1,$(gui)),+FST=$(VERILATOR_FST),)					\
	  2>&1 | tee transcript_verilator
ifeq ($(gui), 1)
	@echo ''
	@echo 'Waveform: $(BUILD_DIR_ABS)/$(VERILATOR_FST)'
	@echo '  gtkwave $(BUILD_DIR_ABS)/$(VERILATOR_FST)'
	@echo '  surfer  $(BUILD_DIR_ABS)/$(VERILATOR_FST)'
endif
else
	$(error Only rtl, verilator and gvsoc are supported as platforms.)
endif

run_profiling: set_mesh $(GVSOC_WORK_DIR) $(GVSOC2PERFETTO_BIN)
ifndef test
	$(error Proper formatting is: make run_profiling test=<test_name>)
endif
	@test -f "$(CMAKE_BUILDDIR)/bin/$(test)" || { echo "error: No test found with name: $(test)" >&2; exit 1; }
# The VCD is streamed through a FIFO into the converter, so it never lands on disk (it can
# reach tens of GB). `: <>` releases the converter if gvsoc died before opening the FIFO. The
# converter's output is printed after gvsoc's, not interleaved with it.
	rm -f -- $(GVSOC2PERFETTO_VCD) && mkfifo $(GVSOC2PERFETTO_VCD)
	$(GVSOC2PERFETTO_BIN) $(GVSOC2PERFETTO_VCD) \
		-o $(GVSOC2PERFETTO_OUT) \
		--state-map 'fsm_state=0:idle,1:preload,2:routine,3:storing,4:finished,5:acknowledge' \
		--rename 'ara=vfu' \
		--rename 'label=instructions' \
		--rename 'active_pc=pc' \
		--split-asm \
		--symbolize $(CMAKE_BUILDDIR)/bin/$(test).s \
		--stats \
		--include '$(GVSOC2PERFETTO_INCLUDE)' $(GVSOC2PERFETTO_EXTRA) > $(GVSOC_WORK_DIR)/gvsoc2perfetto.log 2>&1 & conv=$$!; \
	$(GVRUN) --target=$(GVRUN_TARGET) --param binary=$(BIN_ABS_PATH)/$(test) $(GVRUN_PROFILE_ARGS) $(PROFILE_TILE_ARG) $(GVSOC_TRACE_ARG); \
	rc=$$?; : <> $(GVSOC2PERFETTO_VCD); wait $$conv && [ $$rc -eq 0 ]; rc=$$?; \
	cat $(GVSOC_WORK_DIR)/gvsoc2perfetto.log; rm -f -- $(GVSOC2PERFETTO_VCD); exit $$rc

.PHONY: debug_profiling
debug_profiling: $(GVSOC_WORK_DIR) $(GVSOC2PERFETTO_BIN)
ifndef test
	$(error Proper formatting is: make debug_profiling test=<test_name>)
endif
	$(GVSOC2PERFETTO_BIN) $(GVSOC2PERFETTO_VCD) \
		-o $(GVSOC2PERFETTO_OUT) \
		--state-map 'fsm_state=0:idle,1:preload,2:routine,3:storing,4:finished,5:acknowledge' \
		--rename 'ara=vfu' \
		--rename 'label=instructions' \
		--rename 'active_pc=pc' \
		--split-asm \
		--symbolize $(CMAKE_BUILDDIR)/bin/$(test).s \
		--stats \
		--include '$(GVSOC2PERFETTO_INCLUDE)'
	rm -f -- $(GVSOC2PERFETTO_VCD)

# Hardware build command, the only part of `make MAGIA` that differs per simulator.
# Recursively expanded on purpose: set_mesh rewrites mesh_dv while the target runs.
ifeq ($(hw_platform), verilator)
HW_BUILD_CMD = make verilate > verilate.log mesh_dv=$(mesh_dv) VERILATOR_JOBS=$(verilator_jobs) VERILATOR_THREADS=$(verilator_threads) core=$(control_core)
else
HW_BUILD_CMD = make build-hw > build-hw.log mesh_dv=$(mesh_dv) fast_sim=$(fast_sim) core=$(control_core)
endif

MAGIA: set_mesh
ifeq (,$(filter $(hw_platform), rtl verilator))
	$(error Only rtl and verilator can be built with `make MAGIA` (got platform=$(hw_platform)).)
endif
# 16 x 16 is currently the largest supported and tested mesh in RTL
ifeq ($(shell expr $(tiles_2) \> 256), 1)
	$(eval tiles_2=256)
endif
ifeq ($(target_platform), magia)
	$(SED_INPLACE) -E 's/^(num_cores[[:space:]]*\?=[[:space:]]*)[0-9]+/\1$(tiles_2)/' $(MAGIA_RTL_DIR)/Makefile
else
	$(error unrecognized platform (acceptable platform: magia).)
endif
ifneq ($(tiles), 1)
	$(SED_INPLACE) -E 's/^(  localparam int unsigned N_TILES_[XY][[:space:]]*=[[:space:]]*)[0-9]+;/\1$(tiles);/' $(MAGIA_RTL_DIR)/hw/mesh/magia_pkg.sv
endif
ifeq ($(fsync_mode), stall)
	$(SED_INPLACE) -E 's/(FSYNC_STALL[[:space:]]=[[:space:]])[0-9]+/\11/' $(MAGIA_RTL_DIR)/hw/tile/magia_tile_pkg.sv
else ifeq ($(fsync_mode), interrupt)
	$(SED_INPLACE) -E 's/(FSYNC_STALL[[:space:]]=[[:space:]])[0-9]+/\10/' $(MAGIA_RTL_DIR)/hw/tile/magia_tile_pkg.sv
else
	$(error unrecognized fractal sync mode (acceptable modes: stall|interrupt).)
endif
ifneq (,$(filter $(build_mode), update synth profile))
	cd $(MAGIA_RTL_DIR)														&& \
	make python_venv || true											&& \
	source setup_env.sh 												&& \
	make python_deps || true											&& \
	curl --proto '=https' --tlsv1.2 https://pulp-platform.github.io/bender/init -sSf | sh -s -- --local && \
	export PATH=$$(pwd):$$PATH														&& \
	python -m pip install --upgrade "setuptools<81"									&& \
	make vsim-scripts > vsim-scripts.log mesh_dv=$(mesh_dv)	core=$(control_core)	&& \
	$(HW_BUILD_CMD)
else
	$(error unrecognized mode (acceptable build modes: update|profile|synth).)
endif

gvsoc:
ifeq ($(spatz), 1)
	$(SED_INPLACE) 's/^\([[:space:]]*SPATZ_ENABLE[[:space:]]*=[[:space:]]*\)False/\1True/' $(GVSOC_DIR)/pulp/pulp/chips/magia_v4/arch.py
else
	$(SED_INPLACE) 's/^\([[:space:]]*SPATZ_ENABLE[[:space:]]*=[[:space:]]*\)True/\1False/' "$(GVSOC_DIR)/pulp/pulp/chips/magia_v4/arch.py"
endif
ifeq ($(target_platform), magia)
	cd $(GVSOC_DIR)	&& \
	make build TARGETS="magia_v4:n_tiles_x=$(tiles),n_tiles_y=$(tiles),nb_pulp_cores=$(pulp_cores)"
	@echo 'Remember to run sourceme.sh in $(GVSOC_DIR) to add gvsoc to the PATH environment!'
else
	$(error unrecognized platform (acceptable platforms: magia).)
endif

# Pinned commits for FondazioneChipsIT/gvsoc, gvsoc-core, pulp, engine, gvrun live in scripts/deps.env.
gvsoc_init:
	git clone https://github.com/FondazioneChipsIT/gvsoc.git $(GVSOC_DIR)|| true
	cd $(GVSOC_DIR) && \
	git fetch origin $(GVSOC_COMMIT) && \
	git checkout $(GVSOC_COMMIT) && \
	git submodule update --init --recursive && \
	cd core && \
	git fetch origin $(GVSOC_CORE_COMMIT) && \
	git checkout $(GVSOC_CORE_COMMIT) && \
	cd ../pulp && \
	git fetch origin $(GVSOC_PULP_COMMIT) && \
	git checkout $(GVSOC_PULP_COMMIT) && \
	cd ../engine && \
	git fetch origin $(GVSOC_ENGINE_COMMIT) && \
	git checkout $(GVSOC_ENGINE_COMMIT) && \
	cd ../gvrun && \
	git fetch origin $(GVSOC_GVRUN_COMMIT) && \
	git checkout $(GVSOC_GVRUN_COMMIT)
	@echo 'Remember to run sourceme.sh in $(GVSOC_DIR) to add gvsoc to the PATH environment!'

# Set TORCH=1 to also install the "gemm" extra (torch, CPU build via uv).
TORCH ?= 0
ifeq ($(TORCH),1)
PIP_EXTRAS := [gemm]
endif

gvsoc_uv:
	uv venv --allow-existing --python 3.12 gvsoc_venv && \
	source gvsoc_venv/bin/activate && \
	uv pip install .$(PIP_EXTRAS) --override <(echo "protobuf>=4.25")

gvsoc_venv:
	eval "$(pyenv init -)" && \
	pyenv local 3.12 && \
	python -m venv gvsoc_venv && \
	source gvsoc_venv/bin/activate && \
	pip install .$(PIP_EXTRAS)

llvm:
	mkdir -p $(LLVM_DIR)
	if [ ! -d "$(LLVM_DIR)/llvm-project/.git" ]; then \
		cd $(LLVM_DIR) && git clone $(LLVM_REPO); \
	fi
	cd $(LLVM_DIR)/llvm-project && \
	git checkout $(LLVM_COMMIT) && \
	git submodule update --init --recursive --jobs=$(LLVM_JOBS) .
	mkdir -p $(LLVM_INSTALL_DIR)
	cd $(LLVM_DIR)/llvm-project && mkdir -p build && cd build && \
	$(LLVM_CMAKE) \
		-DCMAKE_INSTALL_PREFIX=$(LLVM_INSTALL_DIR) \
		-DCMAKE_CXX_COMPILER=${CXX} \
		-DCMAKE_C_COMPILER=${CC} \
		-DLLVM_OPTIMIZED_TABLEGEN=True \
		-DLLVM_ENABLE_PROJECTS="clang;lld" \
		-DLLVM_TARGETS_TO_BUILD="RISCV" \
		-DLLVM_DEFAULT_TARGET_TRIPLE=riscv32-unknown-elf \
		-DLLVM_ENABLE_LLD=False \
		-DLLVM_APPEND_VC_REV=ON \
		-DCMAKE_BUILD_TYPE=Release \
		../llvm && \
	make -j$(LLVM_JOBS) all && \
	make install

deploy:
ifndef test
	$(error Proper formatting is: make deploy test=<test_name> platform=rtl|gvsoc)
endif
ifndef platform
	$(error Proper formatting is: make deploy test=<test_name> platform=rtl|gvsoc)
endif
	python deployment/generate.py \
		-s $(MAGIA_SDK_HOME)/deployment/tests/$(test) \
		-d $(MAGIA_SDK_HOME)/tests/magia/mesh/$(test) && \
	$(MAKE) clean build tiles=$(tiles) compiler=$(compiler) eval=$(eval) && \
	$(MAKE) run test=test_$(test) platform=$(platform)

deploy_with_spatz:
ifeq ($(or $(test),$(platform)),)
	$(error Proper formatting is: make deploy_with_spatz test=<test>_fp16_spatz platform=<rtl|gvsoc>)
endif
# enable per node execution trace in each template
# e.g: Running node: <name> <op>
# (for per-node cycle profiling add enable_node_profiling=1)
ifdef enable_node_logs
	python3 deployment/generate_with_spatz.py -t $(test) -vv --layer-depth $(layer_depth) --enable-node-logs
else
	python3 deployment/generate_with_spatz.py -t $(test) -vv --layer-depth $(layer_depth)
endif
	$(MAKE) build test=$(subst /,_,$(test)) compiler=GCC_MULTILIB pulp_cores=0
	$(MAKE) run test=$(subst /,_,$(test)) platform=$(platform) compiler=GCC_MULTILIB
