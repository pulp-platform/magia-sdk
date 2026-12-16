#!/usr/bin/env python3
# Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""
Builds the data and the layer table for the onnx_mobilevit_slice test.

Regenerate with: python3 generator.py

Reads the frozen MobileViT-v2 slice that maps-experiments pins - original ONNX nodes
170 through 179, one separable self-attention block of stage 4.1 - together with the
sixteen deterministic FP16 input tokens stored beside it, and emits

  mobilevit_slice_data.bin      - one blob: the two Conv weight/bias pairs, the fused
                                  GroupNormalization scale/bias, the input token and the
                                  golden output. Pulled into .l2_bulk by
                                  mobilevit_slice_data.S with .incbin.
  ../include/mobilevit_slice_graph.h
                                - the layer table, the offsets into the blob, and the
                                  activation arena layout.
  layers/<nnn>_<op>.npy         - every intermediate tensor, for bringing the test up one
                                  layer at a time. Not compiled in.

TEN NODES, NINE LAYERS

  GroupNormalization -> Conv (qkv_proj, 1x1) -> Split -> Softmax -> Mul -> ReduceSum
                     -> Relu -> Mul -> Conv (out_proj, 1x1) -> Add

The Split is axis 1 with contiguous channel runs [1, 128, 128], so like the Splits in
onnx_mobilevit_v2 it is a pure view: each output is a byte range of the qkv_proj output
and no Split kernel is needed. That is what takes 10 nodes down to 9 layers.

BOTH MULS BROADCAST

  Mul   [1,128,4,16] * [1,1,4,16]  - the attention context score, MUL_BCAST_ROW
  Mul_1 [1,128,4,16] * [1,128,4,1] - the reduced context vector, MUL_BCAST_SCALAR

THE GOLDEN

The exact FP16 replays are imported from the onnx_mobilevit_v2 generator rather than
copied, so the two tests agree on what each kernel computes by construction. Pass/fail
is therefore bit-exact against the kernels' own arithmetic.

references.bin next to the model is a different thing: an onnxruntime FP32 reference.
This generator reports how far the kernels' FP16 result lands from it, but does not
gate on it - the kernels are not trying to reproduce onnxruntime bit for bit.
"""

import importlib.util
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.dirname(HERE)

# The frozen artifacts live in the maps-experiments checkout; MAPS_EXPERIMENTS_ROOT
# overrides the sibling-checkout default.
EXPERIMENTS = os.environ.get(
    "MAPS_EXPERIMENTS_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(TEST_DIR))))), "maps-experiments"),
)
MODEL_DIR = os.path.join(EXPERIMENTS, "workloads", "mobilevit", "model")
MODEL = os.path.join(MODEL_DIR, "mobilevit-nodes-170-179.onnx")
INPUTS = os.path.join(MODEL_DIR, "inputs.bin")
REFERENCES = os.path.join(MODEL_DIR, "references.bin")

BLOB = os.path.join(HERE, "mobilevit_slice_data.bin")
HEADER = os.path.join(TEST_DIR, "include", "mobilevit_slice_graph.h")
LAYER_DIR = os.path.join(HERE, "layers")

# Which of the sixteen stored tokens this build runs. They are all the same shape and
# exercise the same layers; the token only changes the numbers.
TOKEN = int(os.environ.get("MVIT_SLICE_TOKEN", "0"))

# The exact FP16 replays, the blob/arena bookkeeping and the op table come from the
# whole-network test so the two cannot drift apart.
_V2 = os.path.join(os.path.dirname(TEST_DIR), "onnx_mobilevit_v2", "test_data", "generator.py")
_spec = importlib.util.spec_from_file_location("mvit_v2_generator", _V2)
v2 = importlib.util.module_from_spec(_spec)
sys.modules["mvit_v2_generator"] = v2
_spec.loader.exec_module(v2)

Blob, Arena = v2.Blob, v2.Arena
OPS, MAX_RANK = v2.OPS, v2.MAX_RANK


def main():
    os.makedirs(LAYER_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(HEADER), exist_ok=True)

    model = shape_inference.infer_shapes(onnx.load(MODEL))
    graph = model.graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}

    in_name = graph.input[0].name
    in_shape = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    numel = int(np.prod(in_shape))

    # One token out of the sixteen stored FP16 tokens, in the graph's own layout.
    all_inputs = np.fromfile(INPUTS, dtype=np.float16)
    assert all_inputs.size % numel == 0, "inputs.bin is not a whole number of tokens"
    n_tokens = all_inputs.size // numel
    assert 0 <= TOKEN < n_tokens, f"token {TOKEN} outside the stored {n_tokens}"
    X0 = np.ascontiguousarray(all_inputs[TOKEN * numel : (TOKEN + 1) * numel]).reshape(in_shape)

    blob = Blob()
    arena = Arena()
    input_off = blob.add(X0)

    tensors = {in_name: X0}
    place = {in_name: ("blob", input_off)}
    layers = []
    aliased = 0
    gn_eps = None

    print(f"model  {MODEL}")
    print(f"token  {TOKEN} of {n_tokens}, input {in_shape}, {len(graph.node)} nodes")
    print()

    for idx, node in enumerate(graph.node):
        a = v2.attrs(node)
        op = node.op_type
        x = tensors[node.input[0]]
        geom = {}

        # --- the Split is a pure view: alias, emit no layer ------------------------
        if op == "Split":
            assert a["axis"] == 1, "only an axis-1 Split is a contiguous view"
            space, base = place[node.input[0]]
            sizes = [int(v) for v in init[node.input[1]]]
            inner = int(np.prod(x.shape[2:]))
            c0 = 0
            for out, size in zip(node.output, sizes):
                tensors[out] = x[:, c0 : c0 + size]
                place[out] = (space, base + c0 * inner * 2)
                c0 += size
            aliased += 1
            print(f"{idx:3d} {'Split':20s} {list(x.shape)} -> {sizes} aliased in place")
            continue

        # --- real layers -----------------------------------------------------------
        if op == "Conv":
            W = init[node.input[1]].astype(np.float16)
            B = init[node.input[2]].astype(np.float16) if len(node.input) > 2 else None
            kh, kw = a["kernel_shape"]
            sh, sw = a["strides"]
            ph, pw = a["pads"][0], a["pads"][1]
            group = a.get("group", 1)
            h_out = (x.shape[2] + 2 * ph - kh) // sh + 1
            w_out = (x.shape[3] + 2 * pw - kw) // sw + 1
            y = v2.conv_fp16_exact(x, W, B, kh, kw, sh, sw, ph, pw, h_out, w_out, group)
            geom = dict(
                k_h=kh, k_w=kw, s_h=sh, s_w=sw, p_h=ph, p_w=pw, group=group,
                has_bias=1 if B is not None else 0,
                w_off=blob.add(W), b_off=blob.add(B) if B is not None else 0,
            )

        elif op == "Relu":
            y = np.maximum(x, np.float16(0.0)).astype(np.float16)

        elif op == "Add":
            b = tensors[node.input[1]]
            assert x.shape == b.shape, f"broadcast Add {x.shape} {b.shape}"
            y = (x.astype(np.float64) + b.astype(np.float64)).astype(np.float16)

        elif op == "Mul":
            b = tensors[node.input[1]]
            bc = v2.mul_broadcast(x.shape, b.shape)
            y = (x.astype(np.float64) * b.astype(np.float64)).astype(np.float16)
            if bc is not None:
                rows, row_len, mode = bc
                op = "MulBcast"
                geom = dict(rows=rows, row_len=row_len, bcast_mode=mode)

        elif op == "GroupNormalization":
            scale = init[node.input[1]].astype(np.float16)
            bias = init[node.input[2]].astype(np.float16)
            num_groups = a["num_groups"]
            eps = a["epsilon"]
            assert gn_eps in (None, eps), "one MVIT_GN_EPS for the whole graph"
            gn_eps = eps
            y = v2.groupnorm_fp16_exact(x, scale, bias, num_groups, eps)
            geom = dict(num_groups=num_groups, w_off=blob.add(scale), b_off=blob.add(bias))

        elif op == "Softmax":
            assert a.get("axis", -1) in (-1, len(x.shape) - 1), "softmax must be over the last axis"
            rows = int(np.prod(x.shape[:-1]))
            row_len = x.shape[-1]
            y = v2.softmax_fp16_exact(x.reshape(rows, row_len)).reshape(x.shape)
            geom = dict(sm_rows=rows, sm_len=row_len)

        elif op == "ReduceSum":
            axes = [int(v) for v in init[node.input[1]]]
            assert axes == [-1] or axes == [len(x.shape) - 1], f"ReduceSum over {axes}"
            assert a.get("keepdims", 1) == 1
            y = v2.reducesum_last_fp16_exact(x)
            geom = dict(outer=int(np.prod(x.shape[:-1])), reduce=x.shape[-1], inner=1)

        else:
            raise RuntimeError(f"unhandled op {node.op_type}")

        tensors[node.output[0]] = y
        dst_off = arena.alloc(y.size)
        place[node.output[0]] = ("arena", dst_off)

        src = [place[n] for n in node.input if n in place]
        ish = (list(x.shape) + [1, 1, 1, 1])[:4]
        osh = (list(y.shape) + [1, 1, 1, 1])[:4]

        layers.append(dict(
            idx=idx, op=op, name=f"{idx:03d}_{node.op_type}",
            src0=src[0], src1=src[1] if len(src) > 1 else ("arena", 0),
            dst=dst_off, in_shape=ish, out_shape=osh, numel=int(y.size), **geom,
        ))

        np.save(os.path.join(LAYER_DIR, f"{idx:03d}_{node.op_type}.npy"), y)
        print(f"{idx:3d} {op:20s} {list(x.shape)} -> {list(y.shape)}  |max| = "
              f"{float(np.abs(y.astype(np.float64)).max()):.5g}")

    # --- golden ------------------------------------------------------------------
    out_name = graph.output[0].name
    output = tensors[out_name]
    output_place = place[out_name]
    assert output_place[0] == "arena", "the slice output must land in the arena"
    golden_output_off = blob.add(output)

    blob_size = blob.write(BLOB)

    # Informational only: how far the kernels' FP16 arithmetic lands from onnxruntime.
    ref_dev = None
    if os.path.exists(REFERENCES):
        refs = np.fromfile(REFERENCES, dtype=np.float16)
        if refs.size == n_tokens * numel:
            ref = refs[TOKEN * numel : (TOKEN + 1) * numel].reshape(output.shape)
            d = np.abs(output.astype(np.float64) - ref.astype(np.float64))
            scale = float(np.abs(ref.astype(np.float64)).max()) or 1.0
            ref_dev = (float(d.max()), float(d.max()) / scale)

    # --- header ------------------------------------------------------------------
    def clist(vals, n):
        vals = list(vals) + [0] * (n - len(vals))
        return "{" + ", ".join(str(int(v)) for v in vals) + "}"

    with open(HEADER, "w") as f:
        f.write("// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.\n")
        f.write("// Licensed under the Apache License, Version 2.0, see LICENSE for details.\n")
        f.write("// SPDX-License-Identifier: Apache-2.0\n\n")
        f.write("/* Auto-generated by test_data/generator.py -- do not edit by hand.\n")
        f.write(" * Regenerate with: cd test_data && python3 generator.py\n */\n\n")
        f.write("#ifndef MOBILEVIT_SLICE_GRAPH_H_\n#define MOBILEVIT_SLICE_GRAPH_H_\n\n")
        f.write("#include <stdint.h>\n\n")

        f.write("/* Operations the driver dispatches on. Codes match onnx_mobilevit_v2. */\n")
        f.write("typedef enum {\n")
        for name, code in OPS.items():
            f.write(f"    MVIT_{name.upper()} = {code},\n")
        f.write("} mvit_op_t;\n\n")

        f.write("/* Where an operand lives. Only the first layer reads from the blob. */\n")
        f.write("#define MVIT_SPACE_ARENA (0)\n")
        f.write("#define MVIT_SPACE_BLOB  (1)\n\n")
        f.write(f"#define MVIT_MAX_RANK    ({MAX_RANK})\n\n")

        f.write("typedef struct {\n")
        f.write("    uint8_t op;           /* mvit_op_t                                  */\n")
        f.write("    uint8_t has_bias;\n")
        f.write("    uint8_t src0_space;   /* MVIT_SPACE_*                               */\n")
        f.write("    uint8_t src1_space;\n")
        f.write("    uint32_t src0_off;    /* byte offset in its space                   */\n")
        f.write("    uint32_t src1_off;\n")
        f.write("    uint32_t dst_off;     /* byte offset in the arena                   */\n")
        f.write("    uint32_t w_off;       /* blob: conv weights, groupnorm scale        */\n")
        f.write("    uint32_t b_off;       /* blob: bias, groupnorm bias                 */\n")
        f.write("    uint32_t in_shape[4];\n")
        f.write("    uint32_t out_shape[4];\n")
        f.write("    uint32_t kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, group;\n")
        f.write("    uint32_t numel;       /* output elements, for the flat ops          */\n")
        f.write("    uint32_t num_groups;  /* GroupNormalization                         */\n")
        f.write("    uint32_t sm_rows, sm_len;             /* Softmax                    */\n")
        f.write("    uint32_t outer, reduce, inner;        /* ReduceSum                  */\n")
        f.write("    uint32_t rows, row_len, bcast_mode;   /* MulBcast                   */\n")
        f.write("    const char *name;\n")
        f.write("} mvit_layer_t;\n\n")

        f.write(f"#define MVIT_NUM_LAYERS       ({len(layers)})\n")
        f.write(f"#define MVIT_BLOB_BYTES       ({blob_size})\n")
        f.write(f"#define MVIT_ARENA_BYTES      ({arena.size})\n")
        f.write(f"#define MVIT_INPUT_OFF        ({input_off})\n")
        f.write(f"#define MVIT_TOKEN            ({TOKEN})\n")
        f.write(f"#define MVIT_GN_EPS           ({float(np.float16(gn_eps)):.9g}f)\n\n")

        f.write("/* Pass/fail is the block output: bit-exact against the kernels' own\n")
        f.write(" * arithmetic, replayed by test_data/generator.py. */\n")
        f.write(f"#define MVIT_OUTPUT_OFF       ({output_place[1]})\n")
        f.write(f"#define MVIT_OUTPUT_LEN       ({output.size})\n")
        f.write(f"#define MVIT_OUTPUT_ULP_TOLL  (0)\n")
        f.write(f"#define MVIT_GOLDEN_OUTPUT_OFF ({golden_output_off})\n\n")

        f.write("/* Stop after this many layers, for bringing the test up one at a time. */\n")
        f.write("#ifndef MVIT_MAX_LAYERS\n")
        f.write("#define MVIT_MAX_LAYERS       MVIT_NUM_LAYERS\n")
        f.write("#endif\n\n")

        f.write("/* clang-format off */\n")
        f.write(f"static const mvit_layer_t mobilevit_layers[{len(layers)}] = {{\n")
        for L in layers:
            f.write("    { ")
            f.write(f".op = MVIT_{L['op'].upper()}, ")
            f.write(f".has_bias = {L.get('has_bias', 0)}, ")
            f.write(f".src0_space = MVIT_SPACE_{L['src0'][0].upper()}, ")
            f.write(f".src1_space = MVIT_SPACE_{L['src1'][0].upper()},\n      ")
            f.write(f".src0_off = {L['src0'][1]}, .src1_off = {L['src1'][1]}, ")
            f.write(f".dst_off = {L['dst']},\n      ")
            f.write(f".w_off = {L.get('w_off', 0)}, .b_off = {L.get('b_off', 0)},\n      ")
            f.write(f".in_shape = {clist(L['in_shape'], 4)}, ")
            f.write(f".out_shape = {clist(L['out_shape'], 4)},\n      ")
            f.write(f".kernel_h = {L.get('k_h', 0)}, .kernel_w = {L.get('k_w', 0)}, ")
            f.write(f".stride_h = {L.get('s_h', 0)}, .stride_w = {L.get('s_w', 0)}, ")
            f.write(f".pad_h = {L.get('p_h', 0)}, .pad_w = {L.get('p_w', 0)}, ")
            f.write(f".group = {L.get('group', 1)},\n      ")
            f.write(f".numel = {L['numel']}, .num_groups = {L.get('num_groups', 0)},\n      ")
            f.write(f".sm_rows = {L.get('sm_rows', 0)}, .sm_len = {L.get('sm_len', 0)}, ")
            f.write(f".outer = {L.get('outer', 0)}, .reduce = {L.get('reduce', 0)}, ")
            f.write(f".inner = {L.get('inner', 0)},\n      ")
            f.write(f".rows = {L.get('rows', 0)}, .row_len = {L.get('row_len', 0)}, ")
            f.write(f".bcast_mode = {L.get('bcast_mode', 0)},\n      ")
            f.write(f".name = \"{L['name']}\" }},\n")
        f.write("};\n")
        f.write("/* clang-format on */\n\n")
        f.write("#endif /* MOBILEVIT_SLICE_GRAPH_H_ */\n")

    print()
    print(f"{len(layers)} layers emitted, {aliased} node aliased away")
    print(f"blob    {BLOB} : {blob_size/1024:.1f} KB")
    print(f"arena                                : {arena.size/1024:.1f} KB")
    print(f"header  {HEADER}")
    print(f"layers  {LAYER_DIR}/ : {len(layers)} tensors")
    if ref_dev is not None:
        print(f"vs references.bin (onnxruntime FP32): max abs {ref_dev[0]:.5g} "
              f"({100*ref_dev[1]:.3f}% of peak) - informational, not gated")


if __name__ == "__main__":
    main()
