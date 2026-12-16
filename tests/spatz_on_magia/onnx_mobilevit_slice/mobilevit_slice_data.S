/*
 * Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
 * Licensed under the Apache License, Version 2.0, see LICENSE for details.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The slice's weights, input token and golden, as one FP16 blob in L2.
 *
 * .l2_bulk lives at 0xc0000000, in the 192 MB of L2 below the program image (see
 * targets/magia_v3/link.ld). Blob and arena are both ~130 KB here and would fit
 * dataram, but keeping them where onnx_mobilevit_v2 keeps them is what makes the
 * offsets in mobilevit_slice_graph.h mean one thing.
 *
 * .incbin rather than a generated C array: the assembler resolves the path through -I,
 * so test_data has to be on the include path (the CMakeLists puts it there).
 * Regenerate the blob with: cd test_data && python3 generator.py
 */

    .section .l2_bulk, "a", @progbits
    .globl mobilevit_slice_data
    .balign 4
mobilevit_slice_data:
    .incbin "mobilevit_slice_data.bin"
    .globl mobilevit_slice_data_end
mobilevit_slice_data_end:
    .size mobilevit_slice_data, . - mobilevit_slice_data
