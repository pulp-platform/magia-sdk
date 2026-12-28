# Copyright 2025-2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Alberto Dequino <alberto.dequino@unibo.it>
add_subdirectory(hello_world)
add_subdirectory(fsync)
add_subdirectory(matmul)
add_subdirectory(idma)
add_subdirectory(l2_big)
#add_subdirectory(flatatt)
if(TILES STREQUAL "8")
    add_subdirectory(gemm/via_l2)
endif()
# add_subdirectory(brah)
add_subdirectory(gemv)
if ((CONTROL_CORE STREQUAL "CV32E40X") OR (CONTROL_CORE STREQUAL "CV32E40PX"))
    add_subdirectory(atomic)
endif ()
if (NOT CONTROL_CORE STREQUAL "CV32E40X")
    add_subdirectory(float)
endif()
add_subdirectory(gemm_playground)
add_subdirectory(alloc)
add_subdirectory(noc)
add_subdirectory(upsample_dma)
add_subdirectory(hci_arb_ctrl)
