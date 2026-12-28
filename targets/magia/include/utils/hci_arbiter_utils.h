/*
 * Copyright (C) 2023-2024 ETH Zurich and University of Bologna and Chips-IT
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Authors: Alberto Dequino (chips-it)
 *          Luca Balboni (chips-it)
 *
 * HCI Arbiter ISA Utils
 */

#ifndef HCI_ARBITER_UTILS_H
#define HCI_ARBITER_UTILS_H

#include <stdint.h>
#include "addr_map/tile_addr_map.h"
#include "regs/tile_ctrl.h"
#include "magia_tile_utils.h"

/** @brief Address of arbiter @p a: 0 = wide vs narrow, a > 0 = wide tree node a - 1. */
static inline uint32_t hci_arb_addr(int a)
{
    return a == 0 ? HCI_ARB_CTRL : HCI_ARB_CTRL_TREE(a - 1);
}

static inline void hci_arb_high_prio(uint32_t addr)
{
    mmio32(addr) = HCI_ARB_PRIO_DEN(2);
}

static inline void hci_arb_invert_prio(uint32_t addr)
{
    mmio32(addr) = HCI_ARB_INVERT_PRIO | HCI_ARB_PRIO_DEN(2);
}

static inline void hci_arb_default_prio(uint32_t addr)
{
    mmio32(addr) = HCI_ARB_CTRL_DEFAULT;
}

static inline void hci_arb_set(uint32_t addr, uint32_t num, uint32_t den, uint32_t invert)
{
    mmio32(addr) = invert ? HCI_ARB_INVERT_PRIO | HCI_ARB_PRIO_NUM(num) | HCI_ARB_PRIO_DEN(den)
                          : HCI_ARB_PRIO_NUM(num) | HCI_ARB_PRIO_DEN(den);
}

#endif /*HCI_ARBITER_UTILS_H*/