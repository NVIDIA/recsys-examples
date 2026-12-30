# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Exchange cache rows and initialize fresh rows on the caller's stream."""

from typing import Optional

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.lookup.initialization import InitializationPlan, create_initialized_rows
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.exchange import ExchangePlan, RowExchange


class PrefetchExecutor:
    def __init__(
        self,
        row_exchange: RowExchange,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
    ):
        self.row_exchange = row_exchange
        self.cache = row_exchange.cache
        self.initializer = initializer
        self.optimizer = optimizer

    @classmethod
    def for_inclusive(cls, cache, storage, initializer, optimizer):
        return cls(
            RowExchange(storage._state.buffers, cache._state.buffers), initializer, optimizer
        )

    def submit(self, *, exchange: ExchangePlan, initialization: Optional[InitializationPlan]):
        with torch.cuda.nvtx.range("op:exchange_rows"):
            self.row_exchange.submit(exchange)
        if initialization is not None:
            self.initialize_cache_rows(initialization)

    def initialize_cache_rows(self, plan: InitializationPlan) -> None:
        with torch.cuda.nvtx.range("op:initialize_cache_rows"):
            rows = create_initialized_rows(
                self.cache, self.initializer, self.optimizer, plan.keys, plan.table_ids
            )
            self.cache.store_from_padded(plan.cache_slots, plan.table_ids, rows.values)
