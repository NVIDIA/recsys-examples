# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The value rows of tables that differ in embedding dimension.

A module merges tables whose embedding dimensions (and so the widths of their rows,
with the optimizer state) differ. Each table has a buffer of its own, ``[rows, value_dim]``
for its own ``value_dim``, and the kernels that read and write rows are given the whole
set at once: the base pointers of the buffers, the dimensions of every table, the widest
of them. :class:`MixedDimBuffers` keeps those together, so nothing outside has to keep
them in step -- when a buffer grows its pointer is refreshed here.

What an optimizer or a kernel needs to know about the rows is a view made from them, on
demand, so it is never out of date: :meth:`MixedDimBuffers.flat_tables_view` for kernels that
read and write the tables' own buffers (where each table's rows are, how wide the embedding and
the whole row are, the element type), and :meth:`MixedDimBuffers.padded_buffer_view` for kernels
that work on a padded buffer (the output of ``load_to_padded``), which needs only the dimensions.
The buffers themselves know nothing of optimizers.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from dynamicemb.state.extendable_buffer import (
    DeviceExtendableBuffer,
    ExtendableBuffer,
    FixedDeviceBuffer,
    HostExtendableBuffer,
)
from dynamicemb.types import CopyMode
from dynamicemb.utils import encode_table_values
from dynamicemb_extensions import FlatTablesView, PaddedBufferView
from dynamicemb_extensions import exchange_flat_table_rows as _exchange_rows
from dynamicemb_extensions import load_from_flat_table_contiguous as _load_contiguous
from dynamicemb_extensions import load_from_flat_table_emb as _load_emb
from dynamicemb_extensions import load_from_flat_table_value as _load_value
from dynamicemb_extensions import store_to_flat_table_contiguous as _store_contiguous
from dynamicemb_extensions import store_to_flat_table_value as _store_value


@dataclass(frozen=True)
class PaddedBuffer:
    """A batch of padded rows -- the output of ``load_to_padded`` and the input of
    ``store_from_padded``, whatever tables they come from -- and the dims that describe it.

    A row is the embedding, padded to ``max_emb_dim``, followed by the optimizer state, in
    ``max_value_dim`` columns altogether; when the two widths are equal there is no state.
    ``values`` is ``[num_rows, max_value_dim]``, and ``view`` carries what is not in its
    shape: each table's own embedding dimension (``view.emb_dims``, on the device) and the
    two maxima. This is the one place that knows where the parts of a row are.

    The buffer lives for a batch; ``view`` is built from the tables' configuration and
    shared by every buffer of the batch (see ``empty``).
    """

    values: torch.Tensor
    view: PaddedBufferView

    def __post_init__(self):
        if self.values.dim() != 2 or self.values.size(1) != self.view.max_value_dim:
            raise ValueError(
                f"values must be [rows, {self.view.max_value_dim}], "
                f"not {list(self.values.shape)}"
            )

    @classmethod
    def empty(
        cls,
        view: PaddedBufferView,
        num_rows: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "PaddedBuffer":
        """Uninitialized padded rows."""
        return cls(
            torch.empty(num_rows, view.max_value_dim, dtype=dtype, device=device), view
        )

    @property
    def max_emb_dim(self) -> int:
        return self.view.max_emb_dim

    @property
    def max_value_dim(self) -> int:
        return self.view.max_value_dim

    @property
    def has_state(self) -> bool:
        return self.view.max_value_dim != self.view.max_emb_dim

    def emb(self) -> torch.Tensor:
        """The embedding columns, as a writable view."""
        return self.values[:, : self.view.max_emb_dim]

    def state(self) -> torch.Tensor:
        """The optimizer-state columns, as a writable view. Slicing, not indexing, so that
        writing to it writes to ``values``."""
        return self.values[:, self.view.max_emb_dim :]


def padded_values(rows) -> torch.Tensor:
    """The tensor of what a ``find`` returned: a ``PaddedBuffer`` from our own storages, a
    bare tensor from an external one, whose interface is the tensor."""
    return rows.values if isinstance(rows, PaddedBuffer) else rows


class MixedDimBuffers:
    """One ``[rows, value_dim]`` buffer per table, and what the row kernels need of them.

    ``kind`` says where the rows live and whether they can grow: ``"device"`` and ``"host"``
    buffers are extendable (``grow_to``), ``"fixed"`` ones are a device pool of a size
    set at construction (a cache's).
    """

    def __init__(
        self,
        emb_dims: Sequence[int],
        value_dims: Sequence[int],
        row_capacities: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        kind: str,
    ):
        if not len(emb_dims) == len(value_dims) == len(row_capacities):
            raise ValueError("one embedding dim, value dim and row count per table")
        if kind not in ("device", "host", "fixed"):
            raise ValueError(f"kind is 'device', 'host' or 'fixed', not {kind!r}")
        self.dtype = dtype
        self.device = device
        self._sequence_pdl = os.getenv("DYNAMICEMB_SEQUENCE_PDL") == "1"
        self._combined_wait = os.getenv("DYNAMICEMB_PDL_COMBINED_WAIT", "host")
        self._inplace_fresh = os.getenv("DYNAMICEMB_INPLACE_FRESH") == "1"
        self._sequence_stream = None
        self.kind = kind
        self.num_tables = len(emb_dims)

        self.emb_dims_list: List[int] = [int(d) for d in emb_dims]
        self.value_dims_list: List[int] = [int(d) for d in value_dims]
        self.max_emb_dim = max(self.emb_dims_list)
        if any(v < e for e, v in zip(self.emb_dims_list, self.value_dims_list)):
            raise ValueError("a value row is at least as wide as its embedding")
        # The width of a padded row: the embedding padded to max_emb_dim, then the widest
        # optimizer state. That is not max(value_dims) when a table with a narrow embedding
        # has a wide state (e.g. dims (4, 8), value dims (12, 8): table 0 needs 8 + 8).
        self.max_value_dim = self.max_emb_dim + max(
            v - e for e, v in zip(self.emb_dims_list, self.value_dims_list)
        )
        # Rows of every table are read in units of 4 elements when all of them allow it.
        self.all_dims_vec4 = all(d % 4 == 0 for d in self.emb_dims_list) and all(
            v % 4 == 0 for v in self.value_dims_list
        )
        # The dims as the kernels take them: on the device, and one copy on the host.
        self.emb_dims = torch.tensor(
            self.emb_dims_list, dtype=torch.int64, device=device
        )
        self.emb_dims_host = torch.tensor(self.emb_dims_list, dtype=torch.int64)
        self.value_dims = torch.tensor(
            self.value_dims_list, dtype=torch.int64, device=device
        )

        make = {
            "device": DeviceExtendableBuffer,
            "host": HostExtendableBuffer,
            "fixed": FixedDeviceBuffer,
        }[kind]
        self._buffers: List[ExtendableBuffer] = [
            make((int(rows), vd), dtype, device)
            for rows, vd in zip(row_capacities, self.value_dims_list)
        ]
        self._ptrs = self._base_pointers()
        self._host_read = (
            os.getenv("DYNAMICEMB_HOST_READ", "auto") if kind == "host" else "gpu"
        )
        if self._host_read not in ("auto", "gpu", "cpu"):
            raise ValueError("DYNAMICEMB_HOST_READ must be auto, gpu or cpu")
        self._host_reader = None
        self._reader_cache = None
        self._refill_stream = None
        self._separate_refill = (
            kind == "host" and os.getenv("DYNAMICEMB_PREFETCH_REFILL_STREAM") == "1"
        )
        self._background_writeback = (
            kind == "host" and os.getenv("DYNAMICEMB_BACKGROUND_WRITEBACK") == "1"
        )
        self._writeback_executor = None
        self._pending_writeback = None
        self._flat_view = self._make_flat_view()
        self._writeback_tables = self._mapped_writeback_tables()
        # Only the dims decide a padded buffer's view, and a growth leaves them alone.
        self._padded_views = {
            mode: self._make_padded_view(mode)
            for mode in (CopyMode.VALUE, CopyMode.EMBEDDING)
        }

    # -- views --------------------------------------------------------------

    def _await_writeback(self):
        pending = self._pending_writeback
        if pending is not None:
            pending.result()
            if self._pending_writeback is pending:
                self._pending_writeback = None

    def _submit_writeback(self, finish):
        # Placement holds the table gate. Its exchange already joined the
        # preceding job before it could read or recycle any backing row.
        if self._writeback_executor is None:
            self._writeback_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="dynamicemb-writeback"
            )
        self._pending_writeback = self._writeback_executor.submit(
            self._run_writeback, finish
        )

    def _run_writeback(self, finish):
        # The bound method owns the HostVMMTensor mappings until native I/O ends.
        finish()

    def _expose_backing(self):
        # Callers can retain a tensor/view and use it after a later exchange.
        # Once exported, its accesses no longer all pass through this object.
        self._background_writeback = False
        self._await_writeback()

    @property
    def ptrs(self):
        self._expose_backing()
        return self._ptrs

    def _row_io_view(self):
        if self._pending_writeback is not None:
            self._await_writeback()
        return self._flat_view

    def flat_tables_view(self) -> FlatTablesView:
        """The tables' own buffers as the kernels take them. A row is the embedding
        (``emb_dims[t]`` wide for table ``t``) followed by the optimizer state, ``value_dims[t]``
        wide in all. Built at construction and again whenever a buffer grows (``grow_to``),
        so it always holds the current pointers; ``ptrs`` is also refreshed in place, so a
        view taken before a growth sees the new pointers too."""
        self._expose_backing()
        return self._flat_view

    def _make_flat_view(self) -> FlatTablesView:
        return FlatTablesView(
            self._ptrs,
            self.value_dims,
            self.emb_dims,
            self.max_emb_dim,
            self.max_value_dim,
            self.all_dims_vec4,
            self.dtype,
        )

    def padded_buffer_view(
        self, copy_mode: CopyMode = CopyMode.VALUE
    ) -> PaddedBufferView:
        """A padded buffer of these tables, seen by the dimensions alone: what
        ``load_to_padded`` returns for ``copy_mode``. For ``CopyMode.VALUE`` that is
        ``[n, max_value_dim]`` rows, each the embedding padded to ``max_emb_dim`` and
        followed by the optimizer state; for ``CopyMode.EMBEDDING`` the embedding alone,
        ``[n, max_emb_dim]``, which is a buffer without optimizer state. Built at
        construction: the dims do not change when a buffer grows."""
        return self._padded_views[copy_mode]

    def _make_padded_view(self, copy_mode: CopyMode) -> PaddedBufferView:
        max_value_dim = (
            self.max_emb_dim if copy_mode == CopyMode.EMBEDDING else self.max_value_dim
        )
        return PaddedBufferView(
            self.emb_dims, self.max_emb_dim, max_value_dim, self.all_dims_vec4
        )

    def _mapped_writeback_tables(self) -> List[torch.Tensor]:
        # With uniform dimensions the physical rows match the padded payload.
        if (
            self.kind != "host"
            or len(set(self.emb_dims_list)) != 1
            or len(set(self.value_dims_list)) != 1
        ):
            return []
        mode = os.environ.get("DYNAMICEMB_HOST_WRITEBACK", "auto")
        if mode not in ("auto", "0", "1"):
            raise ValueError("DYNAMICEMB_HOST_WRITEBACK must be auto, 0 or 1")
        row_bytes = self.max_value_dim * self.dtype.itemsize
        if mode == "0" or (mode == "auto" and row_bytes > 512):
            return []
        return [buffer.tensor() for buffer in self._buffers]

    def refill_stream(self):
        if self._separate_refill and not torch.cuda.is_current_stream_capturing():
            if self._refill_stream is None:
                self._refill_stream = torch.cuda.Stream(device=self.device)
            return self._refill_stream
        return None

    def _reader_for(self, cache, num_reads, read_ahead):
        if self._host_read == "gpu" or self.kind != "host" or not cache.on_device:
            return None
        width = self.max_value_dim * self.dtype.itemsize
        if self._host_read == "auto" and not (
            read_ahead
            and self._separate_refill
            and self._background_writeback
            and self._writeback_tables
            and self.dtype == torch.float32
            and self.max_emb_dim == self.max_value_dim == 128
        ):
            return None
        if (
            num_reads * width < (8 << 20)
            or width % 16
            or not can_exchange_rows(self, cache)
            or len(set(self.emb_dims_list)) != 1
            or len(set(self.value_dims_list)) != 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        if self._reader_cache != (cache, cache._flat_view):
            from dynamicemb.state.host_read import make_reader

            self._host_reader = make_reader(self, cache)
            self._reader_cache = (cache, cache._flat_view)
        return self._host_reader

    def _base_pointers(self) -> torch.Tensor:
        return torch.tensor(
            [b.tensor().data_ptr() for b in self._buffers],
            dtype=torch.int64,
            device=self.device,
        )

    def _on_device_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Row numbers as the kernels take them; a key map hands them back on the
        host after a dump."""
        return rows.to(device=self.device, dtype=torch.int64)

    @property
    def on_device(self) -> bool:
        return self._buffers[0].is_device_buffer()

    def tensor(self, table: int) -> torch.Tensor:
        self._expose_backing()
        return self._buffers[table].tensor()

    def num_rows(self, table: int) -> int:
        return self._buffers[table].shape[0]

    def num_bytes(self, table: int) -> int:
        """The size of a table's buffer in bytes, rows and optimizer state both."""
        return self._buffers[table].num_bytes()

    def grow_to(self, table: int, num_rows: int) -> bool:
        """Grow a table's buffer to at least ``num_rows`` rows (a target, not an increment);
        nothing happens if it has that many. Returns whether it grew; its pointer, and with
        it ``ptrs``, is refreshed. A ``"fixed"`` buffer raises if it would have to grow.
        """
        have = self.num_rows(table)
        if num_rows <= have:
            return False
        self._await_writeback()
        self._host_reader = None
        self._reader_cache = None
        self._buffers[table].extend((num_rows - have, self.value_dims_list[table]))
        self._ptrs.copy_(self._base_pointers())
        self._flat_view = self._make_flat_view()
        if self._writeback_tables:
            self._writeback_tables[table] = self._buffers[table].tensor()
        return True

    def emb_dim(self, table: int) -> int:
        return self.emb_dims_list[table]

    def value_dim(self, table: int) -> int:
        return self.value_dims_list[table]

    # -- rows -----------------------------------------------------------------

    def load_to_padded(
        self, rows: torch.Tensor, table_ids: torch.Tensor, copy_mode: CopyMode
    ) -> torch.Tensor:
        """Rows of the given (row, table) pairs, padded to the widest table: the embedding
        only for ``CopyMode.EMBEDDING`` (``max_emb_dim`` columns), the whole value row
        otherwise (``max_value_dim`` columns). A value row is laid out as the embedding,
        padded to ``max_emb_dim``, followed by the optimizer state; columns a table does
        not use are uninitialized."""
        if copy_mode == CopyMode.EMBEDDING:
            width, kernel = self.max_emb_dim, _load_emb
        else:
            width, kernel = self.max_value_dim, _load_value
        rows = self._on_device_rows(rows)
        out = torch.empty(rows.numel(), width, dtype=self.dtype, device=self.device)
        if rows.numel() > 0:
            kernel(self._row_io_view(), rows, table_ids, out)
        return out

    def store_from_padded(
        self, rows: torch.Tensor, table_ids: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Write padded value rows (each as wide as the widest table, in the layout
        ``load_to_padded`` returns) to (row, table) pairs; only the columns a table uses are
        written."""
        if values.dim() == 1:
            values = values.unsqueeze(1)
        _store_value(
            self._row_io_view(),
            self._on_device_rows(rows),
            table_ids,
            encode_table_values(values, self.dtype),
        )

    def pad(self, table: int, values: torch.Tensor) -> torch.Tensor:
        """Value rows of one table at exactly its width, ``[n, value_dim]``, as padded rows,
        ``[n, max_value_dim]`` (the layout ``load_to_padded`` returns): the embedding in the
        first columns and the optimizer state from ``max_emb_dim`` on. The columns the table
        does not use are zero."""
        emb = self.emb_dims_list[table]
        out = values.new_zeros(values.size(0), self.max_value_dim)
        out[:, :emb] = values[:, :emb]
        out[:, self.max_emb_dim : self.max_emb_dim + values.size(1) - emb] = values[
            :, emb:
        ]
        return out

    def load(self, table: int, rows: torch.Tensor) -> torch.Tensor:
        """The whole value rows of one table at exactly its width, no padding: ``[n, value_dim]``."""
        rows = self._on_device_rows(rows)
        out = torch.empty(
            rows.numel(),
            self.value_dims_list[table],
            dtype=self.dtype,
            device=self.device,
        )
        if rows.numel() > 0:
            _load_contiguous(self._row_io_view(), rows, table, out)
        return out

    def store(self, table: int, rows: torch.Tensor, values: torch.Tensor) -> None:
        """Write the whole value rows of one table at exactly its width, ``[n, value_dim]``."""
        if rows.numel() == 0:
            return
        if values.dim() == 1:
            values = values.unsqueeze(1)
        _store_contiguous(
            self._row_io_view(),
            self._on_device_rows(rows),
            table,
            encode_table_values(values, self.dtype),
        )

    @contextmanager
    def sequence_exchange(self, sequence, *, initialize=None, initialize_pdl=None):
        """Submit the exchange, then initialize fresh slots before gathering them."""
        if sequence is not None and self._sequence_pdl:
            if initialize is None:
                yield partial(exchange_rows, sequence=sequence, pdl_sequence=True)
                return
            if initialize_pdl is not None:
                # The three launches are adjacent on the producer stream.
                # Native code selects ordinary init if no PDL exchange launches.
                yield partial(
                    exchange_rows, sequence=sequence, pdl_sequence=True,
                    prepare_sequence=initialize,
                    initialize_after_exchange_trigger=initialize_pdl,
                )
                return
            producer = torch.cuda.current_stream(self.device)
            reader = self._sequence_reader()
            reader.wait_stream(producer)  # snapshot dirty slots before recycling them
            if self._combined_wait == "before":
                try:
                    with torch.cuda.stream(reader):
                        initialize()
                finally:
                    producer.wait_stream(reader)
                yield partial(exchange_rows, sequence=sequence, pdl_sequence=True)
                return

            def prepare_sequence():
                # On the PDL path bulk is already queued. Publish fresh rows
                # before the combined gather can read any cache slot.
                with torch.cuda.stream(reader):
                    initialize()
                    ready = reader.record_event()
                if self._combined_wait == "event" or torch.cuda.is_current_stream_capturing():
                    producer.wait_event(ready)
                else:
                    ready.synchronize()

            try:
                yield partial(
                    exchange_rows, sequence=sequence, pdl_sequence=True,
                    prepare_sequence=prepare_sequence,
                )
            finally:
                producer.wait_stream(reader)
            return
        if sequence is None and initialize is None:
            yield exchange_rows
            return
        with self.gather_sequence_hits(sequence, initialize) as writebacks:
            yield partial(exchange_rows, writebacks=writebacks)

    def _sequence_reader(self):
        if self._sequence_stream is None:
            self._sequence_stream = torch.cuda.Stream(device=self.device)
            props = torch.cuda.get_device_properties(self.device)
            self._sequence_sms = props.multi_processor_count
        return self._sequence_stream

    @contextmanager
    def gather_sequence_hits(self, sequence, initialize=None):
        """Fork after the victim snapshot and rejoin before releasing the cache slots."""
        if sequence is None and initialize is None:
            yield
            return
        producer = torch.cuda.current_stream(self.device)
        reader = self._sequence_reader()
        reader.wait_stream(producer)
        writebacks = []
        try:
            yield writebacks
            with torch.cuda.stream(reader):
                if initialize is not None:
                    initialize()
                if sequence is not None:
                    slots, tids, reverse, output = sequence
                    sms = self._sequence_sms
                    max_blocks = 4 * sms if writebacks else max(1, sms // 2)
                    if initialize is not None:
                        # Measured with fresh rows on the H100, using the same cap as PDL.
                        max_blocks = 264
                    _load_emb(
                        self._row_io_view(), slots, tids, output, reverse, None, max_blocks
                    )
        finally:
            try:
                for finish in writebacks:
                    finish()
            finally:
                # Both streams must finish with these slots before the table gate opens.
                producer.wait_stream(reader)

    def gather_emb_by_entry(
        self,
        rows: torch.Tensor,
        table_ids: torch.Tensor,
        entry_of_row: torch.Tensor,
        out: torch.Tensor,
        out_rows: Optional[torch.Tensor] = None,
    ) -> None:
        """Into row ``i`` of ``out`` (``[entry_of_row.numel(), columns]``, of the buffers'
        dtype; row ``out_rows[i]`` (int32) with ``out_rows``) the embedding of row
        ``rows[entry_of_row[i]]`` of table ``table_ids[entry_of_row[i]]``. Rows whose
        index is negative are left as they are.

        This is ``load_to_padded`` (embedding only) followed by ``gather_embedding``
        over ``entry_of_row``, in one kernel and without the intermediate buffer."""
        _load_emb(self._row_io_view(), rows, table_ids, out, entry_of_row, out_rows)


def can_exchange_rows(storage: "MixedDimBuffers", cache: "MixedDimBuffers") -> bool:
    """Whether :func:`exchange_rows` can move rows between the two: the same tables,
    each row as wide in one as in the other, in the same type."""
    return (
        storage.value_dims_list == cache.value_dims_list
        and storage.emb_dims_list == cache.emb_dims_list
        and storage.dtype == cache.dtype
    )


def exchange_rows(
    storage: "MixedDimBuffers",
    cache: "MixedDimBuffers",
    read_rows: torch.Tensor,
    read_tids: torch.Tensor,
    cache_rows: torch.Tensor,
    write_rows: torch.Tensor,
    write_tids: torch.Tensor,
    write_values: torch.Tensor,
    sequence: Optional[Tuple[torch.Tensor, ...]] = None,
    *,
    host_reader=None,
    background_writeback: bool = False,
    region_bytes: Optional[int] = None,
    pdl_sequence: bool = False,
    prepare_sequence: Optional[Callable[[], None]] = None,
    initialize_after_exchange_trigger: Optional[Callable[[], None]] = None,
    writebacks: Optional[List[Callable[[], None]]] = None,
) -> None:
    """Copy ``storage`` rows ``read_rows`` into ``cache`` rows
    ``cache_rows``, and write the padded rows ``write_values`` to ``storage`` rows
    ``write_rows``. A negative row skips its entry. Both directions of the link
    to a host-resident storage run at once. Within a table, write destinations
    must be unique and disjoint from the rows being read. Omit ``region_bytes``
    to use the native 4 KiB sort region.

    A host reader gathers uniform backing rows into pinned chunks for H2D.
    The current stream joins its scatter before exposing the cache values.

    Passing ``writebacks`` defers CPU-assisted victim writeback. The caller runs
    the appended callback before reusing the backing rows.

    Placement can request background writeback of its private victim snapshot.
    The next backing value access joins that job before using the rows.

    Direct callers can also gather pinned sequence hits on the current stream by
    passing ``(slots, table_ids, reverse_indices, out)``. Negative slots skip a row.
    With ``pdl_sequence=True`` the gather can overlap the exchange on SM90+.
    Every nonnegative sequence slot must then be disjoint from the cache fill
    destinations. Its value must be ready before the gather starts. The optional
    prepare_sequence callback establishes this dependency just before its launch.
    When an exchange actually triggers PDL, initialize_after_exchange_trigger
    can replace prepare_sequence with a kernel that publishes fresh rows and
    triggers the gather. Without a bulk exchange, prepare_sequence runs normally.
    """
    background = background_writeback and storage._background_writeback
    storage_view = storage._row_io_view()  # Join any older victim writes before reading.
    if host_reader is not None:
        host_reader.submit(read_rows, read_tids, cache_rows)
        # The host reader owns the fill. The native exchange only has victims to write.
        read_rows = read_tids = cache_rows = read_rows[:0]
    try:
        finish = _exchange_rows(
            storage_view,
            cache._row_io_view(),
            storage._on_device_rows(read_rows),
            read_tids,
            cache._on_device_rows(cache_rows),
            storage._on_device_rows(write_rows),
            write_tids,
            write_values,
            *(sequence or ()),
            host_tables=storage._writeback_tables if cache.on_device else (),
            defer_host_writeback=background or writebacks is not None,
            pdl_sequence=pdl_sequence,
            **({"prepare_sequence": prepare_sequence} if prepare_sequence is not None else {}),
            **({"initialize_after_exchange_trigger": initialize_after_exchange_trigger}
               if initialize_after_exchange_trigger is not None else {}),
            **({"region_bytes": region_bytes} if region_bytes is not None else {}),
        )
    finally:
        if host_reader is not None:
            host_reader.join()
    if finish is not None:
        if writebacks is not None:
            if background:
                finish = partial(storage._submit_writeback, finish)
            writebacks.append(finish)
        else:
            storage._submit_writeback(finish)
