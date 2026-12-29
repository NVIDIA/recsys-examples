# PaddedBufferView and FlatTablesView: passing table layout to row kernels and optimizer kernels

Status: steps 1-5 of section 5 are written, not yet compiled or run (no GPU on the dev box; verification is one pass on EOS at the end). Step 6 waits for PR #506 to land. Prerequisite, done: the Python `MixedDimBuffers` (`dynamicemb/state/mixed_dim_buffers.py`) is the single owner of the per-table value buffers and of their dims and pointers, and every row read and write goes through it.

## 1. Problem

Every kernel that works on tables of different embedding dimensions needs the same group of parameters:

| Parameter | Meaning |
|---|---|
| `table_ptrs` | base address of each table's value buffer (int64, on the device) |
| `table_value_dims` | width of one row of each table (embedding + optimizer state) |
| `table_emb_dims` | embedding width of each table |
| `max_emb_dim` | the widest embedding (where the optimizer state starts in a padded row) |
| `all_dims_vec4` | whether every dim is a multiple of 4 (picks the vec4 kernel) |
| `table_dtype` | element type of the buffers (only the flat optimizers took it, as an `int64_t` enum) |

These were passed one by one:

- `dynamic_emb_op.cu`: `load_from_flat_table_{contiguous,emb,value}`, `store_to_flat_table_{contiguous,value}`, two `_impl` functions and four kernels; about 60 occurrences.
- `optimizer.cu`: five `{sgd,adam,adagrad,rowwise_adagrad,ftrl}_update_for_flat_table` entries of 9 to 14 parameters each, plus their launchers and kernels; about 74 occurrences. `optimizer_kernel.cuh`: 14.
- five `{sgd,adam,adagrad,rowwise_adagrad,ftrl}_update_for_padded_buffer` entries, with `table_emb_dims, emb_dim, value_dim, all_dims_vec4`.
- Python's `BaseDynamicEmbeddingOptimizer.fused_update_for_flat_table` / `update_for_padded_buffer` and its five subclasses forwarded all of it unchanged.

Consequences: the order is easy to get wrong (four neighbouring `at::Tensor` / `int64_t` parameters of the same types, so the compiler says nothing); every entry repeats its own `TORCH_CHECK`s; `table_dtype` is an integer the caller has to convert with `torch_to_dyn_emb`; adding a kernel or an optimizer means copying the whole group once more.

## 2. Goals and non-goals

Goals:

1. Kernels and entry points take one view instead of five or six loose parameters.
2. Validation (CUDA, dtype, matching lengths) lives in one place.
3. A view never goes stale: a buffer growing does not require holders to refetch anything.
4. One design serves the flat path (needs pointers) and the padded path (needs only dims; an external storage takes this path and has no pointers).

Non-goals: no change to what the kernels compute; no change to the key map or score code; no change to the `Storage` interface.

## 3. Design

Two layers: two PODs on the device side, passed to kernels; two classes on the host side, which hold the tensors, validate, and are exposed to Python. Each POD pairs with one view, and no POD field can be empty.

### 3.1 Device side: `PaddedBufferParams` and `FlatTablesParams`

```cpp
// src/state/mixed_dim_params.cuh (no torch dependency; kernel headers include it directly)
// The two view classes are in src/state/mixed_dim_view.h.
struct PaddedBufferParams {          // padded kernels: values is [n, max_value_dim]
  int64_t const *emb_dims;           // [num_tables]
  int64_t max_emb_dim;               // where the optimizer state starts in a row
  int64_t max_value_dim;             // row stride of values
};

struct FlatTablesParams {            // flat kernels: read and write each table's own buffer
  int64_t const *ptrs;               // [num_tables], base address of each table's buffer
  int64_t const *value_dims;         // [num_tables]
  int64_t const *emb_dims;           // [num_tables]
  int64_t max_emb_dim;
  int64_t max_value_dim;
};
```

Both are passed to kernels by value, a few tens of bytes, far below the kernel parameter limit. `all_dims_vec4` is not in them: it picks which kernel to launch, which is a host-side dispatch decision the kernel never reads. Nor is the element type: it is a template parameter the host dispatches on.

A flat kernel's `(table_ptrs, table_value_dims, table_emb_dims, max_emb_dim)` becomes one `FlatTablesParams`; a padded kernel's `(table_emb_dims, max_emb_dim, value_stride)` becomes one `PaddedBufferParams`.

### 3.2 Host side: `PaddedBufferView` and `FlatTablesView`

Two independent types (no inheritance), named for what they are used for, each with exactly one valid state:

```cpp
// Padded path: values is a [n, max_value_dim] per-batch tensor; only the per-table dims.
class PaddedBufferView {
 public:
  PaddedBufferView(at::Tensor emb_dims, int64_t max_emb_dim, int64_t max_value_dim,
                   bool all_dims_vec4);
  PaddedBufferParams params() const;
  bool all_dims_vec4() const;
};

// Flat path: reads and writes each table's own buffer, so it needs the pointers;
// it carries the padded widths too (load_to_padded needs them).
class FlatTablesView {
 public:
  FlatTablesView(at::Tensor ptrs, at::Tensor value_dims, at::Tensor emb_dims,
                 int64_t max_emb_dim, int64_t max_value_dim, bool all_dims_vec4,
                 at::ScalarType dtype);
  FlatTablesParams params() const;
  bool all_dims_vec4() const;
  // The storage type of the embedding part of a row; replaces the int64 `table_dtype`.
  // An fp8 table is Float8_e4m3fn, meaning dyn_fp8_t (codes scaled by 256). The
  // constructor maps it to a DataType with the same mapping as get_data_type. The type
  // of the optimizer-state part is not decided here (see state_dtype).
  at::ScalarType dtype() const;
};
```

- The ×256 encoding and decoding of fp8 stays in Python (`encode_table_values` / `decode_table_values`); a view only dispatches kernels by type.
- Both classes hold only `at::Tensor`s (reference counted) and a few scalars; they copy no data.
- Constructors check only what needs no device synchronization: dtype, device, contiguity, matching lengths. That `max_emb_dim` covers `emb_dims` and that `all_dims_vec4` is right is the constructor caller's to guarantee.
- A padded optimizer entry takes a `PaddedBufferView`, and its dtype comes from the `values` tensor. A flat read/write or flat optimizer entry takes a `FlatTablesView`.

### 3.3 Built on demand by `MixedDimBuffers`

`MixedDimBuffers` is the only place that holds the data (the `ptrs`, `emb_dims` and `value_dims` tensors and the scalars). It offers two methods, each building a view from its current state on every call:

- `padded_buffer_view(copy_mode=CopyMode.VALUE)` -> `PaddedBufferView`. For `CopyMode.EMBEDDING` the view has `max_value_dim == max_emb_dim`: the rows `load_to_padded(EMBEDDING)` returns carry no optimizer state.
- `flat_tables_view()` -> `FlatTablesView`

`max_value_dim` is the width of a padded row, `max_emb_dim + max(value_dim - emb_dim)`: the embedding padded to `max_emb_dim`, then the widest optimizer state. It is not `max(value_dims)` in general; the two agree when the table with the widest embedding also has the widest state, which holds for every optimizer's state width, so the tables the factory builds are unchanged. The constructor rejects a value dim narrower than its embedding.

So no long-lived view object exists, and the Python `BuffersView` dataclass is gone. A view never outlives the buffers it was built from, and its correctness does not depend on `grow_to` refreshing `ptrs` in place (it does, with `copy_`, and that stays true). Constructing a pybind object per call costs a little; it should be far below a kernel launch. If measurement says otherwise, caching is safe because `ptrs` is refreshed in place.

An external storage has no `MixedDimBuffers`; its `PaddedBufferView` comes from the `Storage` dims methods. Where that interface lives is decided later (see section 7).

### 3.4 pybind

```cpp
py::class_<PaddedBufferView>(m, "PaddedBufferView")
    .def(py::init<at::Tensor, int64_t, int64_t, bool>(), py::arg("emb_dims"),
         py::arg("max_emb_dim"), py::arg("max_value_dim"), py::arg("all_dims_vec4"));
py::class_<FlatTablesView>(m, "FlatTablesView")
    .def(py::init<at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, bool,
                  at::ScalarType>(), ...);
```

The view classes are registered before the functions that take them (`bind_mixed_dim_view` is called first in `module_bind.cu`).

### 3.5 Python side: `PaddedBuffer`

The padded path has a per-batch tensor, `values`, `[n, max_value_dim]`; what describes it is the `PaddedBufferView`. `PaddedBuffer` (`dynamicemb/state/mixed_dim_buffers.py`) is the two together, and the one place that knows where the parts of a row are:

```python
@dataclass(frozen=True)
class PaddedBuffer:
    values: torch.Tensor          # [n, view.max_value_dim], checked on construction
    view: PaddedBufferView
    @classmethod
    def empty(cls, view, num_rows, dtype, device) -> "PaddedBuffer": ...
    max_emb_dim, max_value_dim, has_state    # has_state: max_value_dim != max_emb_dim
    def emb(self)   # values[:, :max_emb_dim], a writable view
    def state(self) # values[:, max_emb_dim:], a writable view
```

- For new cache rows, `create_initialized_rows` uses the cached `buffers.padded_buffer_view()` and `buffers.dtype` to allocate a `PaddedBuffer`. The initializer fills the embeddings and the supplied optimizer resets any state.
- Resetting the optimizer state is not a method of `PaddedBuffer`: each caller does `if buf.has_state: optimizer.reset_optimizer_states(buf.state(), [indices=...], emb_dims=view.emb_dims[table_ids])`.
- HBM-direct prefetch and forward use `padded_view_for_storage(storage)` in `state/mixed_dim_buffers.py` to build the view from `storage.embedding_dims(on_device=True)`, `max_embedding_dim()`, `max_value_dim()` and `all_dims_vec4()`.

`find` of our own storages (`DynamicEmbStorage`, `HybridStorage`) returns the found rows as a `PaddedBuffer`: the padding was always there, hidden in the shape. They, and `DynamicEmbCache`, no longer inherit from `Storage` / `Cache`, which now name only the interface of an external store, whose `find` still returns a tensor. A caller that takes either kind reads the rows through `padded_values(rows)` (`PaddedBuffer` -> `.values`, a tensor as it is) or wraps a tensor in a `PaddedBuffer` with its own view (the generic forward).

## 4. Entry point signatures

The view is the first parameter (it says which tables to operate on, like `self`), matching the receiver-first order of `state.buffers.load(...)` in Python.

```cpp
// Row reads and writes
void load_from_flat_table_emb(const FlatTablesView &view, at::Tensor indices,
                              at::Tensor table_ids, at::Tensor output,
                              c10::optional<at::Tensor> entry_of_row,
                              c10::optional<at::Tensor> out_row, int max_blocks,
                              bool zero_missing = false);
void store_to_flat_table_value(const FlatTablesView &view, at::Tensor indices,
                               at::Tensor table_ids, at::Tensor input);
// Optimizers (flat)
void adam_update_for_flat_table(const FlatTablesView &view, at::Tensor grads,
                                at::Tensor indices, at::Tensor table_ids,
                                float lr, float beta1, float beta2, float eps,
                                float weight_decay, uint32_t iter_num);
// Optimizers (padded): only a PaddedBufferView
void adam_update_for_padded_buffer(const PaddedBufferView &view, at::Tensor grads,
                                   at::Tensor values, at::Tensor table_ids,
                                   float lr, float beta1, float beta2, float eps,
                                   float weight_decay, uint32_t iter_num);
```

- Partial gathers skip negative indices to preserve rows written by another pass. The HBM-direct forward sets `zero_missing` so an unplaced key produces zeros even in a reused output buffer. Admission rejections still receive their configured initializer.
- A flat optimizer's `max_emb_dim`, `all_dims_vec4` and `table_dtype` all come from the view and are no longer passed separately.
- A padded optimizer's `emb_dim` (that is, `max_emb_dim`, where the optimizer state starts), `value_dim` (that is, `max_value_dim`, the row stride of `values`) and `all_dims_vec4` all come from the `PaddedBufferView`. The entry checks `values.dim() == 2`, `values.stride(1) == 1` and `values.stride(0) == view.max_value_dim`, and raises if any fails (host-side shape only, no synchronization). The dtype is that of the `values` tensor.
- A `PaddedBufferView` must have `emb_dims`; the kernels' former `table_emb_dims == nullptr` ("every row has the same dim") fallback is gone. It can come back when a caller needs it.
- `rowwise_adagrad`'s extra `state_dtype` stays a separate parameter: it is the precision of the optimizer state, not part of the buffer layout.

The Python optimizer interface becomes:

```python
def fused_update_for_flat_table(self, view, grads, indices, table_ids) -> None
def update_for_padded_buffer(self, view, grads, values, table_ids) -> None
```

## 5. Migration steps

One-shot replacement, no old overloads kept: each family of entry points (row I/O, flat optimizers, padded optimizers) is changed in one step, together with its Python call sites and every test that calls the extension directly. Each step compiles and verifies on its own.

1. **Add the two views.** `mixed_dim_params.cuh` and `mixed_dim_view.h` / `.cu` under `src/state/`: the `PaddedBufferView` / `FlatTablesView` classes, the two Params structs and the pybind. No existing entry point changes. Tests: construction, validation branches, `params()`.
2. **Row I/O.** The seven entry points of `dynamic_emb_op.cu` and their kernels take a `FlatTablesView`. `MixedDimBuffers` gains `flat_tables_view()` / `padded_buffer_view()` and its row I/O uses them. Only `MixedDimBuffers` calls these seven extension functions from Python (no test calls them directly), so it is the only call site. The `BuffersView` dataclass is deleted in this step (nothing used it).
3. **Optimizers.** The five flat and five padded entry points and their kernels change signature (flat takes a `FlatTablesView`, padded a `PaddedBufferView`, the view first). The padded kernels' `table_emb_dims == nullptr` branch is deleted, and the padded entries check `values.stride(0) == view.max_value_dim` and `values.stride(1) == 1`. The Python optimizer interface becomes `(view, grads, indices, table_ids)` / `(view, grads, values, table_ids)`. In `batched_dynamicemb_function.py` the flat path uses `state.buffers.flat_tables_view()` and the padded path builds a `PaddedBufferView` at the call site from `storage.embedding_dims(on_device=True)` and friends (step 4 moves this into `padded_view_for_storage(storage)`). The tests that call the extension directly (`test_padded_buffer_optimizer.py`, `test_optimizer_row_offsets.py`, `test_ftrl_optimizer.py`, `test_fp8_table_storage.py`, `test_rowwise_adagrad_state_precision.py`) and the one that spies on the optimizer methods (`test_batched_dynamic_embedding_tables_v2.py`) change with it.
4. **`PaddedBuffer`.** Replaces the loose `max_emb_dim, max_val_dim` and the hand-written slicing in `batched_dynamicemb_function.py` and `nine_cache_path.py` (section 3.5). The padded path's view is built once per batch.
5. **`find` returns `PaddedBuffer`.** In our own storages (`DynamicEmbStorage`, `HybridStorage`), with the `Storage` / `Cache` bases dropped. Every caller of `find` that can be given an external store is updated: `_lookup_next_tier`, the two eval lookups, the generic forward and the NINE prefetch. The `Storage` interface and external stores are unchanged.
6. **Cache.** PR #506's `cache.cu` uses the views directly instead of spelling out the parameters again. This waits until the PR lands on this branch.

Verification: the kernels compute the same thing, and there is no binary holding old and new side by side, so the criterion is that the existing tests pass before and after; then `unit_test.sh` groups `fwd_bwd` and `load_dump`.

## 6. Risks

- **Recompilation**: `optimizer.cu` and `dynamic_emb_op.cu` are large, and a full rebuild takes about 5 minutes. There is no GPU on the dev box, so every verification goes through EOS.
- **Blast radius of a one-shot replacement**: each step changes the entry points, the call sites and the tests together, so a failure has no old entry point to compare against. The steps are kept small (row I/O, flat optimizers and padded optimizers can be committed separately) and the existing tests are the backstop.
- **Code that calls the extension directly**: some tests bypass the Python optimizer and call the extension functions. They must change in the same step as their entry points, or collection or compilation fails.
- **View lifetime**: a view holds tensor references and is built on every call by `MixedDimBuffers`; callers should not hold one long (the buffers themselves stay `MixedDimBuffers`' responsibility).
- **New padded-buffer stride check**: callers must pass a `values` whose rows are exactly `max_value_dim` apart. The one existing caller does (`ctx.unique_values` is created as `[n, max_val_dim]` and contiguous), but only a GPU run confirms it.
- **Two kinds of `find` result**: our storages return a `PaddedBuffer`, an external store a tensor, so each caller that takes either must unwrap or wrap it. A missed caller fails at run time, not at import (the NINE prefetch was one, and is fixed). Making `Storage.find` itself return a `PaddedBuffer` would end this, at the price of changing the interface external stores implement.
- **Padded width**: `max_value_dim` once was `max(value_dims)`, which is too narrow for dims like `(4, 8)` with value dims `(12, 8)` (table 0 needs 8 + 8 columns); it is now computed as in section 3.3.
- **JIT / fatbin**: the evict kernels in `src/jit` do not use this group of parameters and are unaffected.

## 7. Decisions and open items

Decided:

- `PaddedBufferView` and `FlatTablesView` are two independent types (no inheritance, no optional members), built on demand by `MixedDimBuffers`; on the device side they pair with `PaddedBufferParams` / `FlatTablesParams`.
- A host-side view is built (not just a POD); the C++ replacement is one-shot, with no old overloads.
- The view is the first parameter, like the receiver in Python.
- `all_dims_vec4` is passed in by the constructor's caller (computed in one place, `MixedDimBuffers`); a view does no device-to-host synchronization.
- `PaddedBuffer` is `values` plus its `PaddedBufferView`, a per-batch object, in `mixed_dim_buffers.py`; it holds no optimizer reset (callers do it).
- `find` of our own storages returns a `PaddedBuffer`; `Storage` and external stores keep the tensor, and our classes no longer inherit from `Storage` / `Cache`. `insert` still takes a tensor.
- pybind accepts `at::ScalarType` directly (`VMMTensor`'s constructor already takes `torch::Dtype`), so there is no need to fall back to an integer enum.

Open:

1. The optimizers' `table_ids`: whether to fold it into some "batch" object. For now it stays as is, paired with the rows (`(rows, table_ids)`).
2. Whether `Storage.find` (the external interface) should also return a `PaddedBuffer`, so that no caller has to tell the two results apart. It changes what every external store implements.
