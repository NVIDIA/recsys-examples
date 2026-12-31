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

"""Bind a two-column table to a native eviction policy on its CUDA device."""

import ast
import inspect
import os
import textwrap
from functools import lru_cache

import torch
from dynamicemb_extensions import EvictionPolicy

_FATBIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fatbin")
_LEX_FATBIN = os.path.join(_FATBIN_DIR, "evict_lrulfu_lex.fatbin")
_CUSTOM_FATBIN = os.path.join(_FATBIN_DIR, "evict_lrulfu_custom.fatbin")


@lru_cache(maxsize=2)
def _read_fatbin(path: str) -> bytes:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"LruLfu evict fatbin missing: {path}. Rebuild the extension "
            "(python setup.py build_ext --inplace) so the fatbins are produced "
            "as package_data."
        )
    with open(path, "rb") as fh:
        return fh.read()


def _remap_score_function(fn, perm):
    """Return a function equivalent to *fn* but with every ``scores[c]`` (c a
    logical index) rewritten to ``scores[perm[c]]`` (physical word), so a
    user-written function (indexing in the tuple/logical order) reads the correct
    device words.

    ``scores`` is the function's first parameter. Only integer-constant subscripts
    are allowed (the static remap requires it) and must be in ``[0, len(perm))``;
    anything else raises. The check runs even when *perm* is identity."""
    # The source-level remap recompiles fn against ``fn.__globals__`` only (see
    # below), so any value captured from an enclosing scope (a factory/closure)
    # would be silently dropped and surface later as an opaque numba NameError.
    # Reject closures up front with a clear, actionable error instead.
    freevars = getattr(getattr(fn, "__code__", None), "co_freevars", ())
    if freevars:
        raise ValueError(
            f"score_function must not capture closure variables {freevars!r}: "
            f"the source-level remap only sees module globals, so captured "
            f"values are lost and numba later fails with an opaque NameError. "
            f"Inline any constants into the function body instead of using a "
            f"factory/closure."
        )
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    func = tree.body[0]
    if not isinstance(func, ast.FunctionDef) or not func.args.args:
        raise TypeError(
            "score_function must be a plain function taking " "(scores, cur_timestamp)."
        )
    func.decorator_list = []  # don't re-apply decorators when we recompile
    scores_name = func.args.args[0].arg
    n = len(perm)

    class _Remap(ast.NodeTransformer):
        def visit_Subscript(self, node):
            self.generic_visit(node)
            if isinstance(node.value, ast.Name) and node.value.id == scores_name:
                idx = node.slice
                if isinstance(idx, ast.Index):  # Python < 3.9
                    idx = idx.value
                if not (isinstance(idx, ast.Constant) and isinstance(idx.value, int)):
                    raise ValueError(
                        f"score_function must index `{scores_name}` with integer "
                        f"constants (required for the logical->physical remap)."
                    )
                c = idx.value
                if not (0 <= c < n):
                    raise IndexError(
                        f"score_function subscript {scores_name}[{c}] is out of "
                        f"range [0, {n})."
                    )
                node.slice = ast.copy_location(ast.Constant(perm[c]), node.slice)
            return node

    _Remap().visit(tree)
    ast.fix_missing_locations(tree)
    code = compile(tree, filename=f"<score_function_remap:{func.name}>", mode="exec")
    ns = dict(getattr(fn, "__globals__", {}))
    exec(code, ns)
    return ns[func.name]


@lru_cache(maxsize=None)
def _compile_score_function(fn, perm, cc):
    """Share Numba IR across devices with the same architecture and score order."""
    # Validate (constant, in-bounds subscripts) and remap logical->physical.
    remapped = _remap_score_function(fn, perm)
    try:
        from numba import cuda, types
    except ImportError as e:
        raise ImportError(
            "score_function requires numba-cuda to JIT-compile the eviction "
            "decay. Install numba-cuda, or omit score_function to use the "
            "default (frequency, older-timestamp tiebreak) evictor."
        ) from e
    # After remap, scores is indexed in PHYSICAL order (word 0 = timestamp,
    # word 1 = frequency). The return type is PINNED to float64 to match the
    # C++ `extern "C" __device__ double user_score_fn(...)` ABI: without it
    # numba infers the return type from the body, so a function that returns
    # an integer expression (e.g. `return -scores[1]`, no float() cast) would
    # compile to an integer-register return that the caller reads as junk
    # double bits -- a silent miscompile. Pinning float64 makes numba cast the
    # integer result instead. Any decay constant is baked into the body; cc
    # MUST be the device's (numba's default sm_50 is rejected by recent NVVM).
    ltoir, _ = cuda.compile(
        remapped,
        sig=types.float64(types.CPointer(types.uint64), types.uint64),
        device=True,
        output="ltoir",
        abi="c",
        abi_info={"abi_name": "user_score_fn"},
        cc=cc,
    )
    return bytes(ltoir)


def make_eviction_policy(score_strategy=None, score_function=None, *, device=None):
    """Bind once per table. Only a custom callback needs Numba and the LTO image."""
    with torch.cuda.device(
        device if device is not None else torch.cuda.current_device()
    ):
        if score_function is None:
            return EvictionPolicy(_read_fatbin(_LEX_FATBIN))

        from dynamicemb.score.strategy import score_dump_permutation

        perm = tuple(score_dump_permutation(score_strategy))
        ir = _compile_score_function(
            score_function, perm, torch.cuda.get_device_capability()
        )
        return EvictionPolicy(_read_fatbin(_CUSTOM_FATBIN), ir)
