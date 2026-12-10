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

"""What the frequency admitter hands back in ``frequencies``.

``frequencies`` comes in as this batch's increment and goes back as each key's
running total, which a table that evicts by LFU takes as the admitted key's score.
"""

import pytest
import torch
from dynamicemb import FrequencyAdmissionStrategy, KVCounter

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the counter lives on the GPU"
)


def _admitter(threshold):
    strategy = FrequencyAdmissionStrategy(
        threshold=threshold, counter=KVCounter(capacity=1024)
    )
    return FrequencyAdmissionStrategy.create_admitter([strategy], torch.device("cuda"))


def _tensor(values, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype, device="cuda")


@pytest.mark.parametrize("deterministic", [False, True])
def test_the_frequencies_given_come_back_as_running_totals(monkeypatch, deterministic):
    if deterministic:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    admitter = _admitter(threshold=3)
    keys, table_ids = _tensor([2, 1, 4, 3]), _tensor([0, 0, 0, 0])

    frequencies = _tensor([1, 2, 3, 5])
    admitted = admitter.admit(keys, table_ids, frequencies)
    # Nothing was waiting yet: the totals are the increments.
    assert admitted.tolist() == [False, False, True, True]
    assert frequencies.tolist() == [1, 2, 3, 5]

    # The last two keys were admitted; the first two kept their counts.
    frequencies = _tensor([1, 1, 1, 1])
    admitted = admitter.admit(keys, table_ids, frequencies)
    assert frequencies.tolist() == [2, 3, 1, 1]
    assert admitted.tolist() == [False, True, False, False]


def test_without_frequencies_each_key_counts_once_and_nothing_is_handed_back():
    admitter = _admitter(threshold=2)
    keys, table_ids = _tensor([1, 2]), _tensor([0, 0])
    assert admitter.admit(keys, table_ids).tolist() == [False, False]
    assert admitter.admit(keys, table_ids).tolist() == [True, True]


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_masked_frequency_admission_updates_only_the_candidates(dtype):
    admitter = _admitter(threshold=3)
    keys = _tensor([1, 2, -5, 4]).view(dtype)
    table_ids = torch.zeros_like(keys, dtype=torch.int64)
    eligible = _tensor([True, False, True, False], dtype=torch.bool)
    frequencies = _tensor([2, 3, 3, 3])

    admitted, _ = admitter._admit_masked(keys, table_ids, eligible, frequencies)
    assert admitted.tolist() == [False, False, True, False]

    # Key 1 was waiting, key 2 and 4 were skipped, and key -5 was erased
    # from the counter after it was admitted.
    admitted, totals = admitter._admit_masked(
        keys, table_ids, torch.ones_like(eligible), None
    )
    assert totals.tolist() == [3, 1, 1, 1]
    assert admitted.tolist() == [True, False, False, False]
