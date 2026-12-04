#!/bin/bash
set -e

torchrun --nnodes 1 --nproc_per_node 1 \
  -m pytest -svv ./test/unit_tests/test_prefetch_pipeline.py "$@"

if [ "$(python -c 'import torch; print(torch.cuda.device_count())')" -ge 2 ]; then
  torchrun --nnodes 1 --nproc_per_node 2 \
    -m pytest -svv ./test/unit_tests/test_prefetch_pipeline.py "$@"
fi
