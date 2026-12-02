#!/bin/bash
set -e

CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nnodes 1 \
  --nproc_per_node 2 \
  -m pytest -svv ./test/unit_tests/test_prefetch_pipeline.py
