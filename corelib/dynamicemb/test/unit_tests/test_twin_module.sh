set -e

suite=test/unit_tests/test_twin_module.py
gpu_count=$(python -c 'import torch; print(torch.cuda.device_count())')
torchrun --nproc_per_node=1 -m pytest -svv "$suite"
if [[ "$gpu_count" -ge 2 ]]; then
  torchrun --nproc_per_node=2 -m pytest -svv "$suite::test_twin_prefetch_pipeline"
fi
torchrun --nproc_per_node=8 -m pytest -svv "$suite"
