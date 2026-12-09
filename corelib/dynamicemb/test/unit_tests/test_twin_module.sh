set -e

suite=test/unit_tests/test_twin_module.py
gpu_count=$(python -c 'import torch; print(torch.cuda.device_count())')
# Prefetch compares the stock TorchRec pipelines. The hierarchical rerun
# selects its own twin cases through hier_switch.
suite_filter=()
if [[ ${DYNAMICEMB_TEST_OUTPUT_DIST:-} == hierarchical ]]; then
  suite_filter=(-k 'not test_twin_prefetch_pipeline')
fi
torchrun --nproc_per_node=1 -m pytest -svv "$suite" "${suite_filter[@]}"
if [[ ${DYNAMICEMB_TEST_OUTPUT_DIST:-} != hierarchical && "$gpu_count" -ge 2 ]]; then
  torchrun --nproc_per_node=2 -m pytest -svv "$suite::test_twin_prefetch_pipeline"
fi
torchrun --nproc_per_node=8 -m pytest -svv "$suite" "${suite_filter[@]}"
