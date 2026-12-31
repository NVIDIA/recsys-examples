#!/bin/bash 
set -e

pytest test/unit_tests/table_operation/test_table_operation.py -s
pytest test/unit_tests/table_operation/test_storage_placement.py -s
pytest test/unit_tests/table_operation/test_counter_placement.py -s
pytest test/unit_tests/table_operation/test_cache_placement.py -s
pytest test/unit_tests/table_operation/test_ordered_cache_placement.py -s
pytest test/unit_tests/table_operation/test_ordered_rehash.py -s
pytest test/unit_tests/table_operation/test_storage_lookup.py -s
pytest test/unit_tests/table_operation/test_ranked_cache_victims.py -s
pytest test/unit_tests/table_operation/test_sorted_cache_lookup.py -s

pytest test/unit_tests/table_operation/test_lru_lfu.py -s

pytest test/unit_tests/table_operation/test_multitable_ref_counter.py -s

torchrun --nproc_per_node=1 -m pytest test/unit_tests/table_operation/test_table_dump_load.py -s
torchrun --nproc_per_node=8 -m pytest test/unit_tests/table_operation/test_table_dump_load.py -s
