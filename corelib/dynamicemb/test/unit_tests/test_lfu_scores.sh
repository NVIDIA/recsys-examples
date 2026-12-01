#!/bin/bash 
set -e

# Test configurations
NUM_EMBEDDING_COLLECTIONS=2
NUM_EMBEDDINGS=10000,10000,10000,10000
MULTI_HOT_SIZES=5,5,5,5
EMBEDDING_DIM=16
NUM_GPUS=(1 8)
OPTIMIZER_TYPE=("sgd" "adam" "rowwise_adagrad")
BATCH_SIZE=32
NUM_ITERATIONS=10
TOLERANCE=0.0

# HybridStorage + the generic prefetch path (no cache); see test_embedding_admission.sh
GLOBAL_HBM_BUDGET_SCALE_DEFAULT=0.25

# Cache configurations
CACHING_MODES=("False" "True")
CACHE_CAPACITY_RATIO=0.3  # 30% cache capacity to trigger evictions


DEDUP_FLAGS=("--use-index-dedup" "--no-use-index-dedup")

for dedup_flag in "${DEDUP_FLAGS[@]}"; do
  dedup_label=$( [ "$dedup_flag" = "--use-index-dedup" ] && echo "dedup" || echo "no-dedup" )

  for num_gpus in ${NUM_GPUS[@]}; do
    for optimizer_type in ${OPTIMIZER_TYPE[@]}; do
      echo ""
      echo "----------------------------------------"
      echo "Test: Storage-Only ($dedup_label) | GPUs: $num_gpus | Optimizer: $optimizer_type"
      echo "----------------------------------------"
      torchrun \
        --nnodes 1 \
        --nproc_per_node $num_gpus \
        ./test/unit_tests/test_lfu_scores.py \
        --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
        --num-embeddings $NUM_EMBEDDINGS \
        --multi-hot-sizes $MULTI_HOT_SIZES \
        --embedding-dim $EMBEDDING_DIM \
        --optimizer-type ${optimizer_type} \
        --batch-size $BATCH_SIZE \
        --num-iterations $NUM_ITERATIONS \
        --tolerance $TOLERANCE \
        $dedup_flag || exit 1
    done
  done

  for num_gpus in ${NUM_GPUS[@]}; do
    for optimizer_type in ${OPTIMIZER_TYPE[@]}; do
      echo ""
      echo "----------------------------------------"
      echo "Test: the generic prefetch path / Hybrid ($dedup_label) | GPUs: $num_gpus | Optimizer: $optimizer_type | HBM scale: $GLOBAL_HBM_BUDGET_SCALE_DEFAULT"
      echo "----------------------------------------"
      torchrun \
        --nnodes 1 \
        --nproc_per_node $num_gpus \
        ./test/unit_tests/test_lfu_scores.py \
        --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
        --num-embeddings $NUM_EMBEDDINGS \
        --multi-hot-sizes $MULTI_HOT_SIZES \
        --embedding-dim $EMBEDDING_DIM \
        --optimizer-type ${optimizer_type} \
        --batch-size $BATCH_SIZE \
        --num-iterations $NUM_ITERATIONS \
        --tolerance $TOLERANCE \
        --global-hbm-budget-scale $GLOBAL_HBM_BUDGET_SCALE_DEFAULT \
        $dedup_flag || exit 1
    done
  done

  for num_gpus in ${NUM_GPUS[@]}; do
    for optimizer_type in ${OPTIMIZER_TYPE[@]}; do
      echo ""
      echo "----------------------------------------"
      echo "Test: Cache+Storage ($dedup_label) | GPUs: $num_gpus | Optimizer: $optimizer_type | Cache Ratio: $CACHE_CAPACITY_RATIO"
      echo "----------------------------------------"
      torchrun \
        --nnodes 1 \
        --nproc_per_node $num_gpus \
        ./test/unit_tests/test_lfu_scores.py \
        --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
        --num-embeddings $NUM_EMBEDDINGS \
        --multi-hot-sizes $MULTI_HOT_SIZES \
        --embedding-dim $EMBEDDING_DIM \
        --optimizer-type ${optimizer_type} \
        --batch-size $BATCH_SIZE \
        --num-iterations $NUM_ITERATIONS \
        --tolerance $TOLERANCE \
        --caching \
        --cache-capacity-ratio $CACHE_CAPACITY_RATIO \
        $dedup_flag || exit 1
    done
  done
done


# Compound (TIMESTAMP, LFU) score: LFU tables use the compound LruLfu policy (2
# score words: timestamp + frequency). The frequency word must still equal the
# true access count, proving the extra timestamp word does not corrupt LFU. Only
# the storage-only (HBM_DIRECT) path supports multi-word scores; caching/Hybrid is
# a follow-up, so this section is storage-only.
for dedup_flag in "${DEDUP_FLAGS[@]}"; do
  dedup_label=$( [ "$dedup_flag" = "--use-index-dedup" ] && echo "dedup" || echo "no-dedup" )
  for num_gpus in ${NUM_GPUS[@]}; do
    for optimizer_type in ${OPTIMIZER_TYPE[@]}; do
      echo ""
      echo "----------------------------------------"
      echo "Test: Storage-Only + compound (TIMESTAMP, LFU) ($dedup_label) | GPUs: $num_gpus | Optimizer: $optimizer_type"
      echo "----------------------------------------"
      torchrun \
        --nnodes 1 \
        --nproc_per_node $num_gpus \
        ./test/unit_tests/test_lfu_scores.py \
        --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
        --num-embeddings $NUM_EMBEDDINGS \
        --multi-hot-sizes $MULTI_HOT_SIZES \
        --embedding-dim $EMBEDDING_DIM \
        --optimizer-type ${optimizer_type} \
        --batch-size $BATCH_SIZE \
        --num-iterations $NUM_ITERATIONS \
        --tolerance $TOLERANCE \
        --lru-lfu \
        $dedup_flag || exit 1
    done
  done
done


# Mixed score strategies: one collection holds LFU tables and TIMESTAMP tables,
# with the first table not LFU. Whether frequencies are gathered for a table, and
# handed to it, follows that table's own strategy, not the first table's or the
# collection's. Only the LFU tables are validated.
for dedup_flag in "${DEDUP_FLAGS[@]}"; do
  dedup_label=$( [ "$dedup_flag" = "--use-index-dedup" ] && echo "dedup" || echo "no-dedup" )
  for num_gpus in ${NUM_GPUS[@]}; do
    echo ""
    echo "----------------------------------------"
    echo "Test: Storage-Only + mixed LFU/TIMESTAMP tables ($dedup_label) | GPUs: $num_gpus"
    echo "----------------------------------------"
    torchrun \
      --nnodes 1 \
      --nproc_per_node $num_gpus \
      ./test/unit_tests/test_lfu_scores.py \
      --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
      --num-embeddings $NUM_EMBEDDINGS \
      --multi-hot-sizes $MULTI_HOT_SIZES \
      --embedding-dim $EMBEDDING_DIM \
      --optimizer-type sgd \
      --batch-size $BATCH_SIZE \
      --num-iterations $NUM_ITERATIONS \
      --tolerance $TOLERANCE \
      --mixed-score-strategies \
      $dedup_flag || exit 1
  done
done


# int32 keys, with and without index dedup and a cache: the score must equal
# the true access count, as it does for int64 keys.
for dedup_flag in "${DEDUP_FLAGS[@]}"; do
  dedup_label=$( [ "$dedup_flag" = "--use-index-dedup" ] && echo "dedup" || echo "no-dedup" )
  for num_gpus in ${NUM_GPUS[@]}; do
    echo ""
    echo "----------------------------------------"
    echo "Test: Storage-Only + int32 keys ($dedup_label) | GPUs: $num_gpus | Optimizer: sgd"
    echo "----------------------------------------"
    torchrun \
      --nnodes 1 \
      --nproc_per_node $num_gpus \
      ./test/unit_tests/test_lfu_scores.py \
      --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
      --num-embeddings $NUM_EMBEDDINGS \
      --multi-hot-sizes $MULTI_HOT_SIZES \
      --embedding-dim $EMBEDDING_DIM \
      --optimizer-type sgd \
      --batch-size $BATCH_SIZE \
      --num-iterations $NUM_ITERATIONS \
      --tolerance $TOLERANCE \
      --key-dtype int32 \
      $dedup_flag || exit 1

    echo ""
    echo "----------------------------------------"
    echo "Test: Cache+Storage + int32 keys ($dedup_label) | GPUs: $num_gpus | Optimizer: sgd | Cache Ratio: $CACHE_CAPACITY_RATIO"
    echo "----------------------------------------"
    torchrun \
      --nnodes 1 \
      --nproc_per_node $num_gpus \
      ./test/unit_tests/test_lfu_scores.py \
      --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
      --num-embeddings $NUM_EMBEDDINGS \
      --multi-hot-sizes $MULTI_HOT_SIZES \
      --embedding-dim $EMBEDDING_DIM \
      --optimizer-type sgd \
      --batch-size $BATCH_SIZE \
      --num-iterations $NUM_ITERATIONS \
      --tolerance $TOLERANCE \
      --caching \
      --cache-capacity-ratio $CACHE_CAPACITY_RATIO \
      --key-dtype int32 \
      $dedup_flag || exit 1
  done
done


# High-frequency test: more iterations to test frequency accumulation

HIGH_FREQ_ITERATIONS=50
for caching_mode in "without-cache" "with-cache"; do
  echo ""
  echo "----------------------------------------"
  echo "Test: High Frequency ($HIGH_FREQ_ITERATIONS iters) | Mode: $caching_mode"
  echo "----------------------------------------"
  if [ "$caching_mode" = "without-cache" ]; then
    torchrun \
      --nnodes 1 \
      --nproc_per_node 1 \
      ./test/unit_tests/test_lfu_scores.py \
      --num-embedding-collections 1 \
      --num-embeddings 5000 \
      --multi-hot-sizes 3 \
      --embedding-dim $EMBEDDING_DIM \
      --optimizer-type sgd \
      --batch-size 16 \
      --num-iterations $HIGH_FREQ_ITERATIONS \
      --tolerance $TOLERANCE || exit 1
  else
    torchrun \
      --nnodes 1 \
      --nproc_per_node 1 \
      ./test/unit_tests/test_lfu_scores.py \
      --num-embedding-collections 1 \
      --num-embeddings 5000 \
      --multi-hot-sizes 3 \
      --embedding-dim $EMBEDDING_DIM \
      --optimizer-type sgd \
      --batch-size 16 \
      --num-iterations $HIGH_FREQ_ITERATIONS \
      --tolerance $TOLERANCE \
      --caching \
      --cache-capacity-ratio 0.4 || exit 1
  fi
done


EVICTION_CACHE_RATIO_1=0.08  # 2% - Very small cache
EVICTION_BATCH_SIZE_1=64     # Large batch size
EVICTION_ITERATIONS_1=25     # Many iterations

for optimizer_type in "sgd" "adam"; do
  echo ""
  echo "----------------------------------------"
  echo "Test: Ultra-small Cache | Optimizer: $optimizer_type | Cache Ratio: $EVICTION_CACHE_RATIO_1"
  echo "----------------------------------------"
  torchrun \
    --nnodes 1 \
    --nproc_per_node 1 \
    ./test/unit_tests/test_lfu_scores.py \
    --num-embedding-collections 1 \
    --num-embeddings 10000 \
    --multi-hot-sizes 5 \
    --embedding-dim $EMBEDDING_DIM \
    --optimizer-type ${optimizer_type} \
    --batch-size $EVICTION_BATCH_SIZE_1 \
    --num-iterations $EVICTION_ITERATIONS_1 \
    --tolerance $TOLERANCE \
    --caching \
    --cache-capacity-ratio $EVICTION_CACHE_RATIO_1 || exit 1
done


# Index dedup with a rank that has no keys. First, at iteration 1 rank 0 has no
# keys, on 8 GPUs. Then each collection gets a data-parallel table first, with
# no keys on rank 0: on 1 GPU that sharding is empty on every rank, on 8 GPUs on
# rank 0 only.
echo ""
echo "----------------------------------------"
echo "Test: Empty rank at iteration 1 (dedup) | GPUs: 8 | Optimizer: sgd"
echo "----------------------------------------"
torchrun \
  --nnodes 1 \
  --nproc_per_node 8 \
  ./test/unit_tests/test_lfu_scores.py \
  --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
  --num-embeddings $NUM_EMBEDDINGS \
  --multi-hot-sizes $MULTI_HOT_SIZES \
  --embedding-dim $EMBEDDING_DIM \
  --optimizer-type sgd \
  --batch-size $BATCH_SIZE \
  --num-iterations $NUM_ITERATIONS \
  --tolerance $TOLERANCE \
  --use-index-dedup \
  --empty-rank-iteration 1 || exit 1

for num_gpus in ${NUM_GPUS[@]}; do
  echo ""
  echo "----------------------------------------"
  echo "Test: Data-parallel table first, no keys on rank 0 (dedup) | GPUs: $num_gpus | Optimizer: sgd"
  echo "----------------------------------------"
  torchrun \
    --nnodes 1 \
    --nproc_per_node $num_gpus \
    ./test/unit_tests/test_lfu_scores.py \
    --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
    --num-embeddings $NUM_EMBEDDINGS \
    --multi-hot-sizes $MULTI_HOT_SIZES \
    --embedding-dim $EMBEDDING_DIM \
    --optimizer-type sgd \
    --batch-size $BATCH_SIZE \
    --num-iterations $NUM_ITERATIONS \
    --tolerance $TOLERANCE \
    --use-index-dedup \
    --data-parallel-table || exit 1
done

# Duplicate keys in multi-hot bags must contribute their full LFU frequency
# when the requester communicates just one row for each distinct key.
torchrun --nnodes 1 --nproc_per_node 2 ./test/unit_tests/test_lfu_scores.py \
  --pooled --use-index-dedup --num-embedding-collections 1 \
  --num-embeddings 10000 --multi-hot-sizes 5 --embedding-dim 16 \
  --optimizer-type sgd --batch-size 32 --num-iterations 10
