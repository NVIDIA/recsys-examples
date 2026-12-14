#pragma once

#include <memory>
#include <vector>
#include <ATen/ATen.h>

namespace kvcache_manager {

class IKVCacheRuntime {
public:
    IKVCacheRuntime() = default;
    virtual ~IKVCacheRuntime() = default;
    // Commits the calling thread's request after the model's last KV-cache
    // write; a request that allocated and never committed is rolled back.
    virtual void commit_request() {}
    virtual void shutdown_runtime() {}

    virtual std::vector<at::Tensor> lookup_kvcache(
        at::Tensor user_ids,
        at::Tensor seqlens
    ) = 0;
    // virtual std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>> 
    virtual std::vector<at::Tensor> allocate_kvcache(
        at::Tensor user_ids,
        at::Tensor seqlens,
        at::Tensor merged_cached_lengths,
        at::Tensor host_cached_lengths
    ) = 0;
    virtual std::vector<at::Tensor> onboard_kvcache_launch(
        at::Tensor user_ids,
        at::Tensor seqlens,
        at::Tensor merged_cached_lengths,
        at::Tensor host_cached_lengths,
        at::Tensor gpu_cached_startpos,
        at::Tensor gpu_cached_lengths,
        at::Tensor& task_ids,  // in: lookup task ids; out: onboard handles (-1: nothing to wait for)
        at::Tensor kv_page_indices,
        at::Tensor kv_page_indptr
    ) = 0;
    virtual void onboard_kvcache_wait(at::Tensor task_ids) = 0;
    virtual at::Tensor offload_kvcache_launch(
        at::Tensor user_ids,
        at::Tensor seqlens,
        at::Tensor merged_cached_lengths,
        at::Tensor host_cached_lengths,
        at::Tensor gpu_cached_startpos,
        at::Tensor gpu_cached_lengths,
        at::Tensor kv_page_indices,
        at::Tensor kv_page_indptr,
        std::vector<at::Tensor> slot_mappings
    ) = 0;
    // Completed publications since the last call, as (user_id, handle, status) rows.
    virtual at::Tensor offload_kvcache_reap_completed() = 0;
    // Waits for every pending publication, then reaps the completed rows.
    virtual at::Tensor offload_kvcache_flush() = 0;
    // Diagnostic counters; see ExportKVCacheRuntime::runtime_stats.
    virtual at::Tensor runtime_stats() { return at::empty({0}, at::TensorOptions().dtype(at::kLong)); }
    virtual std::vector<at::Tensor> get_kvcache_tables() = 0;
    virtual int64_t get_num_offload_tasks() = 0;
    virtual void evict_kvcache(at::Tensor user_ids, bool evict_gpu_only) = 0;
};

} // namespace kvcache_manager
