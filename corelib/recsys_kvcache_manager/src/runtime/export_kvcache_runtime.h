#pragma once

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "flexkv_cpp_client.h"
#include "gpu_kvcache_manager_impl.h"
#include "interface_kvcache_runtime.h"

namespace kvcache_manager {

// Options read from the YAML selected by KVCACHE_MANAGER_CONFIG_FILE. Every
// key is optional; see corelib/recsys_kvcache_manager/README.md.
struct KVCacheRuntimeOptions {
    // Pipelined get_match for rows that miss the GPU cache.
    bool batch_lookup = true;
    // host_kvstorage_fail_policy: fail_open keeps serving from the GPU cache
    // (CPU tier treated as a miss) after a FlexKV connection failure.
    bool fail_open = true;
    // Skip get_match for users this runtime never published. Valid only while
    // the FlexKV server holds nothing else; on by default for a CPU-only tier.
    bool host_lookup_filter = true;
    int64_t host_lookup_filter_size = int64_t{1} << 19;
    std::chrono::microseconds onboard_timeout{30'000'000};
    std::chrono::microseconds drain_timeout{30'000'000};
    // Bounds FlexKV startup: registration and the wait for the server.
    std::chrono::milliseconds startup_timeout{30'000};
    // A request that holds users or pages another request needs, and has not
    // been in an operator for this long, is revoked (see revoke_request_locked).
    std::chrono::microseconds request_timeout{5'000'000};
    int rpc_timeout_ms = 25'000;
    std::chrono::microseconds reap_interval{1'000};
    // Publication backlog limit in pages; rows beyond it are not published.
    // Negative: a quarter of the GPU pages, but at least one full batch (and
    // at most the whole cache). Zero: unlimited.
    int64_t max_inflight_publish_pages = -1;
    // Publish a history only when it has at least this many new complete-page
    // tokens beyond what was published (at least one page).
    int64_t min_new_publish_tokens = 0;
    size_t completion_log_rows = 4096;
};

// Native runtime behind kvcache_manager_ops, shared by every thread of the
// process. Each thread runs one request at a time, from lookup to commit;
// requests of different threads run concurrently on their own CUDA streams.
//
// A request holds its users until it ends; another request that needs one of
// them waits. CUDA events recorded when it ends order later uses of its users,
// and reuse of their pages, on other streams. A request idle for
// request_timeout while another needs its users or pages is revoked (see
// Request::revoked). Publications to the FlexKV CPU tier start once their
// producer's CUDA work has finished; a background thread sends and reaps them.
// A failed transfer fails only its own request or publication.
//
// Locking: mu_ guards all cache, request and transfer state; rpc_mu_ guards
// the FlexKV connection and may be taken while holding mu_, never the reverse.
// get_match, onboard waits, reaping and host waits on CUDA events release mu_.
class ExportKVCacheRuntime final : public IKVCacheRuntime {
public:
    ExportKVCacheRuntime();
    ~ExportKVCacheRuntime() override;

    void commit_request() override;
    void shutdown_runtime() override;

    std::vector<at::Tensor> lookup_kvcache(at::Tensor user_ids, at::Tensor seqlens) override;
    std::vector<at::Tensor> allocate_kvcache(
        at::Tensor user_ids,
        at::Tensor seqlens,
        at::Tensor merged_cached_lengths,
        at::Tensor host_cached_lengths) override;
    std::vector<at::Tensor> onboard_kvcache_launch(
        at::Tensor user_ids,
        at::Tensor seqlens,
        at::Tensor merged_cached_lengths,
        at::Tensor host_cached_lengths,
        at::Tensor gpu_cached_startpos,
        at::Tensor gpu_cached_lengths,
        at::Tensor& task_ids,
        at::Tensor kv_page_indices,
        at::Tensor kv_page_indptr) override;
    void onboard_kvcache_wait(at::Tensor task_ids) override;
    at::Tensor offload_kvcache_launch(
        at::Tensor user_ids,
        at::Tensor seqlens,
        at::Tensor merged_cached_lengths,
        at::Tensor host_cached_lengths,
        at::Tensor gpu_cached_startpos,
        at::Tensor gpu_cached_lengths,
        at::Tensor kv_page_indices,
        at::Tensor kv_page_indptr,
        std::vector<at::Tensor> slot_mappings) override;
    at::Tensor offload_kvcache_reap_completed() override;
    at::Tensor offload_kvcache_flush() override;
    at::Tensor runtime_stats() override;
    std::vector<at::Tensor> get_kvcache_tables() override;
    int64_t get_num_offload_tasks() override;
    void evict_kvcache(at::Tensor user_ids, bool evict_gpu_only) override;

private:
    using Clock = std::chrono::steady_clock;

    struct PublishRow {
        int64_t uid = 0;
        int32_t length = 0;  // page-aligned tokens [0, length)
        int32_t pages = 0;
        int64_t handle = -1;
        std::vector<int64_t> slots;
    };
    struct Publication {
        std::shared_ptr<at::cuda::CUDAEvent> producer;  // null: already complete
        std::vector<PublishRow> rows;
    };
    struct InflightPut {
        int64_t task_id = 0;
        int64_t uid = 0;
        int32_t length = 0;
        int32_t pages = 0;
        int64_t handle = -1;
    };
    struct Onboard {
        int64_t handle = -1;
        std::vector<int64_t> task_ids;       // the FlexKV ids to observe
        std::vector<int64_t> uids;           // users whose pages the GET writes
        std::vector<int> quarantined_pages;  // freed once the GET has stopped
        Clock::time_point deadline;
        bool abandoned = false;
    };
    struct OpenRow {
        int64_t uid = 0;
        int valid_length = 0;  // GPU history known valid before this request
    };
    // Completion of a request's CUDA work: recorded on its stream when it
    // commits or is rolled back. Kept while incomplete.
    struct Fence {
        at::cuda::CUDAEvent event;
        std::optional<c10::cuda::CUDAStream> stream;
        std::vector<int64_t> users;
        bool pages_freed = false;  // pages it may still use are back in the free list
    };
    // The request of one thread, from lookup to commit. The object is reused
    // by the thread's later requests.
    struct Request {
        bool open = false;
        bool allocated = false;
        // Rolled back by another thread after request_timeout. The owner's
        // next operator settles it and fails, unless it starts a new request.
        bool revoked = false;
        bool revoked_allocated = false;
        // Pages the revoked request may still write: freed once the owner is
        // back in the runtime, behind a fence on its stream.
        std::vector<int> revoked_pages;
        int in_operator = 0;  // operators running, possibly with mu_ released
        Clock::time_point last_operator{};
        std::optional<c10::cuda::CUDAStream> stream;
        std::vector<int64_t> users;            // held: no other request uses them
        std::vector<OpenRow> rows;             // allocated rows (rollback targets)
        std::unordered_set<int64_t> matches;   // FlexKV match tasks to launch or cancel
        std::vector<int64_t> onboards;         // launched GETs not yet waited for
        // Recorded after allocate on the request's stream; FlexKV writes into
        // its new pages wait for it on the host.
        at::cuda::CUDAEvent pages_ready;
        bool pages_ready_recorded = false;
        // Set while allocate waits for pages: the batch it needs.
        bool waiting_for_capacity = false;
        const int64_t* wait_uids = nullptr;
        const int64_t* wait_lengths = nullptr;
        const int* wait_host_lengths = nullptr;
        int wait_batch = 0;
    };
    // Marks a request's operator as running (it is never reclaimed meanwhile)
    // and stamps its end. Declared after the lock it is given.
    class OperatorScope {
    public:
        OperatorScope(std::unique_lock<std::mutex>& lock, Request& request);
        ~OperatorScope();

    private:
        std::unique_lock<std::mutex>& lock_;
        Request& request_;
    };

    // Helpers named *_locked require mu_.
    Request* find_request_locked();
    Request& request_for_operator_locked(const char* name);
    Request& begin_request_locked(std::unique_lock<std::mutex>& lock, const int64_t* ids,
                                  int64_t batch);
    void acquire_users_locked(std::unique_lock<std::mutex>& lock, Request& request,
                              const int64_t* ids, int64_t batch);
    void end_request_locked(Request& request, bool commit);
    void fail_request_locked(std::unique_lock<std::mutex>& lock, Request& request);
    void revoke_request_locked(Request& request);
    void settle_revoked_locked(Request& request);
    bool reclaimable_locked(const Request& request, Clock::time_point now) const;
    void rollback_locked(Request& request);
    void cancel_matches_locked(std::unordered_set<int64_t>& matches);
    void check_lengths(const int64_t* lengths, int64_t batch) const;
    void drop_stale_copies_locked(std::unique_lock<std::mutex>& lock, const int64_t* ids,
                                  const int64_t* lengths, int64_t batch);
    // Abandons a launched GET: its users leave the cache at once, and their
    // pages stay out of the free list until FlexKV reports the GET finished.
    void quarantine_onboard_locked(const std::shared_ptr<Onboard>& onboard);
    void quarantine_request_onboards_locked(Request& request);
    std::shared_ptr<Fence> record_fence_locked(const c10::cuda::CUDAStream& stream,
                                               const std::vector<int64_t>& users);
    void note_freed_users_locked();
    void retire_fences_locked();
    void wait_for_users_locked(const c10::cuda::CUDAStream& stream,
                               const std::vector<int64_t>& users);
    void wait_for_freed_pages_locked(const c10::cuda::CUDAStream& stream);
    std::vector<int64_t> slot_mapping_locked(int64_t uid, int64_t length) const;
    void plan_publication_locked(const at::Tensor& user_ids, const at::Tensor& seqlens,
                                 const std::vector<at::Tensor>& slot_mappings,
                                 std::vector<PublishRow>& rows, at::Tensor& handles);
    void start_publications_locked(std::unique_lock<std::mutex>& lock);
    std::vector<PublishRow> take_ready_publications_locked();
    void send_puts_locked(std::vector<PublishRow>& rows);
    void record_sent_puts_locked(std::vector<PublishRow>& rows, const std::vector<int64_t>& tasks,
                                 const std::string& error);
    void abandon_publication_locked(const PublishRow& row);
    std::vector<int64_t> reap_targets_locked() const;
    bool apply_reap_locked(const std::vector<int64_t>& polled,
                           const std::unordered_map<int64_t, KVTaskResponse>& results);
    bool reap_now_locked(std::unique_lock<std::mutex>& lock);
    void wait_for_capacity_locked(std::unique_lock<std::mutex>& lock, Request& request,
                                  const int64_t* uids, const int64_t* lengths,
                                  const int* host_lengths, int batch);
    void wait_until_evictable_locked(std::unique_lock<std::mutex>& lock, int64_t uid,
                                     const Request* owner);
    bool drain_locked(std::unique_lock<std::mutex>& lock, Clock::time_point deadline);
    void retain_storage_locked();
    int64_t pending_publication_rows_locked() const;
    void log_completion_locked(int64_t uid, int64_t handle, int64_t status);
    void remember_published_locked(int64_t uid);
    bool maybe_published_locked(int64_t uid) const;
    void disable_host_tier_locked(const std::string& reason);
    void stop_worker();
    void worker_loop();
    void check_open() const;

    KVCacheRuntimeOptions options_;
    int device_index_ = 0;
    int num_layers_ = 0;
    int page_size_ = 0;
    int max_sequence_length_ = 0;
    int64_t publish_page_limit_ = 0;

    mutable std::mutex mu_;
    std::mutex rpc_mu_;
    std::condition_variable worker_cv_;
    // Signals request ends, worker sends and reaps: anything that can free
    // users or pages another thread waits for.
    std::condition_variable state_cv_;
    std::thread worker_;
    bool stop_worker_ = false;
    bool reap_in_progress_ = false;
    int64_t sending_rows_ = 0;  // taken by the worker, not yet in inflight_

    std::unique_ptr<kvcache::GPUKVCacheManagerImpl> gpu_kvcache_;
    std::unique_ptr<FlexKVCppClient> flexkv_client_;
    std::unique_ptr<FlexKVGPURegistrator> flexkv_gpu_registrator_;
    bool host_disabled_ = false;
    std::string host_error_;

    at::Tensor cache_tensor_;
    std::vector<at::Tensor> cache_tables_;
    at::Tensor lookup_token_index_;  // token ids 0..max_sequence_length-1

    std::unordered_map<std::thread::id, std::unique_ptr<Request>> requests_;
    std::unordered_map<int64_t, Request*> holders_;  // user -> request holding it
    int active_requests_ = 0;
    bool commit_seen_ = false;

    std::deque<std::shared_ptr<Fence>> fences_;                       // incomplete
    std::unordered_map<int64_t, std::shared_ptr<Fence>> user_fences_;  // user -> its latest fence
    std::vector<std::shared_ptr<Fence>> spare_fences_;  // complete; their events are reused

    int64_t next_handle_ = 1;
    std::unordered_map<int64_t, std::shared_ptr<Onboard>> onboards_;  // launched, not yet observed
    std::vector<std::shared_ptr<Onboard>> quarantine_;                // abandoned, still running
    std::deque<Publication> pending_;                                 // waiting for producers
    std::vector<InflightPut> inflight_;
    std::unordered_map<int64_t, std::pair<int32_t, int32_t>> publishing_;  // uid -> (max length, rows)
    int64_t publishing_pages_ = 0;
    std::array<std::unordered_set<int64_t>, 2> published_uids_;  // current, previous generation
    // Users whose history shrank: their CPU-tier blocks, keyed by token
    // position, may not match it. Never read or published again.
    std::unordered_set<int64_t> untrusted_host_uids_;
    std::deque<std::array<int64_t, 3>> completions_;
    Clock::time_point next_reap_{};
    bool closing_ = false;  // shutdown started: operators are rejected
    bool closed_ = false;   // shutdown completed

    // Test-only failure injection from KVCACHE_MANAGER_FAULTS
    // ("onboard_fail=N,onboard_stall=N"): the next N onboard transfers fail
    // after landing, and the next N onboard waits time out at once.
    struct Faults {
        int onboard_fail = 0;
        int onboard_stall = 0;
    } faults_;

    // Diagnostics (runtime_stats).
    int64_t publications_sent_ = 0;
    int64_t publications_completed_ = 0;
    int64_t publications_dropped_ = 0;
    int64_t publications_failed_ = 0;
    int64_t completions_dropped_ = 0;
    int64_t rollbacks_ = 0;
    int64_t rollbacks_without_commit_ = 0;
    int64_t user_waits_ = 0;
    int64_t requests_revoked_ = 0;
};

} // namespace kvcache_manager
