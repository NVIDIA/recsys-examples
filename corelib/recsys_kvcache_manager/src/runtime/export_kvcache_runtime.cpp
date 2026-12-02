#include "export_kvcache_runtime.h"
#include "kvcache_runtime_config.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <nvtx3/nvtx3.hpp>
#include <string>
#include <thread>

using namespace kvcache;

namespace kvcache_manager {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kPollSleep = std::chrono::microseconds(50);
// Producer events are polled at this period; publication latency is not on
// any request's critical path.
constexpr auto kProducerPoll = std::chrono::microseconds(100);
// An onboard wait blocks the single-threaded FlexKV server and the connection:
// wait in short slices so other requests' round trips interleave.
constexpr double kWaitSlice = 0.002;

std::string user_namespace(int64_t uid) { return "uid:" + std::to_string(uid); }

at::Tensor cpu_tensor(int64_t size, at::ScalarType dtype) {
    return at::empty({size}, at::TensorOptions().dtype(dtype).device(at::kCPU));
}

void warn(const std::string& message) {
    std::cerr << "[recsys_kvcache_manager] " << message << std::endl;
}

// Keeps GPU storage that the FlexKV process may still write allocated until
// the process exits: freed, it would be handed to other tensors.
void retain_for_process(const at::Tensor& storage) {
    static auto* mu = new std::mutex();
    static auto* retained = new std::vector<at::Tensor>();
    std::lock_guard<std::mutex> lock(*mu);
    retained->push_back(storage);
}

std::string describe(const std::exception_ptr& failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "unknown error";
    }
}

bool finished(KVResponseStatus status) {
    return status != KVResponseStatus::UNREADY && status != KVResponseStatus::TIMEOUT;
}

int matched_length(const at::Tensor& mask) {
    if (mask.device().is_cpu() && mask.scalar_type() == at::kBool && mask.is_contiguous()) {
        const auto* values = mask.data_ptr<bool>();
        return static_cast<int>(std::count(values, values + mask.numel(), true));
    }
    return mask.sum().item<int>();
}

void check_cpu_long(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kLong &&
                    tensor.dim() == 1 && tensor.is_contiguous(),
                "KV-cache ", name, " must be a contiguous 1-D CPU int64 tensor");
}

int parse_fault(const std::string& spec, const std::string& name) {
    const auto key = name + "=";
    size_t at = 0;
    while ((at = spec.find(key, at)) != std::string::npos) {
        if (at == 0 || spec[at - 1] == ',') return std::stoi(spec.substr(at + key.size()));
        at += key.size();
    }
    return 0;
}

void check_unique(const int64_t* ids, int64_t size) {
    std::unordered_set<int64_t> seen;
    for (int64_t i = 0; i < size; ++i)
        TORCH_CHECK(seen.insert(ids[i]).second, "KV-cache batch contains user ", ids[i],
                    " more than once");
}

void check_cpu_int(const at::Tensor& tensor, int64_t size, const char* name) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kInt &&
                    tensor.numel() == size && tensor.is_contiguous(),
                "KV-cache ", name, " must be a contiguous CPU int32 tensor of the batch size");
}

constexpr const char* kRevoked =
    "KV-cache request was revoked: it held users or pages another request needed and called "
    "no operator for request_timeout_ms. Retry it.";

} // namespace

ExportKVCacheRuntime::ExportKVCacheRuntime() {
    const auto config = load_yaml_config(find_config_path());
    const int num_layers = get_config_int(config, "num_layers");
    const int num_kv_heads = get_config_int(config, "num_kv_heads");
    const int head_size = get_config_int(config, "head_size");
    const int tokens_per_page = get_config_int(config, "tokens_per_page");
    const int tokens_per_chunk = get_config_int(config, "tokens_per_chunk");
    const int num_primary_cache_pages = get_config_int(config, "num_primary_cache_pages");
    const int num_buffer_pages = get_config_int(config, "num_buffer_pages");
    const int max_batch_size = get_config_int(config, "max_batch_size");
    const int max_sequence_length = get_config_int(config, "max_sequence_length");
    device_index_ = get_config_int(config, "device_idx");
    max_sequence_length_ = max_sequence_length;
    const at::ScalarType cache_dtype = get_config_dtype(config);
    num_layers_ = num_layers;
    page_size_ = tokens_per_page;

    TORCH_CHECK(!get_config_bool_or(config, "fixed_history_slots", false),
                "fixed_history_slots is not supported by the paged KV-cache runtime");
    TORCH_CHECK(!get_config_bool_or(config, "onboard_child_tasks", false),
                "onboard_child_tasks is not supported: the pinned FlexKV retires merged child "
                "tasks and reports completion on the batch task only");

    auto& o = options_;
    o.batch_lookup = get_config_bool_or(config, "batch_lookup", true);
    const auto policy = get_config_string_or(config, "host_kvstorage_fail_policy", "fail_open");
    TORCH_CHECK(policy == "fail_open" || policy == "fail_close" || policy == "fail_closed",
                "host_kvstorage_fail_policy must be fail_open or fail_close, got '", policy, "'");
    o.fail_open = policy == "fail_open";
    // The filter is exact only when the FlexKV server holds nothing but this
    // runtime's publications: a CPU tier without SSD, peer or remote storage.
    const bool local_host_tier = get_config_double_or(config, "ssd_cache_gb", 0.0) <= 0.0 &&
        !get_config_bool_or(config, "enable_p2p_cpu", false) &&
        !get_config_bool_or(config, "enable_p2p_ssd", false) &&
        !get_config_bool_or(config, "enable_3rd_remote", false);
    o.host_lookup_filter = get_config_bool_or(config, "host_lookup_filter", local_host_tier);
    o.host_lookup_filter_size =
        std::max<int64_t>(1024, get_config_int_or(config, "host_lookup_filter_size", o.host_lookup_filter_size));
    const double onload_ms = get_config_double_or(config, "onload_timeout_ms", 0.0);
    if (onload_ms > 0.0)
        o.onboard_timeout = std::chrono::microseconds(static_cast<int64_t>(onload_ms * 1000.0));
    o.drain_timeout = std::chrono::milliseconds(get_config_int_or(config, "drain_timeout_ms", 30000));
    o.startup_timeout = std::chrono::milliseconds(
        std::max<int64_t>(1, get_config_int_or(config, "startup_timeout_ms", 30000)));
    o.request_timeout = std::chrono::milliseconds(
        std::max<int64_t>(1, get_config_int_or(config, "request_timeout_ms", 5000)));
    o.rpc_timeout_ms = static_cast<int>(get_config_int_or(config, "flexkv_rpc_timeout_ms", 25000));
    o.reap_interval = std::chrono::microseconds(get_config_int_or(config, "offload_reap_interval_us", 1000));
    o.max_inflight_publish_pages = get_config_int_or(config, "offload_max_inflight_pages", -1);
    o.min_new_publish_tokens = std::max<int64_t>(
        tokens_per_page, get_config_int_or(config, "offload_min_new_tokens", tokens_per_page));
    o.completion_log_rows = static_cast<size_t>(
        std::max<int64_t>(0, get_config_int_or(config, "offload_completion_log_rows", 4096)));
    // Default backlog: a quarter of the cache, but never less than one full
    // batch, so an otherwise idle runtime always publishes a whole request.
    const int64_t batch_pages = static_cast<int64_t>(max_batch_size) *
        ((max_sequence_length + tokens_per_page - 1) / tokens_per_page);
    publish_page_limit_ = o.max_inflight_publish_pages < 0
        ? std::min<int64_t>(num_primary_cache_pages,
                            std::max<int64_t>(num_primary_cache_pages / 4, batch_pages))
        : o.max_inflight_publish_pages == 0 ? std::numeric_limits<int64_t>::max()
                                            : o.max_inflight_publish_pages;

    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index_));
    gpu_kvcache_ = std::make_unique<GPUKVCacheManagerImpl>(
        num_layers, num_kv_heads, head_size, tokens_per_page, tokens_per_chunk,
        num_primary_cache_pages, num_buffer_pages, max_batch_size, max_sequence_length,
        device_index_);
    gpu_kvcache_->track_freed_users = true;

    const auto server_recv_port = get_required_config_string(config, "server_recv_port");
    const auto gpu_register_port = get_required_config_string(config, "gpu_register_port");
    flexkv_client_ = std::make_unique<FlexKVCppClient>(
        server_recv_port, /*dpClientId=*/0, /*tpSize=*/1, o.rpc_timeout_ms);
    // startup_timeout_ms bounds registration and the wait for the server.
    const auto ready_deadline = Clock::now() + o.startup_timeout;
    // A FlexKV server keeps a client's registration for its lifetime, so a
    // runtime that fails from here on cannot register with it again.
    try {
        flexkv_client_->start_server_and_register();

        flexkv_gpu_registrator_ = std::make_unique<FlexKVGPURegistrator>(
            gpu_register_port, /*dpClientId=*/0, /*device_id=*/device_index_);
        FlexKVCacheLayoutSpec layout{
            FlexKVLayoutType::LayerFirst,
            num_layers, num_primary_cache_pages, tokens_per_page, num_kv_heads, head_size,
            false,
        };
        cache_tensor_ = at::empty(
            {num_layers, num_primary_cache_pages, 2, tokens_per_page, num_kv_heads, head_size},
            at::TensorOptions().dtype(cache_dtype).device(at::Device(at::kCUDA, device_index_)));
        cache_tables_ = cache_tensor_.unbind(0);
        flexkv_gpu_registrator_->register_to_server({cache_tensor_}, layout);

        // A readiness RPC waits at most until the deadline. Its timeout aborts
        // startup, so its late reply cannot pair with a later request.
        const auto until_deadline = [&] {
            return static_cast<int>(std::max<int64_t>(
                1, std::chrono::duration_cast<std::chrono::milliseconds>(
                       ready_deadline - Clock::now()).count()));
        };
        while (!flexkv_client_->is_ready(until_deadline())) {
            TORCH_CHECK(Clock::now() < ready_deadline, "FlexKV server not ready within ",
                        o.startup_timeout.count(), " ms (startup_timeout_ms)");
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    } catch (const std::exception& error) {
        TORCH_CHECK(false, "KV-cache runtime failed to start with the FlexKV server: ",
                    error.what(), "\nIf the FlexKV server is running, it keeps this runtime's "
                    "registration: restart it before retrying.");
    }

    lookup_token_index_ = at::arange(
        0, max_sequence_length, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    if (const char* faults = std::getenv("KVCACHE_MANAGER_FAULTS")) {
        const std::string spec(faults);
        faults_.onboard_fail = parse_fault(spec, "onboard_fail");
        faults_.onboard_stall = parse_fault(spec, "onboard_stall");
        warn("test failure injection enabled: " + spec);
    }
    worker_ = std::thread([this] { worker_loop(); });
}

ExportKVCacheRuntime::~ExportKVCacheRuntime() {
    stop_worker();
    if (!closed_) {
        // Best effort for callers that never shut down. Storage is freed
        // unless an onboard transfer may still write it.
        try {
            std::unique_lock<std::mutex> lock(mu_);
            for (auto& entry : requests_) end_request_locked(*entry.second, /*commit=*/false);
            for (auto& entry : onboards_) quarantine_onboard_locked(entry.second);
            onboards_.clear();
            if (!drain_locked(lock, Clock::now() + std::chrono::seconds(5)))
                warn("destroying the KV-cache runtime with FlexKV transfers still in flight");
            retain_storage_locked();
        } catch (...) {
            // No other thread uses the runtime any more.
            if (!quarantine_.empty() || !onboards_.empty()) retain_for_process(cache_tensor_);
        }
    }
    if (flexkv_client_) {
        try {
            std::lock_guard<std::mutex> rpc(rpc_mu_);
            flexkv_client_->shutdown();
        } catch (...) {
        }
    }
}

void ExportKVCacheRuntime::check_open() const {
    TORCH_CHECK(!closing_, "the KV-cache runtime has been shut down");
}

void ExportKVCacheRuntime::stop_worker() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_worker_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

ExportKVCacheRuntime::OperatorScope::OperatorScope(std::unique_lock<std::mutex>& lock,
                                                   Request& request)
    : lock_(lock), request_(request) {
    ++request_.in_operator;
}

ExportKVCacheRuntime::OperatorScope::~OperatorScope() {
    if (!lock_.owns_lock()) lock_.lock();
    --request_.in_operator;
    request_.last_operator = Clock::now();
}

ExportKVCacheRuntime::Request* ExportKVCacheRuntime::find_request_locked() {
    const auto found = requests_.find(std::this_thread::get_id());
    return found == requests_.end() ? nullptr : found->second.get();
}

ExportKVCacheRuntime::Request& ExportKVCacheRuntime::request_for_operator_locked(const char* name) {
    auto* request = find_request_locked();
    if (request && request->revoked) {
        settle_revoked_locked(*request);
        TORCH_CHECK(false, kRevoked);
    }
    TORCH_CHECK(request && request->open, "KV-cache ", name,
                " called outside a request: lookup must come first on this thread");
    return *request;
}

ExportKVCacheRuntime::Request& ExportKVCacheRuntime::begin_request_locked(
    std::unique_lock<std::mutex>& lock, const int64_t* ids, int64_t batch) {
    auto& slot = requests_[std::this_thread::get_id()];
    if (!slot) slot = std::make_unique<Request>();
    Request& request = *slot;
    // A previous request still open here never committed: roll it back.
    end_request_locked(request, /*commit=*/false);
    if (request.revoked) settle_revoked_locked(request);
    request.stream = at::cuda::getCurrentCUDAStream(device_index_);
    acquire_users_locked(lock, request, ids, batch);
    request.open = true;
    request.allocated = false;
    request.pages_ready_recorded = false;
    request.last_operator = Clock::now();
    ++active_requests_;
    try {
        // Kernels of earlier requests on other streams may still use these users.
        wait_for_users_locked(*request.stream, request.users);
    } catch (...) {
        end_request_locked(request, /*commit=*/false);
        throw;
    }
    return request;
}

bool ExportKVCacheRuntime::reclaimable_locked(const Request& request, Clock::time_point now) const {
    return request.open && request.in_operator == 0 &&
           now - request.last_operator >= options_.request_timeout;
}

void ExportKVCacheRuntime::acquire_users_locked(std::unique_lock<std::mutex>& lock,
                                                Request& request, const int64_t* ids,
                                                int64_t batch) {
    // All or nothing: a waiting request holds no users, so requests never
    // wait for each other in a cycle.
    const auto deadline = Clock::now() + options_.drain_timeout;
    bool waited = false;
    while (true) {
        check_open();
        Request* holder = nullptr;
        int64_t contested = 0;
        for (int64_t row = 0; row < batch && !holder; ++row) {
            const auto found = holders_.find(ids[row]);
            if (found != holders_.end() && found->second != &request) {
                holder = found->second;
                contested = ids[row];
            }
        }
        if (!holder) break;
        const auto now = Clock::now();
        if (reclaimable_locked(*holder, now)) {
            revoke_request_locked(*holder);
            continue;
        }
        TORCH_CHECK(now < deadline, "KV-cache user ", contested,
                    " is still held by another request after drain_timeout_ms");
        if (!waited) {
            waited = true;
            ++user_waits_;
        }
        // The holder's end wakes this thread. Re-check by the time an idle
        // holder could be reclaimed.
        const auto reclaim_at = holder->in_operator > 0
            ? now + options_.request_timeout
            : holder->last_operator + options_.request_timeout + kPollSleep;
        state_cv_.wait_until(lock, std::min(deadline, reclaim_at));
    }
    request.users.assign(ids, ids + batch);
    for (const auto uid : request.users) {
        holders_[uid] = &request;
        gpu_kvcache_->_uid_inference_lock.insert(uid);
    }
}

void ExportKVCacheRuntime::end_request_locked(Request& request, bool commit) {
    if (!request.open) return;
    // The users are released even if CUDA fails below; the error is rethrown.
    std::exception_ptr failure;
    try {
        if (!commit && request.allocated) {
            ++rollbacks_;
            if (!commit_seen_ && ++rollbacks_without_commit_ == 3)
                warn("three requests were rolled back and none has committed: the model graph "
                     "must end with request_finish");
            rollback_locked(request);
        } else {
            if (commit) commit_seen_ = true;
            if (request.allocated) {
                // Later uses of these users on other streams wait for this
                // request's kernels.
                record_fence_locked(
                    commit ? at::cuda::getCurrentCUDAStream(device_index_) : *request.stream,
                    request.users);
            }
            // GETs launched and never waited for may still write their pages;
            // released pages then also wait for the fence above.
            quarantine_request_onboards_locked(request);
        }
    } catch (...) {
        failure = std::current_exception();
    }
    cancel_matches_locked(request.matches);
    for (const auto uid : request.users) {
        const auto holder = holders_.find(uid);
        if (holder != holders_.end() && holder->second == &request) holders_.erase(holder);
        gpu_kvcache_->_uid_inference_lock.erase(uid);
    }
    request.users.clear();
    request.rows.clear();
    request.onboards.clear();
    request.open = false;
    request.allocated = false;
    --active_requests_;
    state_cv_.notify_all();
    worker_cv_.notify_one();
    if (failure) std::rethrow_exception(failure);
}

void ExportKVCacheRuntime::fail_request_locked(std::unique_lock<std::mutex>& lock,
                                               Request& request) {
    if (!lock.owns_lock()) lock.lock();
    try {
        end_request_locked(request, /*commit=*/false);
    } catch (const std::exception& error) {
        warn(std::string("could not roll back a failed KV-cache request: ") + error.what());
    }
}

void ExportKVCacheRuntime::revoke_request_locked(Request& request) {
    warn("revoking a KV-cache request that called no operator for " +
         std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                            Clock::now() - request.last_operator).count()) +
         " ms while another request needed its users or pages (request_timeout_ms)");
    request.revoked_allocated = request.allocated;
    if (request.allocated) {
        // The owner may still issue kernels for this request: its users keep
        // only complete valid pages, and every page it may write stays out of
        // the free list until settle_revoked_locked.
        quarantine_request_onboards_locked(request);
        for (const auto& row : request.rows) {
            int keep = row.valid_length / page_size_ * page_size_;
            const auto publishing = publishing_.find(row.uid);
            if (publishing != publishing_.end()) keep = std::max(keep, publishing->second.first);
            auto pages = gpu_kvcache_->detach_tail(row.uid, keep);
            request.revoked_pages.insert(request.revoked_pages.end(), pages.begin(), pages.end());
        }
        note_freed_users_locked();
        ++rollbacks_;
        request.allocated = false;
    }
    end_request_locked(request, /*commit=*/false);
    request.revoked = true;
    ++requests_revoked_;
}

void ExportKVCacheRuntime::settle_revoked_locked(Request& request) {
    // The owner thread is back in the runtime, so the revoked request has
    // issued all of its kernels: free its pages behind them.
    if (!request.revoked_pages.empty()) {
        record_fence_locked(*request.stream, {})->pages_freed = true;
        gpu_kvcache_->release_pages(request.revoked_pages);
        request.revoked_pages.clear();
        state_cv_.notify_all();
    }
    request.revoked = false;
}

void ExportKVCacheRuntime::rollback_locked(Request& request) {
    // Everything the request issued precedes this fence; pages it frees are
    // reused on other streams only behind it.
    record_fence_locked(*request.stream, request.users)->pages_freed = true;
    quarantine_request_onboards_locked(request);
    for (const auto& row : request.rows) {
        // Keep the history that was valid before the failed request, and never
        // cut pages a publication of an earlier request still reads.
        int keep = row.valid_length;
        const auto publishing = publishing_.find(row.uid);
        if (publishing != publishing_.end()) keep = std::max(keep, publishing->second.first);
        gpu_kvcache_->truncate(row.uid, keep);
    }
    note_freed_users_locked();
}

void ExportKVCacheRuntime::cancel_matches_locked(std::unordered_set<int64_t>& matches) {
    if (matches.empty()) return;
    std::vector<int64_t> tasks(matches.begin(), matches.end());
    matches.clear();
    if (host_disabled_) return;
    try {
        std::lock_guard<std::mutex> rpc(rpc_mu_);
        flexkv_client_->cancel(tasks);
    } catch (const std::exception& error) {
        disable_host_tier_locked(error.what());
    }
}

void ExportKVCacheRuntime::quarantine_onboard_locked(const std::shared_ptr<Onboard>& onboard) {
    if (onboard->abandoned) return;
    onboard->abandoned = true;
    for (const auto uid : onboard->uids) {
        // An onboarding user is never pinned: pinned users are GPU hits.
        if (gpu_kvcache_->_uid_offload_lock.count(uid)) continue;
        auto pages = gpu_kvcache_->detach(uid);
        onboard->quarantined_pages.insert(onboard->quarantined_pages.end(), pages.begin(),
                                          pages.end());
    }
    note_freed_users_locked();
    quarantine_.push_back(onboard);
    worker_cv_.notify_one();
}

void ExportKVCacheRuntime::quarantine_request_onboards_locked(Request& request) {
    for (const auto handle : request.onboards) {
        const auto found = onboards_.find(handle);
        if (found == onboards_.end()) continue;
        quarantine_onboard_locked(found->second);
        onboards_.erase(found);
    }
    request.onboards.clear();
}

// ---------------------------------------------------------------------------
// Cross-stream ordering
// ---------------------------------------------------------------------------

std::shared_ptr<ExportKVCacheRuntime::Fence> ExportKVCacheRuntime::record_fence_locked(
    const c10::cuda::CUDAStream& stream, const std::vector<int64_t>& users) {
    retire_fences_locked();
    std::shared_ptr<Fence> fence;
    if (spare_fences_.empty()) {
        fence = std::make_shared<Fence>();
    } else {
        fence = std::move(spare_fences_.back());
        spare_fences_.pop_back();
    }
    fence->event.record(stream);
    fence->stream = stream;
    fence->users = users;
    fence->pages_freed = false;
    for (const auto uid : users) user_fences_[uid] = fence;
    fences_.push_back(fence);
    return fence;
}

void ExportKVCacheRuntime::retire_fences_locked() {
    for (auto it = fences_.begin(); it != fences_.end();) {
        if (!(*it)->event.query()) {
            ++it;
            continue;
        }
        for (const auto uid : (*it)->users) {
            const auto found = user_fences_.find(uid);
            if (found != user_fences_.end() && found->second == *it) user_fences_.erase(found);
        }
        // Reuse the event unless something still refers to this fence.
        if (it->use_count() == 1 && spare_fences_.size() < 64) {
            (*it)->users.clear();
            spare_fences_.push_back(std::move(*it));
        }
        it = fences_.erase(it);
    }
}

void ExportKVCacheRuntime::note_freed_users_locked() {
    auto& freed = gpu_kvcache_->freed_users;
    for (const auto uid : freed) {
        const auto found = user_fences_.find(uid);
        if (found == user_fences_.end()) continue;
        found->second->pages_freed = true;
        // Pages of a user that left the cache are covered by the free list.
        if (!gpu_kvcache_->_uid_to_page_id.count(uid)) user_fences_.erase(found);
    }
    freed.clear();
}

void ExportKVCacheRuntime::wait_for_users_locked(const c10::cuda::CUDAStream& stream,
                                                 const std::vector<int64_t>& users) {
    if (user_fences_.empty()) return;
    retire_fences_locked();
    std::vector<const Fence*> waited;
    for (const auto uid : users) {
        const auto found = user_fences_.find(uid);
        if (found == user_fences_.end() || *found->second->stream == stream) continue;
        const Fence* fence = found->second.get();
        if (std::find(waited.begin(), waited.end(), fence) != waited.end()) continue;
        waited.push_back(fence);
        found->second->event.block(stream);
    }
}

void ExportKVCacheRuntime::wait_for_freed_pages_locked(const c10::cuda::CUDAStream& stream) {
    if (fences_.empty()) return;
    retire_fences_locked();
    for (const auto& fence : fences_) {
        if (fence->pages_freed && *fence->stream != stream) fence->event.block(stream);
    }
}

// ---------------------------------------------------------------------------
// Lookup and allocation
// ---------------------------------------------------------------------------

void ExportKVCacheRuntime::check_lengths(const int64_t* lengths, int64_t batch) const {
    for (int64_t row = 0; row < batch; ++row)
        TORCH_CHECK(lengths[row] >= 0 && lengths[row] <= max_sequence_length_,
                    "KV-cache history length ", lengths[row], " is outside [0, ",
                    max_sequence_length_, "] (max_sequence_length)");
}

std::vector<at::Tensor>
ExportKVCacheRuntime::lookup_kvcache(at::Tensor user_ids, at::Tensor seqlens) {
    check_cpu_long(user_ids, "user_ids");
    check_cpu_long(seqlens, "seqlens");
    TORCH_CHECK(user_ids.numel() == seqlens.numel(), "user_ids and seqlens differ in size");
    const int64_t batch_size = user_ids.numel();
    const auto* ids = user_ids.data_ptr<int64_t>();
    const auto* lengths = seqlens.data_ptr<int64_t>();
    check_unique(ids, batch_size);
    check_lengths(lengths, batch_size);

    std::unique_lock<std::mutex> lock(mu_);
    check_open();
    Request& request = begin_request_locked(lock, ids, batch_size);
    OperatorScope scope(lock, request);
    try {
        drop_stale_copies_locked(lock, ids, lengths, batch_size);

        auto gpu_lookup = gpu_kvcache_->lookup(user_ids);
        auto gpu_start = gpu_lookup[0];
        auto gpu_length = gpu_lookup[1];
        const auto* gpu_start_ptr = gpu_start.data_ptr<int32_t>();
        const auto* gpu_length_ptr = gpu_length.data_ptr<int32_t>();
        auto task_ids = cpu_tensor(batch_size, at::kLong);
        auto host_start = at::zeros({batch_size}, at::TensorOptions().dtype(at::kInt));
        auto host_length = at::zeros({batch_size}, at::TensorOptions().dtype(at::kInt));
        auto* task_ptr = task_ids.data_ptr<int64_t>();
        auto* host_ptr = host_length.data_ptr<int32_t>();
        std::fill(task_ptr, task_ptr + batch_size, -1);

        // A cache entry rooted at token zero is already directly usable. Avoid
        // the synchronous FlexKV/CPU lookup in this common GPU-cache-hit path.
        // A zero host result and -1 task ID also make onboarding a no-op for
        // this sequence.
        std::vector<int64_t> remote_rows;
        for (int64_t row = 0; row < batch_size; ++row) {
            if (gpu_start_ptr[row] == 0 && gpu_length_ptr[row] > 0) continue;
            if (lengths[row] < page_size_) continue;  // shorter than one block: no match
            if (!maybe_published_locked(ids[row])) continue;
            remote_rows.push_back(row);
        }
        if (host_disabled_ && !remote_rows.empty()) {
            // fail_close: a request that may need the CPU tier fails while it is
            // unavailable. fail_open treats those rows as misses.
            TORCH_CHECK(options_.fail_open, "KV-cache CPU tier unavailable "
                        "(host_kvstorage_fail_policy: fail_close): ", host_error_);
            remote_rows.clear();
        }
        if (!remote_rows.empty()) {
            std::vector<at::Tensor> tokens;
            std::vector<std::vector<std::string>> namespaces;
            for (const auto row : remote_rows) {
                tokens.push_back(lookup_token_index_.slice(0, 0, lengths[row]));
                namespaces.push_back({user_namespace(ids[row])});
            }
            // The round trip runs without mu_: this request holds its users,
            // so nothing else changes their cache state meanwhile.
            std::vector<std::pair<int64_t, at::Tensor>> matches;
            std::exception_ptr failure;
            lock.unlock();
            try {
                std::lock_guard<std::mutex> rpc(rpc_mu_);
                if (options_.batch_lookup && remote_rows.size() > 1) {
                    matches = flexkv_client_->get_match_batch(tokens, num_layers_, namespaces);
                } else {
                    for (size_t i = 0; i < remote_rows.size(); ++i)
                        matches.push_back(flexkv_client_->get_match(tokens[i], std::nullopt,
                                                                    num_layers_, namespaces[i]));
                }
            } catch (const std::exception&) {
                failure = std::current_exception();
            }
            lock.lock();
            check_open();
            if (failure) {
                disable_host_tier_locked(describe(failure));
                if (!options_.fail_open) std::rethrow_exception(failure);
                matches.clear();
            } else if (host_disabled_) {
                // Another thread lost the connection meanwhile: these match
                // records can be neither launched nor cancelled.
                TORCH_CHECK(options_.fail_open, "KV-cache CPU tier unavailable "
                            "(host_kvstorage_fail_policy: fail_close): ", host_error_);
                matches.clear();
            }
            std::unordered_set<int64_t> empty_matches;
            for (size_t i = 0; i < matches.size(); ++i) {
                const auto row = remote_rows[i];
                const int cached = matched_length(matches[i].second);
                if (cached == 0) {
                    // A miss still creates a server record; cancel releases it.
                    empty_matches.insert(matches[i].first);
                    continue;
                }
                task_ptr[row] = matches[i].first;
                host_ptr[row] = cached;
                request.matches.insert(matches[i].first);
                remember_published_locked(ids[row]);
            }
            cancel_matches_locked(empty_matches);
        }

        // Merge the GPU and CPU tiers: usable history must start at token 0.
        auto merged_start = cpu_tensor(batch_size, at::kInt);
        auto merged_length = cpu_tensor(batch_size, at::kInt);
        auto* starts = merged_start.data_ptr<int32_t>();
        auto* merged = merged_length.data_ptr<int32_t>();
        for (int64_t row = 0; row < batch_size; ++row) {
            const int gpu_begin = gpu_start_ptr[row];
            const int gpu_count = gpu_length_ptr[row];
            const int host_count = host_ptr[row];
            int start = host_count > 0 ? 0 : gpu_begin;
            int length = gpu_count > 0 ? std::max(gpu_begin, 0) + gpu_count - start : host_count;
            if ((gpu_begin > host_count && gpu_count > 0) || start > 0) start = length = 0;
            starts[row] = start;
            merged[row] = length;
        }
        return {merged_start, merged_length, gpu_start, gpu_length, host_start, host_length,
                task_ids};
    } catch (...) {
        fail_request_locked(lock, request);
        throw;
    }
}

std::vector<at::Tensor>
ExportKVCacheRuntime::allocate_kvcache(at::Tensor user_ids, at::Tensor seqlens,
                                       at::Tensor merged_cached_lengths,
                                       at::Tensor host_cached_lengths) {
    check_cpu_long(user_ids, "user_ids");
    check_cpu_long(seqlens, "seqlens");
    const int64_t batch_size = user_ids.numel();
    check_cpu_int(merged_cached_lengths, batch_size, "merged_cached_lengths");
    check_cpu_int(host_cached_lengths, batch_size, "host_cached_lengths");
    const auto* ids = user_ids.data_ptr<int64_t>();
    const auto* lengths = seqlens.data_ptr<int64_t>();
    const auto* merged = merged_cached_lengths.data_ptr<int32_t>();
    const auto* host = host_cached_lengths.data_ptr<int32_t>();
    check_unique(ids, batch_size);
    check_lengths(lengths, batch_size);
    for (int64_t row = 0; row < batch_size; ++row) {
        TORCH_CHECK(merged[row] >= 0 && merged[row] <= lengths[row] && host[row] >= 0 &&
                        host[row] <= lengths[row],
                    "KV-cache allocate: row ", row, " has cached length ", merged[row],
                    " and CPU-tier length ", host[row], " for a history of ", lengths[row]);
    }

    std::unique_lock<std::mutex> lock(mu_);
    check_open();
    Request* current = find_request_locked();
    if (current && current->revoked) {
        // Revoked before it allocated: this allocate continues it, so it
        // fails. Revoked later: this allocate starts a new request.
        const bool continuing = !current->revoked_allocated;
        settle_revoked_locked(*current);
        TORCH_CHECK(!continuing, kRevoked);
    }
    // allocate() continues the request its lookup began; otherwise it starts
    // one of its own.
    bool continues = current && current->open && !current->allocated &&
                     static_cast<int64_t>(current->users.size()) == batch_size;
    for (int64_t row = 0; continues && row < batch_size; ++row) {
        const auto holder = holders_.find(ids[row]);
        continues = holder != holders_.end() && holder->second == current;
    }
    Request& request = continues ? *current : begin_request_locked(lock, ids, batch_size);
    OperatorScope scope(lock, request);
    try {
        drop_stale_copies_locked(lock, ids, lengths, batch_size);

        // Capacity first: allocate() must not fail halfway through a batch.
        wait_for_capacity_locked(lock, request, ids, lengths, host, static_cast<int>(batch_size));

        // Record the valid history for rollback. lookup skipped FlexKV for GPU
        // hits, so their host length 0 must not overwrite the published length.
        std::vector<std::pair<int64_t, int>> restore_published;
        request.rows.clear();
        for (int64_t row = 0; row < batch_size; ++row) {
            int valid = 0;
            const auto start = gpu_kvcache_->_uid_to_paged_cache_startpos.find(ids[row]);
            if (start != gpu_kvcache_->_uid_to_paged_cache_startpos.end() && start->second == 0) {
                valid = gpu_kvcache_->_uid_to_paged_cache_length.at(ids[row]);
                const auto published = gpu_kvcache_->_uid_to_offloaded_length.find(ids[row]);
                if (valid > 0 && host[row] == 0 &&
                    published != gpu_kvcache_->_uid_to_offloaded_length.end())
                    restore_published.emplace_back(ids[row], published->second);
            }
            request.rows.push_back({ids[row], valid});
        }

        const int page = page_size_;
        int64_t num_total_pages = 0;
        int64_t num_new_tokens = 0;
        for (int64_t row = 0; row < batch_size; ++row) {
            num_total_pages += (lengths[row] + page - 1) / page;
            num_new_tokens += lengths[row] - merged[row];
        }

        const auto stream = at::cuda::getCurrentCUDAStream(device_index_);
        const auto cuda_int = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device_index_);
        auto page_ids_gpu_buffer = at::empty({num_total_pages}, cuda_int);
        auto metadata_gpu_buffer = at::empty({5 * batch_size + 4 + num_new_tokens * 2}, cuda_int);
        // From here on a failure rolls the rows back to their valid lengths.
        request.allocated = true;
        {
            nvtx3::scoped_range range{"hstu.aoti.kvcache.allocate.gpu_manager"};
            gpu_kvcache_->allocate(user_ids, seqlens, host_cached_lengths, page_ids_gpu_buffer,
                                   metadata_gpu_buffer);
        }
        note_freed_users_locked();
        // Recycled pages may still be in use by requests on other streams.
        wait_for_freed_pages_locked(stream);
        request.pages_ready.record(stream);
        request.pages_ready_recorded = true;
        for (const auto& [uid, length] : restore_published) {
            auto& published = gpu_kvcache_->_uid_to_offloaded_length[uid];
            published = std::max(published, length);
        }

        auto new_history_nnz = at::tensor({static_cast<int32_t>(num_new_tokens)},
                                          at::TensorOptions().dtype(at::kInt));
        const auto b = batch_size;
        const auto n = num_new_tokens;
        return {
            page_ids_gpu_buffer,
            metadata_gpu_buffer,
            metadata_gpu_buffer.narrow(0, 0, b + 1),          // page_indptr
            metadata_gpu_buffer.narrow(0, b + 1, b),          // last_page_lens
            metadata_gpu_buffer.narrow(0, b * 2 + 1, b),      // total_history_lengths
            metadata_gpu_buffer.narrow(0, b * 3 + 1, b + 1),  // total_history_offsets
            metadata_gpu_buffer.narrow(0, b * 4 + 3, b + 1),  // new_history_offsets
            metadata_gpu_buffer.narrow(0, b * 5 + 4, n),      // batch_indices
            metadata_gpu_buffer.narrow(0, b * 5 + 4 + n, n),  // positions
            new_history_nnz,
            metadata_gpu_buffer.narrow(0, b * 4 + 2, 1),      // new_history_nnz_cuda
            cpu_tensor(b, at::kInt),                          // kv_seqlens
            cpu_tensor(b + 1, at::kInt),                      // kv_seqlen_offsets
        };
    } catch (...) {
        fail_request_locked(lock, request);
        throw;
    }
}

void ExportKVCacheRuntime::wait_for_capacity_locked(std::unique_lock<std::mutex>& lock,
                                                    Request& request, const int64_t* uids,
                                                    const int64_t* lengths,
                                                    const int* host_lengths, int batch) {
    auto deficit = gpu_kvcache_->allocation_deficit(uids, lengths, host_lengths, batch);
    if (deficit == 0) return;
    // Pinned pages return once FlexKV has read them, held users once their
    // request ends. Of two requests waiting for each other's users, one fails
    // instead of deadlocking.
    const auto deadline = Clock::now() + options_.drain_timeout;
    request.waiting_for_capacity = true;
    request.wait_uids = uids;
    request.wait_lengths = lengths;
    request.wait_host_lengths = host_lengths;
    request.wait_batch = batch;
    struct Reset {
        Request& request;
        ~Reset() {
            request.waiting_for_capacity = false;
            request.wait_batch = 0;
        }
    } reset{request};
    while (deficit > 0) {
        start_publications_locked(lock);
        // Whether users held by other requests could cover part of the deficit.
        const bool held_matters = gpu_kvcache_->allocation_deficit(
            uids, lengths, host_lengths, batch, /*ignore_held=*/true) < deficit;
        bool others_progress = false;
        const auto now = Clock::now();
        for (auto& entry : requests_) {
            auto& other = *entry.second;
            // Pages of a revoked request return when its thread is back.
            others_progress = others_progress || !other.revoked_pages.empty();
            if (!held_matters || &other == &request || !other.open || other.users.empty())
                continue;
            if (reclaimable_locked(other, now)) {
                revoke_request_locked(other);
                others_progress = true;  // the deficit is recomputed below
                continue;
            }
            // A waiter whose batch fits now proceeds and later commits.
            others_progress = others_progress || !other.waiting_for_capacity ||
                gpu_kvcache_->allocation_deficit(other.wait_uids, other.wait_lengths,
                                                 other.wait_host_lengths, other.wait_batch) == 0;
        }
        TORCH_CHECK(!inflight_.empty() || sending_rows_ > 0 || !pending_.empty() ||
                        (!quarantine_.empty() && !host_disabled_) || others_progress,
                    "cache_capacity_busy: the batch needs ", deficit,
                    " more GPU pages than eviction can free");
        TORCH_CHECK(Clock::now() < deadline, "cache_capacity_busy: publications and running "
                    "requests did not release ", deficit, " GPU pages within drain_timeout_ms");
        if (!reap_now_locked(lock)) state_cv_.wait_for(lock, kPollSleep);
        check_open();
        deficit = gpu_kvcache_->allocation_deficit(uids, lengths, host_lengths, batch);
    }
}

void ExportKVCacheRuntime::wait_until_evictable_locked(std::unique_lock<std::mutex>& lock,
                                                       int64_t uid, const Request* owner) {
    const auto deadline = Clock::now() + options_.drain_timeout;
    while (true) {
        const auto holder = holders_.find(uid);
        const bool held = holder != holders_.end() && holder->second != owner;
        const bool pinned = gpu_kvcache_->_uid_offload_lock.count(uid) > 0;
        if (!held && !pinned) return;
        const auto now = Clock::now();
        if (held && reclaimable_locked(*holder->second, now)) {
            revoke_request_locked(*holder->second);
            continue;
        }
        TORCH_CHECK(now < deadline, "KV-cache user ", uid,
                    held ? " is still held by a running request" : " is still being published",
                    " after drain_timeout_ms");
        if (pinned) {
            start_publications_locked(lock);
            if (reap_now_locked(lock)) continue;
        }
        state_cv_.wait_for(lock, kPollSleep);
    }
}

void ExportKVCacheRuntime::drop_stale_copies_locked(std::unique_lock<std::mutex>& lock,
                                                    const int64_t* ids, const int64_t* lengths,
                                                    int64_t batch) {
    const Request* owner = find_request_locked();
    for (int64_t row = 0; row < batch; ++row) {
        const auto start = gpu_kvcache_->_uid_to_paged_cache_startpos.find(ids[row]);
        if (start == gpu_kvcache_->_uid_to_paged_cache_startpos.end()) continue;
        if (start->second + gpu_kvcache_->_uid_to_paged_cache_length.at(ids[row]) <= lengths[row])
            continue;
        // A shorter history cannot reuse its GPU copy or CPU-tier blocks.
        wait_until_evictable_locked(lock, ids[row], owner);
        gpu_kvcache_->evict(ids[row]);
        untrusted_host_uids_.insert(ids[row]);
    }
    note_freed_users_locked();
}

// ---------------------------------------------------------------------------
// Onboarding
// ---------------------------------------------------------------------------

std::vector<int64_t> ExportKVCacheRuntime::slot_mapping_locked(int64_t uid, int64_t length) const {
    const auto pages = gpu_kvcache_->_uid_to_page_id.find(uid);
    TORCH_CHECK(pages != gpu_kvcache_->_uid_to_page_id.end() &&
                    gpu_kvcache_->_uid_to_paged_cache_startpos.at(uid) == 0 &&
                    static_cast<int64_t>(pages->second.size()) * page_size_ >= length,
                "KV-cache user ", uid, " has no allocation covering ", length, " tokens");
    std::vector<int64_t> slots(length);
    for (int64_t token = 0; token < length; token += page_size_) {
        const int64_t base = static_cast<int64_t>(pages->second[token / page_size_]) * page_size_;
        const int64_t count = std::min<int64_t>(page_size_, length - token);
        for (int64_t offset = 0; offset < count; ++offset) slots[token + offset] = base + offset;
    }
    return slots;
}

std::vector<at::Tensor> ExportKVCacheRuntime::onboard_kvcache_launch(
    at::Tensor user_ids, at::Tensor seqlens, at::Tensor merged_cached_lengths,
    at::Tensor host_cached_lengths, at::Tensor gpu_cached_startpos,
    at::Tensor gpu_cached_lengths, at::Tensor& task_ids, at::Tensor kv_page_indices,
    at::Tensor kv_page_indptr) {
    (void)kv_page_indices;  // slot mappings come from the host page table
    (void)kv_page_indptr;
    check_cpu_long(user_ids, "user_ids");
    check_cpu_long(seqlens, "seqlens");
    const int64_t batch_size = user_ids.numel();
    check_cpu_int(merged_cached_lengths, batch_size, "merged_cached_lengths");
    check_cpu_int(host_cached_lengths, batch_size, "host_cached_lengths");
    check_cpu_int(gpu_cached_startpos, batch_size, "gpu_cached_startpos");
    check_cpu_int(gpu_cached_lengths, batch_size, "gpu_cached_lengths");
    check_cpu_long(task_ids, "task_ids");
    std::unique_lock<std::mutex> lock(mu_);
    check_open();
    Request& request = request_for_operator_locked("onboard_launch");
    OperatorScope scope(lock, request);
    try {
        const auto* ids = user_ids.data_ptr<int64_t>();
        const auto* lengths = seqlens.data_ptr<int64_t>();
        const auto* merged = merged_cached_lengths.data_ptr<int32_t>();
        const auto* host = host_cached_lengths.data_ptr<int32_t>();
        const auto* gpu_start = gpu_cached_startpos.data_ptr<int32_t>();
        const auto* gpu_length = gpu_cached_lengths.data_ptr<int32_t>();
        const auto* tasks = task_ids.data_ptr<int64_t>();

        bool full_gpu_hit = batch_size > 0;
        for (int64_t row = 0; row < batch_size; ++row) {
            full_gpu_hit = full_gpu_hit && host[row] == 0 && gpu_start[row] == 0 &&
                           gpu_length[row] == lengths[row] && merged[row] == lengths[row];
        }

        std::vector<at::Tensor> slot_mappings;
        slot_mappings.reserve(batch_size);
        std::vector<int64_t> launch_tasks;
        std::vector<at::Tensor> launch_slots;
        std::vector<int64_t> launch_uids;
        for (int64_t row = 0; row < batch_size; ++row) {
            if (full_gpu_hit) {
                slot_mappings.push_back(cpu_tensor(0, at::kLong));
                continue;
            }
            auto slots = slot_mapping_locked(ids[row], lengths[row]);
            auto mapping = cpu_tensor(lengths[row], at::kLong);
            std::copy(slots.begin(), slots.end(), mapping.data_ptr<int64_t>());
            // lookup counted these CPU-tier tokens as cached: they must be restored.
            const bool needs_onboard = merged[row] > 0 && host[row] > 0 &&
                (host[row] > gpu_start[row] + gpu_length[row] || gpu_start[row] > 0);
            if (needs_onboard) {
                TORCH_CHECK(!host_disabled_ && tasks[row] >= 0 && request.matches.count(tasks[row]),
                            "KV-cache onboarding of user ", ids[row], " needs the FlexKV CPU tier, "
                            "which is unavailable", host_disabled_ ? ": " + host_error_ : std::string());
                launch_tasks.push_back(tasks[row]);
                launch_slots.push_back(mapping.slice(0, 0, host[row]));
                launch_uids.push_back(ids[row]);
            }
            slot_mappings.push_back(std::move(mapping));
        }

        auto handles = at::full({batch_size}, -1, at::TensorOptions().dtype(at::kLong));
        if (!launch_tasks.empty()) {
            // FlexKV writes from another process without stream order: every
            // earlier user of the recycled pages must have finished.
            if (request.pages_ready_recorded) {
                lock.unlock();
                request.pages_ready.synchronize();
                lock.lock();
                check_open();
            }
            TORCH_CHECK(!host_disabled_, "KV-cache onboarding needs the FlexKV CPU tier, which is "
                        "unavailable: ", host_error_);
            std::vector<int64_t> launched;
            try {
                std::lock_guard<std::mutex> rpc(rpc_mu_);
                launched = flexkv_client_->launch_tasks(launch_tasks, launch_slots, /*as_batch=*/true);
            } catch (const std::exception& error) {
                disable_host_tier_locked(error.what());
                throw;
            }
            for (const auto task : launch_tasks) request.matches.erase(task);
            auto onboard = std::make_shared<Onboard>();
            onboard->handle = next_handle_++;
            onboard->task_ids = std::move(launched);
            onboard->uids = std::move(launch_uids);
            onboard->deadline = Clock::now() + options_.onboard_timeout;
            onboards_[onboard->handle] = onboard;
            request.onboards.push_back(onboard->handle);
            handles.data_ptr<int64_t>()[0] = onboard->handle;
        }
        // Cancel every other match, or the server keeps its CPU blocks locked.
        cancel_matches_locked(request.matches);
        task_ids = handles;
        return slot_mappings;
    } catch (...) {
        fail_request_locked(lock, request);
        throw;
    }
}

void ExportKVCacheRuntime::onboard_kvcache_wait(at::Tensor task_ids) {
    check_cpu_long(task_ids, "task_ids");
    const auto* handles = task_ids.data_ptr<int64_t>();
    const bool launched =
        std::any_of(handles, handles + task_ids.numel(), [](int64_t h) { return h >= 0; });
    std::unique_lock<std::mutex> lock(mu_);
    check_open();
    if (!launched) {
        // Nothing to wait for. A revoked request still fails here, before the
        // model writes its pages; a live one stamps its activity.
        auto* current = find_request_locked();
        if (current && current->revoked) {
            settle_revoked_locked(*current);
            TORCH_CHECK(false, kRevoked);
        }
        if (current && current->open) current->last_operator = Clock::now();
        return;
    }
    Request& request = request_for_operator_locked("onboard_wait");
    OperatorScope scope(lock, request);
    try {
        std::unordered_set<int64_t> seen;
        for (int64_t i = 0; i < task_ids.numel(); ++i) {
            const int64_t handle = handles[i];
            if (handle < 0 || !seen.insert(handle).second) continue;
            const auto found = onboards_.find(handle);
            TORCH_CHECK(found != onboards_.end() || !host_disabled_,
                        "KV-cache onboarding failed: the FlexKV connection failed: ", host_error_);
            TORCH_CHECK(found != onboards_.end(), "unknown or already finished onboard handle ",
                        handle);
            const auto onboard = found->second;
            std::string failure;
            bool done = false;
            if (faults_.onboard_stall > 0) {
                --faults_.onboard_stall;
                onboard->deadline = Clock::now();
                failure = "injected stall";
            }
            bool last_poll = false;
            while (!done && failure.empty()) {
                if (host_disabled_) {
                    failure = "the FlexKV connection failed: " + host_error_;
                    break;
                }
                const auto now = Clock::now();
                if (last_poll) break;
                // Past the deadline, poll once without waiting before giving up.
                double slice = 0.0;
                if (now >= onboard->deadline) {
                    last_poll = true;
                } else {
                    const double remaining =
                        std::chrono::duration<double>(onboard->deadline - now).count();
                    slice = std::max(0.001, std::min(remaining, kWaitSlice));
                }
                std::unordered_map<int64_t, KVTaskResponse> results;
                lock.unlock();
                std::string rpc_error;
                try {
                    std::lock_guard<std::mutex> rpc(rpc_mu_);
                    results = flexkv_client_->wait(onboard->task_ids, static_cast<float>(slice),
                                                   /*completely=*/false);
                } catch (const std::exception& error) {
                    rpc_error = error.what();
                }
                lock.lock();
                check_open();
                if (!rpc_error.empty()) {
                    disable_host_tier_locked(rpc_error);
                    continue;
                }
                bool all_finished = true;
                std::string status_error;
                for (const auto id : onboard->task_ids) {
                    const auto result = results.find(id);
                    if (result == results.end() || !finished(result->second.status)) {
                        all_finished = false;
                    } else if (result->second.status != KVResponseStatus::SUCCESS) {
                        status_error = "FlexKV onboard task " + std::to_string(id) +
                                       " ended with status " +
                                       std::to_string(static_cast<int>(result->second.status));
                    }
                }
                if (!all_finished) continue;
                if (status_error.empty() && faults_.onboard_fail > 0) {
                    --faults_.onboard_fail;
                    status_error = "injected onboard failure";
                }
                if (!status_error.empty()) {
                    // The transfer has stopped, possibly midway: the rollback
                    // below takes its users out of the cache.
                    onboards_.erase(handle);
                    request.onboards.erase(
                        std::remove(request.onboards.begin(), request.onboards.end(), handle),
                        request.onboards.end());
                    for (auto& row : request.rows) {
                        if (std::find(onboard->uids.begin(), onboard->uids.end(), row.uid) !=
                            onboard->uids.end())
                            row.valid_length = 0;
                    }
                    TORCH_CHECK(false, status_error);
                }
                done = true;
            }
            if (done) {
                onboards_.erase(handle);
                request.onboards.erase(
                    std::remove(request.onboards.begin(), request.onboards.end(), handle),
                    request.onboards.end());
                continue;
            }
            // Timed out or lost the connection: the GET may still write these
            // pages. The rollback below keeps them out of the free list until it
            // is seen finished.
            if (failure.empty())
                failure = "it did not finish within " +
                          std::to_string(options_.onboard_timeout.count() / 1000) + " ms";
            TORCH_CHECK(false, "KV-cache onboarding failed: ", failure);
        }
    } catch (...) {
        fail_request_locked(lock, request);
        throw;
    }
}

// ---------------------------------------------------------------------------
// Publication (GPU -> FlexKV CPU tier)
// ---------------------------------------------------------------------------

void ExportKVCacheRuntime::plan_publication_locked(const at::Tensor& user_ids,
                                                   const at::Tensor& seqlens,
                                                   const std::vector<at::Tensor>& slot_mappings,
                                                   std::vector<PublishRow>& rows,
                                                   at::Tensor& handles) {
    const int64_t batch_size = user_ids.numel();
    handles = at::full({batch_size}, -1, at::TensorOptions().dtype(at::kLong));
    const bool sentinel = slot_mappings.size() == 1 && slot_mappings[0].numel() == 1 &&
                          slot_mappings[0].to(at::kCPU).to(at::kLong).item<int64_t>() == -1;
    TORCH_CHECK(sentinel || static_cast<int64_t>(slot_mappings.size()) == batch_size,
                "slot_mappings size does not match batch size");
    if (host_disabled_) return;
    const auto* ids = user_ids.data_ptr<int64_t>();
    const auto* lengths = seqlens.data_ptr<int64_t>();

    // Plan every row before touching any state, so a bad row cannot leave
    // pins or backlog behind.
    std::vector<std::pair<int64_t, PublishRow>> planned;  // (batch row, publication)
    std::unordered_set<int64_t> seen;
    int64_t planned_pages = 0;
    int64_t dropped = 0;
    for (int64_t row = 0; row < batch_size; ++row) {
        const int64_t uid = ids[row];
        if (!seen.insert(uid).second || untrusted_host_uids_.count(uid)) continue;
        // A user another request holds may be changing; it publishes later.
        if (holders_.count(uid)) continue;
        const auto start = gpu_kvcache_->_uid_to_paged_cache_startpos.find(uid);
        if (start == gpu_kvcache_->_uid_to_paged_cache_startpos.end() || start->second != 0) continue;
        // FlexKV stores whole pages of a contiguous prefix.
        const int64_t resident = gpu_kvcache_->_uid_to_paged_cache_length.at(uid);
        const int32_t length = static_cast<int32_t>(
            std::min(lengths[row], resident) / page_size_ * page_size_);
        if (length == 0) continue;
        // One publication per user at a time: FlexKV commits a put only after
        // its D2H, so a second put would copy the same prefix again.
        if (publishing_.count(uid)) continue;
        int published = 0;
        const auto offloaded = gpu_kvcache_->_uid_to_offloaded_length.find(uid);
        if (offloaded != gpu_kvcache_->_uid_to_offloaded_length.end()) published = offloaded->second;
        if (length - published < options_.min_new_publish_tokens) continue;
        const int32_t pages = length / page_size_;
        if (publishing_pages_ + planned_pages + pages > publish_page_limit_) {
            ++dropped;  // best effort: a later request publishes it
            continue;
        }
        PublishRow publish{uid, length, pages, -1, {}};
        if (sentinel) {
            publish.slots = slot_mapping_locked(uid, length);
        } else {
            auto mapping = slot_mappings[row].to(at::kCPU).to(at::kLong).contiguous();
            TORCH_CHECK(mapping.numel() >= length, "slot mapping of user ", uid, " is shorter than ",
                        length, " tokens");
            publish.slots.assign(mapping.data_ptr<int64_t>(), mapping.data_ptr<int64_t>() + length);
        }
        planned_pages += pages;
        planned.emplace_back(row, std::move(publish));
    }

    if (dropped > 0) {
        const int64_t before = publications_dropped_;
        publications_dropped_ += dropped;
        // Warn when the running total crosses a power of two.
        if (before == 0 || (63 - __builtin_clzll(static_cast<uint64_t>(before))) !=
                               (63 - __builtin_clzll(static_cast<uint64_t>(publications_dropped_))))
            warn("publication backlog limit reached (offload_max_inflight_pages); " +
                 std::to_string(publications_dropped_) + " publications dropped so far");
    }
    auto* handle_ptr = handles.data_ptr<int64_t>();
    for (auto& [row, publish] : planned) {
        publish.handle = next_handle_++;
        handle_ptr[row] = publish.handle;
        gpu_kvcache_->pin(publish.uid);
        auto& entry = publishing_[publish.uid];
        entry.first = std::max(entry.first, publish.length);
        entry.second += 1;
        publishing_pages_ += publish.pages;
        rows.push_back(std::move(publish));
    }
}

at::Tensor ExportKVCacheRuntime::offload_kvcache_launch(
    at::Tensor user_ids, at::Tensor seqlens, at::Tensor merged_cached_lengths,
    at::Tensor host_cached_lengths, at::Tensor gpu_cached_startpos,
    at::Tensor gpu_cached_lengths, at::Tensor kv_page_indices, at::Tensor kv_page_indptr,
    std::vector<at::Tensor> slot_mappings) {
    (void)merged_cached_lengths;
    (void)host_cached_lengths;
    (void)gpu_cached_startpos;
    (void)gpu_cached_lengths;
    (void)kv_page_indices;
    (void)kv_page_indptr;
    check_cpu_long(user_ids, "user_ids");
    check_cpu_long(seqlens, "seqlens");
    check_lengths(seqlens.data_ptr<int64_t>(), seqlens.numel());
    std::lock_guard<std::mutex> lock(mu_);
    check_open();
    if (auto* request = find_request_locked()) {
        if (request->revoked) {
            settle_revoked_locked(*request);
            TORCH_CHECK(false, kRevoked);
        }
        // The model issued its last cache write before this call.
        end_request_locked(*request, /*commit=*/true);
    }
    std::vector<PublishRow> rows;
    at::Tensor handles;
    plan_publication_locked(user_ids, seqlens, slot_mappings, rows, handles);
    if (rows.empty()) return handles;
    // FlexKV reads the pages once the producer event completes: order it
    // after other streams' writers of these users too.
    const auto stream = at::cuda::getCurrentCUDAStream(device_index_);
    std::vector<int64_t> published;
    for (const auto& row : rows) published.push_back(row.uid);
    wait_for_users_locked(stream, published);
    Publication publication;
    publication.producer = std::make_shared<at::cuda::CUDAEvent>();
    publication.producer->record(stream);
    publication.rows = std::move(rows);
    pending_.push_back(std::move(publication));
    worker_cv_.notify_one();
    return handles;
}

void ExportKVCacheRuntime::commit_request() {
    std::lock_guard<std::mutex> lock(mu_);
    auto* request = find_request_locked();
    if (!request) return;
    if (request->revoked) {
        settle_revoked_locked(*request);
        TORCH_CHECK(false, kRevoked);
    }
    end_request_locked(*request, /*commit=*/true);
}

std::vector<ExportKVCacheRuntime::PublishRow>
ExportKVCacheRuntime::take_ready_publications_locked() {
    std::vector<PublishRow> rows;
    while (!pending_.empty()) {
        auto& publication = pending_.front();
        if (publication.producer && !publication.producer->query()) break;
        for (auto& row : publication.rows) rows.push_back(std::move(row));
        pending_.pop_front();
    }
    return rows;
}

void ExportKVCacheRuntime::start_publications_locked(std::unique_lock<std::mutex>& lock) {
    if (pending_.empty()) return;
    // Start every pending publication now: wait for their producers without
    // mu_, then send.
    std::vector<std::shared_ptr<at::cuda::CUDAEvent>> producers;
    for (const auto& publication : pending_)
        if (publication.producer) producers.push_back(publication.producer);
    if (!producers.empty()) {
        lock.unlock();
        for (const auto& producer : producers) producer->synchronize();
        lock.lock();
    }
    auto rows = take_ready_publications_locked();
    send_puts_locked(rows);
}

void ExportKVCacheRuntime::send_puts_locked(std::vector<PublishRow>& rows) {
    if (rows.empty()) return;
    std::vector<int64_t> tasks;
    std::string error;
    if (!host_disabled_) {
        try {
            std::lock_guard<std::mutex> rpc(rpc_mu_);
            for (auto& row : rows) {
                tasks.push_back(flexkv_client_->put_async(
                    lookup_token_index_.slice(0, 0, row.length),
                    at::from_blob(row.slots.data(), {row.length}, at::kLong), std::nullopt,
                    {user_namespace(row.uid)}));
            }
        } catch (const std::exception& failure) {
            error = failure.what();
        }
    }
    record_sent_puts_locked(rows, tasks, error);
}

void ExportKVCacheRuntime::record_sent_puts_locked(std::vector<PublishRow>& rows,
                                                   const std::vector<int64_t>& tasks,
                                                   const std::string& error) {
    if (!error.empty()) disable_host_tier_locked(error);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i >= tasks.size() || host_disabled_) {
            abandon_publication_locked(rows[i]);
            continue;
        }
        inflight_.push_back({tasks[i], rows[i].uid, rows[i].length, rows[i].pages, rows[i].handle});
        remember_published_locked(rows[i].uid);
        ++publications_sent_;
    }
    rows.clear();
}

void ExportKVCacheRuntime::abandon_publication_locked(const PublishRow& row) {
    gpu_kvcache_->unpin(row.uid, -1);
    const auto entry = publishing_.find(row.uid);
    if (entry != publishing_.end() && --entry->second.second <= 0) publishing_.erase(entry);
    publishing_pages_ -= row.pages;
}

std::vector<int64_t> ExportKVCacheRuntime::reap_targets_locked() const {
    std::vector<int64_t> ids;
    ids.reserve(inflight_.size());
    for (const auto& put : inflight_) ids.push_back(put.task_id);
    for (const auto& onboard : quarantine_)
        ids.insert(ids.end(), onboard->task_ids.begin(), onboard->task_ids.end());
    return ids;
}

bool ExportKVCacheRuntime::apply_reap_locked(
    const std::vector<int64_t>& polled,
    const std::unordered_map<int64_t, KVTaskResponse>& results) {
    const std::unordered_set<int64_t> asked(polled.begin(), polled.end());
    bool progressed = false;
    std::vector<InflightPut> still_running;
    still_running.reserve(inflight_.size());
    for (const auto& put : inflight_) {
        const auto result = results.find(put.task_id);
        if (!asked.count(put.task_id) || result == results.end() ||
            !finished(result->second.status)) {
            still_running.push_back(put);
            continue;
        }
        // Terminal: the D2H has stopped reading these pages.
        const bool success = result->second.status == KVResponseStatus::SUCCESS;
        const auto status = static_cast<int64_t>(result->second.status);
        gpu_kvcache_->unpin(put.uid, success ? put.length : -1);
        const auto entry = publishing_.find(put.uid);
        if (entry != publishing_.end() && --entry->second.second <= 0) publishing_.erase(entry);
        publishing_pages_ -= put.pages;
        if (success)
            ++publications_completed_;
        else
            ++publications_failed_;
        log_completion_locked(put.uid, put.handle, status);
        progressed = true;
    }
    inflight_.swap(still_running);
    for (auto it = quarantine_.begin(); it != quarantine_.end();) {
        const auto& onboard = *it;
        bool stopped = !onboard->task_ids.empty();
        for (const auto id : onboard->task_ids) {
            const auto result = results.find(id);
            stopped = stopped && asked.count(id) && result != results.end() &&
                      finished(result->second.status);
        }
        if (!stopped) {
            ++it;
            continue;
        }
        gpu_kvcache_->release_pages(onboard->quarantined_pages);
        it = quarantine_.erase(it);
        progressed = true;
    }
    next_reap_ = Clock::now() + options_.reap_interval;
    if (progressed) state_cv_.notify_all();
    return progressed;
}

bool ExportKVCacheRuntime::reap_now_locked(std::unique_lock<std::mutex>& lock) {
    state_cv_.wait(lock, [this] { return !reap_in_progress_; });
    if (host_disabled_) return false;
    const auto polled = reap_targets_locked();
    if (polled.empty()) return false;
    reap_in_progress_ = true;
    lock.unlock();
    std::unordered_map<int64_t, KVTaskResponse> results;
    std::string error;
    try {
        std::lock_guard<std::mutex> rpc(rpc_mu_);
        results = flexkv_client_->try_wait(polled);
    } catch (const std::exception& failure) {
        error = failure.what();
    }
    lock.lock();
    reap_in_progress_ = false;
    state_cv_.notify_all();
    if (!error.empty()) {
        disable_host_tier_locked(error);
        return false;
    }
    return apply_reap_locked(polled, results);
}

int64_t ExportKVCacheRuntime::pending_publication_rows_locked() const {
    int64_t rows = sending_rows_ + static_cast<int64_t>(inflight_.size());
    for (const auto& publication : pending_) rows += static_cast<int64_t>(publication.rows.size());
    return rows;
}

bool ExportKVCacheRuntime::drain_locked(std::unique_lock<std::mutex>& lock,
                                        Clock::time_point deadline) {
    while (true) {
        start_publications_locked(lock);
        if (pending_.empty() && sending_rows_ == 0 && inflight_.empty() && quarantine_.empty())
            return true;
        if (host_disabled_ && pending_.empty() && sending_rows_ == 0 && inflight_.empty()) {
            // Without a FlexKV connection the quarantined onboard transfers
            // cannot be observed: retain_storage_locked keeps their storage.
            return true;
        }
        if (Clock::now() >= deadline) return false;
        if (!reap_now_locked(lock)) state_cv_.wait_for(lock, kPollSleep);
    }
}

void ExportKVCacheRuntime::retain_storage_locked() {
    if (quarantine_.empty()) return;
    warn(std::to_string(quarantine_.size()) +
         " onboard transfers were never seen to finish and may still write the KV-cache "
         "storage; it stays allocated for the rest of the process");
    retain_for_process(cache_tensor_);
}

void ExportKVCacheRuntime::log_completion_locked(int64_t uid, int64_t handle, int64_t status) {
    if (options_.completion_log_rows == 0) return;
    if (completions_.size() >= options_.completion_log_rows) {
        completions_.pop_front();
        ++completions_dropped_;
    }
    completions_.push_back({uid, handle, status});
}

void ExportKVCacheRuntime::remember_published_locked(int64_t uid) {
    if (!options_.host_lookup_filter) return;
    auto& current = published_uids_[0];
    if (current.insert(uid).second &&
        static_cast<int64_t>(current.size()) >= options_.host_lookup_filter_size) {
        // Two generations bound memory; older users are assumed gone from the
        // CPU tier.
        published_uids_[1] = std::move(current);
        current = {};
    }
}

bool ExportKVCacheRuntime::maybe_published_locked(int64_t uid) const {
    if (untrusted_host_uids_.count(uid)) return false;
    return !options_.host_lookup_filter || published_uids_[0].count(uid) ||
           published_uids_[1].count(uid);
}

void ExportKVCacheRuntime::disable_host_tier_locked(const std::string& reason) {
    if (host_disabled_) return;
    // The FlexKV protocol cannot resynchronize after a timeout or an
    // unexpected reply: this runtime never uses the CPU tier again.
    host_disabled_ = true;
    host_error_ = reason;
    warn("FlexKV host tier disabled: " + reason);
    // Published prefixes cannot be restored any more: evict whole users
    // instead of stripping them.
    gpu_kvcache_->forget_offloaded();
    const auto failed = static_cast<int64_t>(KVResponseStatus::FAILED);
    for (auto& publication : pending_) {
        for (const auto& row : publication.rows) {
            abandon_publication_locked(row);
            log_completion_locked(row.uid, row.handle, failed);
            ++publications_failed_;
        }
    }
    pending_.clear();
    for (const auto& put : inflight_) {
        PublishRow row;
        row.uid = put.uid;
        row.pages = put.pages;
        abandon_publication_locked(row);
        log_completion_locked(put.uid, put.handle, failed);
        ++publications_failed_;
    }
    inflight_.clear();
    // Match records can be neither launched nor cancelled any more, and
    // onboarding transfers may still write their pages: keep them quarantined.
    for (auto& entry : requests_) {
        entry.second->matches.clear();
        entry.second->onboards.clear();
    }
    for (auto& entry : onboards_) quarantine_onboard_locked(entry.second);
    onboards_.clear();
    state_cv_.notify_all();
}

void ExportKVCacheRuntime::worker_loop() {
    std::unique_lock<std::mutex> lock(mu_);
    try {
        // Event queries need no current device, but keep CUDA calls on ours.
        c10::cuda::set_device(static_cast<c10::DeviceIndex>(device_index_));
    } catch (const std::exception& failure) {
        warn(std::string("transfer worker could not select its device: ") + failure.what());
    }
    while (!stop_worker_) {
        try {
            // Send ready publications without mu_, so requests are not delayed.
            auto rows = take_ready_publications_locked();
            if (!rows.empty()) {
                sending_rows_ += static_cast<int64_t>(rows.size());
                const bool disabled = host_disabled_;
                lock.unlock();
                std::vector<int64_t> tasks;
                std::string error;
                if (!disabled) {
                    try {
                        std::lock_guard<std::mutex> rpc(rpc_mu_);
                        for (auto& row : rows) {
                            tasks.push_back(flexkv_client_->put_async(
                                lookup_token_index_.slice(0, 0, row.length),
                                at::from_blob(row.slots.data(), {row.length}, at::kLong),
                                std::nullopt, {user_namespace(row.uid)}));
                        }
                    } catch (const std::exception& failure) {
                        error = failure.what();
                    }
                }
                lock.lock();
                sending_rows_ -= static_cast<int64_t>(rows.size());
                record_sent_puts_locked(rows, tasks, error);
                if (next_reap_ <= Clock::now()) next_reap_ = Clock::now() + options_.reap_interval;
                state_cv_.notify_all();
            }
            // Reap between requests; during one only when overdue.
            const auto now = Clock::now();
            const bool due = (!inflight_.empty() || !quarantine_.empty()) && now >= next_reap_ &&
                             !reap_in_progress_ && !host_disabled_ &&
                             (active_requests_ == 0 || now >= next_reap_ + 4 * options_.reap_interval);
            if (due) reap_now_locked(lock);
        } catch (const std::exception& failure) {
            if (!lock.owns_lock()) lock.lock();
            reap_in_progress_ = false;
            state_cv_.notify_all();
            disable_host_tier_locked(std::string("transfer worker: ") + failure.what());
        }
        if (stop_worker_) break;
        if (!pending_.empty()) {
            worker_cv_.wait_for(lock, kProducerPoll);
        } else if (!inflight_.empty() || (!quarantine_.empty() && !host_disabled_)) {
            // A request's end wakes the worker.
            auto wake = next_reap_;
            if (active_requests_ > 0) wake += 4 * options_.reap_interval;
            worker_cv_.wait_until(lock, std::max(wake, Clock::now() + kPollSleep));
        } else {
            worker_cv_.wait(lock, [this] {
                return stop_worker_ || !pending_.empty() || !inflight_.empty() ||
                       (!quarantine_.empty() && !host_disabled_);
            });
        }
    }
}

at::Tensor ExportKVCacheRuntime::offload_kvcache_reap_completed() {
    std::lock_guard<std::mutex> lock(mu_);
    check_open();
    auto rows = at::empty({static_cast<int64_t>(completions_.size()), 3},
                          at::TensorOptions().dtype(at::kLong));
    auto* data = rows.data_ptr<int64_t>();
    for (const auto& completion : completions_) {
        std::copy(completion.begin(), completion.end(), data);
        data += 3;
    }
    completions_.clear();
    return rows;
}

at::Tensor ExportKVCacheRuntime::offload_kvcache_flush() {
    {
        std::unique_lock<std::mutex> lock(mu_);
        check_open();
        const auto deadline = Clock::now() + options_.drain_timeout;
        while (pending_publication_rows_locked() > 0) {
            start_publications_locked(lock);
            if (pending_publication_rows_locked() == 0) break;
            TORCH_CHECK(!host_disabled_, "KV-cache flush: FlexKV failed: ", host_error_);
            TORCH_CHECK(Clock::now() < deadline, "KV-cache flush timed out with ",
                        pending_publication_rows_locked(), " publications pending");
            if (!reap_now_locked(lock)) state_cv_.wait_for(lock, kPollSleep);
        }
        TORCH_CHECK(!host_disabled_, "KV-cache flush: the FlexKV CPU tier is disabled (",
                    host_error_, "); pending publications were dropped");
    }
    return offload_kvcache_reap_completed();
}

at::Tensor ExportKVCacheRuntime::runtime_stats() {
    std::lock_guard<std::mutex> lock(mu_);
    const std::vector<int64_t> values = {
        publications_sent_,
        publications_completed_,
        publications_failed_,
        publications_dropped_,
        pending_publication_rows_locked(),
        static_cast<int64_t>(quarantine_.size()),
        rollbacks_,
        completions_dropped_,
        host_disabled_ ? 1 : 0,
        user_waits_,
        requests_revoked_,
    };
    auto stats = at::empty({static_cast<int64_t>(values.size())},
                           at::TensorOptions().dtype(at::kLong));
    std::copy(values.begin(), values.end(), stats.data_ptr<int64_t>());
    return stats;
}

std::vector<at::Tensor> ExportKVCacheRuntime::get_kvcache_tables() { return cache_tables_; }

int64_t ExportKVCacheRuntime::get_num_offload_tasks() {
    std::lock_guard<std::mutex> lock(mu_);
    return pending_publication_rows_locked();
}

void ExportKVCacheRuntime::evict_kvcache(at::Tensor user_ids, bool evict_gpu_only) {
    // The CPU tier has no eviction RPC: evict_gpu_only=false behaves the same.
    (void)evict_gpu_only;
    check_cpu_long(user_ids, "user_ids");
    std::unique_lock<std::mutex> lock(mu_);
    check_open();
    // Evicting ends this thread's request; its unwaited GETs are abandoned.
    if (auto* request = find_request_locked()) end_request_locked(*request, /*commit=*/false);
    const auto* ids = user_ids.data_ptr<int64_t>();
    for (int64_t row = 0; row < user_ids.numel(); ++row) {
        wait_until_evictable_locked(lock, ids[row], nullptr);
        gpu_kvcache_->evict(ids[row]);
    }
    note_freed_users_locked();
}

void ExportKVCacheRuntime::shutdown_runtime() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) return;
        closing_ = true;  // later operators fail; requests in progress end below
    }
    stop_worker();
    std::unique_lock<std::mutex> lock(mu_);
    for (auto& entry : requests_) end_request_locked(*entry.second, /*commit=*/false);
    for (auto& entry : onboards_) quarantine_onboard_locked(entry.second);
    onboards_.clear();
    if (!drain_locked(lock, Clock::now() + options_.drain_timeout)) {
        TORCH_CHECK(false, "KV-cache shutdown could not retire ", pending_publication_rows_locked(),
                    " publications and ", quarantine_.size(),
                    " onboard transfers; the cache storage is kept so shutdown can be retried");
    }
    retain_storage_locked();
    // No kernel of this process may still use the cache storage.
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index_));
    c10::cuda::device_synchronize();
    closed_ = true;
}

} // namespace kvcache_manager
