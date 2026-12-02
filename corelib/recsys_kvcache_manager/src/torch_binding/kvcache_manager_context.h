#pragma once

#include <memory>

namespace kvcache_manager {

class IKVCacheRuntime;

// Holds the process-wide runtime behind kvcache_manager_ops, created on first
// use. The runtime owns the GPU cache and the single FlexKV connection, so
// all threads share it; each thread runs one request at a time.
class __attribute__((visibility("default"))) KVCacheRuntimeContext {
public:
    static KVCacheRuntimeContext& instance();
    // Shuts down and releases the runtime, if one exists. If shutdown fails,
    // the runtime is kept so the call can be retried.
    static void shutdown_current();

    std::shared_ptr<IKVCacheRuntime> manager() const;
    void clear_manager();

private:
    KVCacheRuntimeContext() = default;
    ~KVCacheRuntimeContext() = default;
    KVCacheRuntimeContext(const KVCacheRuntimeContext&) = delete;
    KVCacheRuntimeContext& operator=(const KVCacheRuntimeContext&) = delete;
};

} // namespace kvcache_manager
