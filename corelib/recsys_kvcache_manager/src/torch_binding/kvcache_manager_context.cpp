#include "kvcache_manager_context.h"
#include "export_kvcache_runtime.h"

#include <mutex>

namespace kvcache_manager {

namespace {

std::mutex& runtime_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::shared_ptr<IKVCacheRuntime>& runtime_slot() {
    static std::shared_ptr<IKVCacheRuntime> runtime;
    return runtime;
}

} // namespace

KVCacheRuntimeContext& KVCacheRuntimeContext::instance() {
    static KVCacheRuntimeContext context;
    return context;
}

std::shared_ptr<IKVCacheRuntime> KVCacheRuntimeContext::manager() const {
    std::lock_guard<std::mutex> lock(runtime_mutex());
    auto& runtime = runtime_slot();
    if (!runtime) runtime = std::make_shared<ExportKVCacheRuntime>();
    return runtime;
}

void KVCacheRuntimeContext::clear_manager() { shutdown_current(); }

void KVCacheRuntimeContext::shutdown_current() {
    std::lock_guard<std::mutex> lock(runtime_mutex());
    auto& runtime = runtime_slot();
    if (!runtime) return;
    // A throw keeps the runtime, whose storage FlexKV may still access.
    runtime->shutdown_runtime();
    runtime.reset();
}

} // namespace kvcache_manager
