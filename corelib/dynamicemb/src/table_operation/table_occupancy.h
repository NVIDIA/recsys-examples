// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <optional>

namespace dyn_emb::table {

// Scheduling hints for one generation of the main buckets. The table gate
// orders mutations and probes. Neither estimate decides whether a key fits.
class TableOccupancy {
 public:
  // Standalone placement has no host result. Request a sample immediately,
  // but let the paired cache wait cancel this request if storage did not grow.
  // Never cancel a refresh requested by an earlier or later mutation.
  uint64_t record_storage_placement() {
    const bool already_dirty = dirty_;
    mark_dirty();
    return already_dirty ? 0 : mutation_;
  }

  void confirm_size_unchanged(uint64_t mutation) {
    if (mutation && mutation == mutation_)
      dirty_ = false;
  }

  void invalidate() {
    estimated_size_.reset();
    // Keep the outstanding copy alive. Its result can still serve as a stale
    // load factor, but the cache's incremental accounting was lost.
    sample_delta_.reset();
    recount_after_erase_ = false;
    full_checked_ = false;
    mark_dirty();
  }

  // A keyed erase can remove at most one entry per request. Charge that
  // upper bound until a post-erase sample accounts for misses and duplicates.
  void record_key_erase(int64_t num_keys) {
    if (!num_keys)
      return;
    mark_dirty();
    recount_after_erase_ = true;
    if (estimated_size_)
      estimated_size_ = std::max<int64_t>(0, *estimated_size_ - num_keys);
    if (sample_delta_)
      *sample_delta_ -= num_keys;
  }

  double cached_load_factor(const at::Tensor &sizes, int64_t capacity) {
    if (capacity && (dirty_ || has_pending_sample()))
      refresh(sizes, capacity, Sampling::OnMutation);
    return load_factor_;
  }

  void record_cache_insert(int64_t inserted, int64_t evicted, int64_t capacity) {
    mark_dirty();
    const int64_t delta = inserted - evicted;
    if (estimated_size_)
      estimated_size_ = std::min(capacity, *estimated_size_ + delta);
    if (sample_delta_)
      *sample_delta_ += delta;
  }

  // Use the host estimate immediately, even while confirming the count.
  bool nearly_full(const at::Tensor &sizes, int64_t capacity) {
    if (!capacity)
      return false;
    if (has_pending_sample() || needs_confirmation(capacity))
      refresh(sizes, capacity, Sampling::OnThreshold);
    return estimated_size_ && *estimated_size_ >= kSortedLoadFactor * capacity;
  }

  bool has_pending_sample() const { return host_count_.defined(); }
  std::optional<int64_t> estimated_size() const { return estimated_size_; }

 private:
  enum class Sampling { OnMutation, OnThreshold };
  static constexpr double kSortedLoadFactor = 0.95;

  bool needs_confirmation(int64_t capacity) const {
    return !estimated_size_ || recount_after_erase_ ||
           (!full_checked_ && *estimated_size_ >= kSortedLoadFactor * capacity);
  }

  // Share one in-flight count between load-factor and cache queries. Do not
  // poll events or schedule copies while capturing a CUDA graph.
  void refresh(const at::Tensor &sizes, int64_t capacity, Sampling sampling) {
    const c10::cuda::CUDAGuard guard(sizes.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
      return;

    if (has_pending_sample()) {
      if (!count_ready_.query())
        return;
      const int64_t count = *host_count_.data_ptr<int64_t>();
      load_factor_ = static_cast<double>(count) / capacity;
      host_count_.reset();
      if (sample_delta_) {
        // The count precedes any later mutations on the stream. Keep the full
        // delta even when the provisional estimate was capped at capacity.
        estimated_size_ = std::clamp<int64_t>(count + *sample_delta_, 0, capacity);
        full_checked_ = count >= kSortedLoadFactor * capacity;
        sample_delta_.reset();
      }
    }

    if (sampling == Sampling::OnMutation ? !dirty_ : !needs_confirmation(capacity))
      return;
    auto count = sizes.sum(at::kLong);
    auto host = at::empty_like(
        count, count.options().device(at::kCPU).pinned_memory(true));
    host.copy_(count, /*non_blocking=*/true);
    count_ready_.record(stream);
    host_count_ = std::move(host);
    sample_delta_ = 0;
    recount_after_erase_ = false;
    if (!estimated_size_)
      estimated_size_ = 0;
    dirty_ = false;
  }

  void mark_dirty() {
    ++mutation_;
    dirty_ = true;
  }

  uint64_t mutation_ = 0;
  double load_factor_ = 0.0;
  bool dirty_ = true;
  at::Tensor host_count_;
  at::cuda::CUDAEvent count_ready_;
  std::optional<int64_t> sample_delta_;
  std::optional<int64_t> estimated_size_;
  bool full_checked_ = false;
  bool recount_after_erase_ = false;
};
} // namespace dyn_emb::table
