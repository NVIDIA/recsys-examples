// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "host_read.h"
#include "host_row_copy.h"
#include "private_stream.h"
#include <ATen/cuda/CUDAEvent.h>
#include <algorithm>
#include <array>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <torch/extension.h>

namespace dyn_emb {
namespace {
constexpr int64_t kChunkRows = 32768;

struct Gather {
  const int64_t *src;
  char *dst;
  const std::vector<int> &cores;
  int64_t count, row_bytes;
};

void CUDART_CB gather_rows(void *ctx) {
  std::unique_ptr<Gather> job(static_cast<Gather *>(ctx));
  const auto &g = *job;
#ifdef __x86_64__
  const bool streaming = __builtin_cpu_supports("avx512f") && g.row_bytes % 64 == 0;
#endif
#pragma omp parallel num_threads(g.cores.size())
  {
    cpu_set_t previous, target;
    CPU_ZERO(&target);
    CPU_SET(g.cores[omp_get_thread_num()], &target);
    const auto thread = pthread_self();
    const bool rebound =
        pthread_getaffinity_np(thread, sizeof(previous), &previous) == 0 &&
        pthread_setaffinity_np(thread, sizeof(target), &target) == 0;
#pragma omp for schedule(static) nowait
    for (int64_t i = 0; i < g.count; ++i) {
      if (i + 6 < g.count && g.src[i + 6]) {
        auto ahead = reinterpret_cast<const char *>(g.src[i + 6]);
        for (int64_t j = 0; j < g.row_bytes; j += 64)
          __builtin_prefetch(ahead + j);
      }
      if (!g.src[i])
        continue;
      auto src = reinterpret_cast<const char *>(g.src[i]);
      auto dst = g.dst + i * g.row_bytes;
#ifdef __x86_64__
      if (streaming) {
        stream_host_row(dst, src, g.row_bytes);
        continue;
      }
#endif
      std::memcpy(dst, src, g.row_bytes);
    }
#ifdef __x86_64__
    if (streaming)
      _mm_sfence();
#endif
    if (rebound)
      pthread_setaffinity_np(thread, sizeof(previous), &previous);
  }
}

// One reader per backing/cache pair. Placement serializes submissions under the
// table gate.
class HostRowReader {
public:
  HostRowReader(const std::vector<at::Tensor> &host,
                const std::vector<at::Tensor> &cache, std::vector<int> cores)
      : cores_(std::move(cores)), cache_tables_(cache),
        device_(host.at(0).get_device()),
        reader_stream_(device_), fill_stream_(device_) {
    TORCH_CHECK(host.size() == cache.size() && !cores_.empty(),
                "invalid host reader configuration");
    for (auto cpu : cores_)
      TORCH_CHECK(cpu >= 0 && cpu < CPU_SETSIZE, "invalid gather CPU");
    c10::cuda::CUDAGuard guard(device_);
    static_assert(sizeof(ReadTable) == 4 * sizeof(int64_t));
    std::vector<ReadTable> descriptors(host.size());
    for (size_t t = 0; t < host.size(); ++t) {
      const auto &h = host[t], &c = cache[t];
      for (const auto &v : {h, c})
        TORCH_CHECK(v.is_cuda() && v.device() == host[0].device() &&
                        v.dim() == 2 && v.is_contiguous() &&
                        v.scalar_type() == host[0].scalar_type() &&
                        v.size(1) == host[0].size(1),
                    "host reader requires uniform contiguous rows");
      cudaPointerAttributes source{}, destination{};
      C10_CUDA_CHECK(cudaPointerGetAttributes(&source, h.data_ptr()));
      TORCH_CHECK(source.type == cudaMemoryTypeHost && source.hostPointer,
                  "backing must be mapped host memory");
      C10_CUDA_CHECK(cudaPointerGetAttributes(&destination, c.data_ptr()));
      TORCH_CHECK(
          destination.type == cudaMemoryTypeDevice &&
              reinterpret_cast<uintptr_t>(c.data_ptr()) % sizeof(int4) == 0,
          "cache must have 16-byte aligned device rows");
      descriptors[t] = {reinterpret_cast<int64_t>(source.hostPointer),
                        reinterpret_cast<int64_t>(c.data_ptr()), h.size(0),
                        c.size(0)};
    }
    row_bytes_ = host[0].size(1) * host[0].element_size();
    TORCH_CHECK(row_bytes_ > 0 && row_bytes_ % 16 == 0,
                "host reader needs 16-byte aligned rows");
    tables_ = at::from_blob(
                  descriptors.data(), {static_cast<int64_t>(host.size()), 4},
                  at::TensorOptions().dtype(at::kLong).device(at::kCPU))
                  .to(host[0].device());
  }

  ~HostRowReader() {
    if (done_.isCreated())
      cudaEventSynchronize(done_.event());
  }

  void submit(const at::Tensor &rows, const at::Tensor &tids,
              const at::Tensor &slots) {
    const auto n = rows.numel();
    for (const auto &v : {rows, tids, slots})
      TORCH_CHECK(v.device() == tables_.device() &&
                      v.scalar_type() == at::kLong && v.dim() == 1 &&
                      v.is_contiguous() && v.numel() == n,
                  "invalid host read indices");
    if (!n)
      return;
    c10::cuda::CUDAGuard guard(device_);
    auto producer = c10::cuda::getCurrentCUDAStream(device_);
    auto reader = reader_stream_.get();
    auto fill = fill_stream_.get();
    for (const auto &v : {rows, tids, slots})
      c10::cuda::CUDACachingAllocator::recordStream(v.storage().data_ptr(),
                                                    reader);
    if (n > capacity_rows_) {
      done_.synchronize();
      reserve(n);
    }
    ready_.record(producer);
    ready_.block(reader);
    done_.block(reader);
    try {
      auto src = addresses_.data_ptr<int64_t>(), dst = src + capacity_rows_;
      plan_host_reads(reinterpret_cast<const ReadTable *>(tables_.data_ptr<int64_t>()),
                      tables_.size(0), row_bytes_, rows.data_ptr<int64_t>(),
                      tids.data_ptr<int64_t>(), slots.data_ptr<int64_t>(), src, dst, n,
                      reader);
      auto host_src = host_addresses_.data_ptr<int64_t>();
      C10_CUDA_CHECK(cudaMemcpyAsync(host_src, src, n * sizeof(int64_t),
                                     cudaMemcpyDeviceToHost, reader));
      auto host = static_cast<char *>(payload_.data_ptr()),
           stage = static_cast<char *>(stage_.data_ptr());
      // Gather the next chunk while the copy engine consumes this one.
      for (int64_t row_begin = 0, chunk_idx = 0; row_begin < n;
           row_begin += kChunkRows, ++chunk_idx) {
        auto buffer_idx = chunk_idx % copied_.size();
        auto dst_host = host + buffer_idx * kChunkRows * row_bytes_;
        auto count = std::min(kChunkRows, n - row_begin);
        copied_[buffer_idx].block(reader);
        auto job = std::make_unique<Gather>(
            Gather{host_src + row_begin, dst_host, cores_, count, row_bytes_});
        C10_CUDA_CHECK(cudaLaunchHostFunc(reader, gather_rows, job.get()));
        job.release();
        gathered_.record(reader);
        gathered_.block(fill);
        C10_CUDA_CHECK(cudaMemcpyAsync(stage + row_begin * row_bytes_, dst_host,
                                       count * row_bytes_, cudaMemcpyHostToDevice,
                                       fill));
        copied_[buffer_idx].record(fill);
      }
      scatter_host_reads(stage, dst, row_bytes_, n, fill);
      done_.record(fill);
    } catch (...) {
      reader.synchronize();
      fill.synchronize();
      throw;
    }
  }

  void join() { done_.block(c10::cuda::getCurrentCUDAStream(device_)); }

private:
  void reserve(int64_t n) {
    const int64_t cap = ((n + kChunkRows - 1) / kChunkRows) * kChunkRows;
    auto pinned = at::TensorOptions().device(at::kCPU).pinned_memory(true);
    addresses_ = at::empty({2, cap}, tables_.options());
    host_addresses_ = at::empty({cap}, pinned.dtype(at::kLong));
    payload_ = at::empty({std::min<int64_t>(cap, 2 * kChunkRows), row_bytes_},
                         pinned.dtype(at::kByte));
    stage_ = at::empty({cap, row_bytes_}, tables_.options().dtype(at::kByte));
    capacity_rows_ = cap;
  }
  std::vector<int> cores_;
  std::vector<at::Tensor> cache_tables_;
  c10::DeviceIndex device_;
  PrivateStream reader_stream_, fill_stream_;
  at::cuda::CUDAEvent ready_, gathered_, done_;
  std::array<at::cuda::CUDAEvent, 2> copied_;
  at::Tensor tables_, addresses_, host_addresses_, payload_, stage_;
  int64_t row_bytes_, capacity_rows_ = 0;
};
} // namespace
} // namespace dyn_emb

void bind_host_row_reader(pybind11::module &m) {
  pybind11::class_<dyn_emb::PrivateStream>(m, "_PrivateStream")
      .def(pybind11::init<c10::DeviceIndex>())
      .def_property_readonly("ptr", [](const dyn_emb::PrivateStream &stream) {
        return reinterpret_cast<uintptr_t>(stream.get().stream());
      });
  m.def("host_read_pci_bus_id", [](int device) {
    char bus_id[32];
    C10_CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device));
    return std::string(bus_id);
  });
  pybind11::class_<dyn_emb::HostRowReader>(m, "HostRowReader")
      .def(pybind11::init<const std::vector<at::Tensor> &,
                          const std::vector<at::Tensor> &, std::vector<int>>())
      .def("submit", &dyn_emb::HostRowReader::submit)
      .def("join", &dyn_emb::HostRowReader::join);
}
