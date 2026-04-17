//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Benchmark: AoT vs JIT first-execution latency
//
// For each algorithm, measures wall-clock time for the complete first execution:
//   JIT  = compile() + load() + execute() + sync
//   AoT  = load_file()        + execute() + sync
//
// AoT files are produced during the JIT phase so the benchmark is self-contained.
// Correctness of the output is asserted for both paths.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "test_util.h"
#include <c2h/catch2_test_helper.h>
#include <cccl/c/merge_sort.h>
#include <cccl/c/radix_sort.h>
#include <cccl/c/reduce.h>
#include <cccl/c/scan.h>

namespace fs = std::filesystem;
using clk    = std::chrono::steady_clock;

static double ms_since(clk::time_point t0)
{
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static void print_row(const char* algo, double jit_ms, double aot_ms)
{
  std::printf("  %-26s  JIT: %7.1f ms   AoT: %7.3f ms   speedup: %6.0fx\n", algo, jit_ms, aot_ms, jit_ms / aot_ms);
  std::fflush(stdout);
}

// Runs execute(nullptr, &size) to query temp storage, allocates, then runs execute(ptr, &size).
// Includes cudaDeviceSynchronize(). Suitable for use inside a timed block.
#define WITH_TEMP(execute)                                     \
  do                                                           \
  {                                                            \
    size_t _tmp_bytes = 0;                                     \
    REQUIRE(CUDA_SUCCESS == (execute) (nullptr, &_tmp_bytes)); \
    void* _d_tmp = nullptr;                                    \
    if (_tmp_bytes > 0)                                        \
    {                                                          \
      REQUIRE(cudaSuccess == cudaMalloc(&_d_tmp, _tmp_bytes)); \
    }                                                          \
    REQUIRE(CUDA_SUCCESS == (execute) (_d_tmp, &_tmp_bytes));  \
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());           \
    if (_d_tmp)                                                \
    {                                                          \
      REQUIRE(cudaSuccess == cudaFree(_d_tmp));                \
    }                                                          \
  } while (false)

C2H_TEST("AoT vs JIT first-execution latency", "[bench_aot]")
{
  cudaDeviceProp prop{};
  REQUIRE(cudaSuccess == cudaGetDeviceProperties(&prop, 0));
  const int cc_major = prop.major;
  const int cc_minor = prop.minor;

  constexpr uint64_t N = 1 << 20; // 1 M elements
  const auto tmp       = fs::temp_directory_path();

  std::printf(
    "\n--- AoT vs JIT first-execution latency  (SM %d%d, N=%llu) ---\n", cc_major, cc_minor, (unsigned long long) N);
  std::printf("  %-26s  %-20s  %-18s  %s\n", "algorithm", "JIT (compile+load+run)", "AoT (load+run)", "speedup");
  std::printf("  %s\n", std::string(78, '-').c_str());
  std::fflush(stdout);

  // ── reduce ───────────────────────────────────────────────────────────────
  // Input: N x 1s.  Op: plus.  Init: 0.  Expected output: N.
  {
    const std::vector<int32_t> h_in(N, 1);
    pointer_t<int32_t> d_in(h_in), d_out(1);
    value_t<int32_t> init_val{0};
    auto op             = make_operation("op", get_reduce_op(CCCL_INT32));
    cccl_op_t op_c      = op;
    cccl_iterator_t in_ = d_in, out_ = d_out;
    cccl_value_t init_ = init_val;
    const auto path    = (tmp / "bench_reduce.cclb").string();

    // JIT
    cccl_device_reduce_build_result_t build{};
    auto t0 = clk::now();
    REQUIRE(
      CUDA_SUCCESS
      == cccl_device_reduce_compile(
        &build,
        in_,
        out_,
        op_c,
        init_,
        CCCL_RUN_TO_RUN,
        cc_major,
        cc_minor,
        TEST_CUB_PATH,
        TEST_THRUST_PATH,
        TEST_LIBCUDACXX_PATH,
        TEST_CTK_PATH,
        nullptr));
    REQUIRE(CUDA_SUCCESS == cccl_device_reduce_load(&build));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_reduce(build, tmp, sz, in_, out_, N, op_c, init_, nullptr);
    });
    const double jit_ms = ms_since(t0);
    REQUIRE(d_out[0] == int32_t(N));

    REQUIRE(CUDA_SUCCESS == cccl_device_reduce_save(&build, path.c_str()));
    REQUIRE(CUDA_SUCCESS == cccl_device_reduce_cleanup(&build));

    // AoT
    t0 = clk::now();
    REQUIRE(CUDA_SUCCESS == cccl_device_reduce_load_file(&build, path.c_str()));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_reduce(build, tmp, sz, in_, out_, N, op_c, init_, nullptr);
    });
    const double aot_ms = ms_since(t0);
    REQUIRE(d_out[0] == int32_t(N));
    REQUIRE(CUDA_SUCCESS == cccl_device_reduce_cleanup(&build));

    print_row("reduce (int32)", jit_ms, aot_ms);
  }

  // ── scan ─────────────────────────────────────────────────────────────────
  // Input: N x 1s.  Op: plus.  Exclusive, init=0.
  // Expected: output[0]=0, output[N-1]=N-1.
  {
    const std::vector<int32_t> h_in(N, 1);
    pointer_t<int32_t> d_in(h_in), d_out(N);
    value_t<int32_t> init_val{0};
    auto op             = make_operation("op", get_reduce_op(CCCL_INT32));
    cccl_op_t op_c      = op;
    cccl_iterator_t in_ = d_in, out_ = d_out;
    cccl_value_t init_ = init_val;
    const auto path    = (tmp / "bench_scan.cclb").string();

    // JIT
    cccl_device_scan_build_result_t build{};
    auto t0 = clk::now();
    REQUIRE(
      CUDA_SUCCESS
      == cccl_device_scan_compile(
        &build,
        in_,
        out_,
        op_c,
        get_type_info<int32_t>(),
        /*force_inclusive=*/false,
        CCCL_VALUE_INIT,
        cc_major,
        cc_minor,
        TEST_CUB_PATH,
        TEST_THRUST_PATH,
        TEST_LIBCUDACXX_PATH,
        TEST_CTK_PATH,
        nullptr));
    REQUIRE(CUDA_SUCCESS == cccl_device_scan_load(&build));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_exclusive_scan(build, tmp, sz, in_, out_, N, op_c, init_, nullptr);
    });
    const double jit_ms = ms_since(t0);
    REQUIRE(d_out[0] == int32_t(0));
    REQUIRE(d_out[int(N) - 1] == int32_t(N - 1));

    REQUIRE(CUDA_SUCCESS == cccl_device_scan_save(&build, path.c_str()));
    REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));

    // AoT
    t0 = clk::now();
    REQUIRE(CUDA_SUCCESS == cccl_device_scan_load_file(&build, path.c_str()));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_exclusive_scan(build, tmp, sz, in_, out_, N, op_c, init_, nullptr);
    });
    const double aot_ms = ms_since(t0);
    REQUIRE(d_out[0] == int32_t(0));
    REQUIRE(d_out[int(N) - 1] == int32_t(N - 1));
    REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));

    print_row("scan (int32, excl.)", jit_ms, aot_ms);
  }

  // ── merge_sort ────────────────────────────────────────────────────────────
  // Input keys: [N, N-1, ..., 2, 1] (descending).  Keys-only (items = NullType).
  // Expected: keys_out[0]=1, keys_out[N-1]=N.
  {
    std::vector<int32_t> h_keys(N);
    std::iota(h_keys.rbegin(), h_keys.rend(), 1); // [N, N-1, ..., 1]
    pointer_t<int32_t> d_keys_in(h_keys), d_keys_out(N);

    // Null items iterator signals keys-only sort to the compiler and runtime.
    cccl_iterator_t null_items{};
    null_items.type       = cccl_iterator_kind_t::CCCL_POINTER;
    null_items.state      = nullptr;
    null_items.value_type = get_type_info<int32_t>();

    auto op            = make_operation("op", get_merge_sort_op(CCCL_INT32));
    cccl_op_t op_c     = op;
    cccl_iterator_t ki = d_keys_in, ko = d_keys_out;
    const auto path = (tmp / "bench_merge_sort.cclb").string();

    // JIT
    cccl_device_merge_sort_build_result_t build{};
    auto t0 = clk::now();
    REQUIRE(
      CUDA_SUCCESS
      == cccl_device_merge_sort_compile(
        &build,
        ki,
        null_items,
        ko,
        null_items,
        op_c,
        cc_major,
        cc_minor,
        TEST_CUB_PATH,
        TEST_THRUST_PATH,
        TEST_LIBCUDACXX_PATH,
        TEST_CTK_PATH,
        nullptr));
    REQUIRE(CUDA_SUCCESS == cccl_device_merge_sort_load(&build));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_merge_sort(build, tmp, sz, ki, null_items, ko, null_items, N, op_c, nullptr);
    });
    const double jit_ms = ms_since(t0);
    REQUIRE(d_keys_out[0] == int32_t(1));
    REQUIRE(d_keys_out[int(N) - 1] == int32_t(N));

    REQUIRE(CUDA_SUCCESS == cccl_device_merge_sort_save(&build, path.c_str()));
    REQUIRE(CUDA_SUCCESS == cccl_device_merge_sort_cleanup(&build));

    // AoT — re-scramble input so the sort does real work
    REQUIRE(cudaSuccess == cudaMemcpy(d_keys_in.ptr, h_keys.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
    t0 = clk::now();
    REQUIRE(CUDA_SUCCESS == cccl_device_merge_sort_load_file(&build, path.c_str()));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_merge_sort(build, tmp, sz, ki, null_items, ko, null_items, N, op_c, nullptr);
    });
    const double aot_ms = ms_since(t0);
    REQUIRE(d_keys_out[0] == int32_t(1));
    REQUIRE(d_keys_out[int(N) - 1] == int32_t(N));
    REQUIRE(CUDA_SUCCESS == cccl_device_merge_sort_cleanup(&build));

    print_row("merge_sort (int32, keys)", jit_ms, aot_ms);
  }

  // ── radix_sort ────────────────────────────────────────────────────────────
  // Input keys: [N, N-1, ..., 2, 1] (descending).  Keys-only, ascending.
  // is_overwrite_okay=false: result always in d_keys_out.
  // Expected: keys_out[0]=1, keys_out[N-1]=N.
  {
    std::vector<int32_t> h_keys(N);
    std::iota(h_keys.rbegin(), h_keys.rend(), 1); // [N, N-1, ..., 1]
    pointer_t<int32_t> d_keys_in(h_keys), d_keys_out(N);

    cccl_iterator_t ki = d_keys_in, ko = d_keys_out;
    cccl_iterator_t null_vals{};
    null_vals.type       = cccl_iterator_kind_t::CCCL_POINTER;
    null_vals.state      = nullptr;
    null_vals.value_type = get_type_info<int32_t>();
    cccl_op_t no_decomp{}; // name==nullptr → identity_decomposer_t
    const auto path = (tmp / "bench_radix_sort.cclb").string();
    int selector    = 0;

    // JIT
    cccl_device_radix_sort_build_result_t build{};
    auto t0 = clk::now();
    REQUIRE(
      CUDA_SUCCESS
      == cccl_device_radix_sort_compile(
        &build,
        CCCL_ASCENDING,
        ki,
        null_vals,
        no_decomp,
        /*decomposer_return_type=*/nullptr,
        cc_major,
        cc_minor,
        TEST_CUB_PATH,
        TEST_THRUST_PATH,
        TEST_LIBCUDACXX_PATH,
        TEST_CTK_PATH,
        nullptr));
    REQUIRE(CUDA_SUCCESS == cccl_device_radix_sort_load(&build));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_radix_sort(
        build,
        tmp,
        sz,
        ki,
        ko,
        null_vals,
        null_vals,
        no_decomp,
        N,
        0,
        32,
        /*is_overwrite_okay=*/false,
        &selector,
        nullptr);
    });
    const double jit_ms = ms_since(t0);
    REQUIRE(d_keys_out[0] == int32_t(1));
    REQUIRE(d_keys_out[int(N) - 1] == int32_t(N));

    REQUIRE(CUDA_SUCCESS == cccl_device_radix_sort_save(&build, path.c_str()));
    REQUIRE(CUDA_SUCCESS == cccl_device_radix_sort_cleanup(&build));

    // AoT — re-scramble input
    REQUIRE(cudaSuccess == cudaMemcpy(d_keys_in.ptr, h_keys.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
    t0 = clk::now();
    REQUIRE(CUDA_SUCCESS == cccl_device_radix_sort_load_file(&build, path.c_str()));
    WITH_TEMP([&](void* tmp, size_t* sz) {
      return cccl_device_radix_sort(
        build,
        tmp,
        sz,
        ki,
        ko,
        null_vals,
        null_vals,
        no_decomp,
        N,
        0,
        32,
        /*is_overwrite_okay=*/false,
        &selector,
        nullptr);
    });
    const double aot_ms = ms_since(t0);
    REQUIRE(d_keys_out[0] == int32_t(1));
    REQUIRE(d_keys_out[int(N) - 1] == int32_t(N));
    REQUIRE(CUDA_SUCCESS == cccl_device_radix_sort_cleanup(&build));

    print_row("radix_sort (int32, keys)", jit_ms, aot_ms);
  }

  std::printf("  %s\n\n", std::string(78, '-').c_str());
}
