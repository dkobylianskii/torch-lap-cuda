#include <algorithm>
#include <type_traits>
#include <torch/torch.h>
#include <pybind11/pybind11.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Dispatch_v2.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "LAP/sap_kernels.cuh"

// Padded, rectangular batch: problem b uses cost[b, :n_rows[b], :n_cols[b]].
// Returns [B, R] int64: the column matched to each row, or -1. Runs on the current
// stream without host synchronization.
torch::Tensor solve_lap(torch::Tensor const& cost, torch::Tensor const& n_rows,
                               torch::Tensor const& n_cols, int64_t threads_per_problem,
                               bool transposed_copy, int64_t precision) {
  TORCH_CHECK(cost.is_cuda(), "cost must be a CUDA tensor");
  TORCH_CHECK(cost.dim() == 3, "cost must be 3D [B, R, C]");
  auto dtype = cost.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble || dtype == at::kHalf || dtype == at::kBFloat16 ||
                  dtype == at::kInt || dtype == at::kLong,
              "solve_lap: expected cost dtype to be one of int32, int64, float16, bfloat16, float32, float64, but got ",
              dtype);
  const int64_t B = cost.size(0), R = cost.size(1), C = cost.size(2);
  TORCH_CHECK(R < (1 << 30) && C < (1 << 30), "solve_lap: matrix too large");
  TORCH_CHECK(n_rows.dim() == 1 && n_rows.size(0) == B && n_cols.dim() == 1 && n_cols.size(0) == B,
              "n_rows and n_cols must have shape [B]");

  at::cuda::CUDAGuard guard(cost.device());
  auto out = at::empty({B, R}, cost.options().dtype(at::kLong));
  if (B == 0 || R == 0) return out;
  auto c = cost.contiguous();
  // Problems with fewer columns than rows are searched over columns; a transposed copy
  // makes those reads coalesced, otherwise they are strided.
  torch::Tensor cT;
  if (transposed_copy) cT = at::empty({B, C, R}, cost.options());  // filled per problem below
  auto nr = n_rows.to(cost.device(), at::kLong).contiguous();
  auto nc = n_cols.to(cost.device(), at::kLong).contiguous();
  // Launch the largest problems (by the side the search iterates over) first.
  auto order = std::get<1>(at::minimum(nr.clamp(0, R), nc.clamp(0, C)).sort(/*dim=*/0, /*descending=*/true));

  const int M = (int)std::max(R, C), N = (int)std::min(R, C);
  // Threads per problem (one block each): a multiple of 32; 0 picks the default.
  TORCH_CHECK(threads_per_problem >= 0 && threads_per_problem <= 1024 && threads_per_problem % 32 == 0,
              "threads_per_problem must be 0 or a multiple of 32 up to 1024");
  // A request below what 8 columns per thread need is raised to that minimum.
  const int min_threads = (int)std::min<int64_t>(1024, ((M + 7) / 8 + 31) / 32 * 32);
  const int threads = threads_per_problem > 0 ? std::max((int)threads_per_problem, min_threads)
                                              : (int)std::min<int64_t>(1024, (M + 31) / 32 * 32);
  auto stream = at::cuda::getCurrentCUDAStream();

  // Each thread owns K columns (kept in registers); K is a template parameter.
  const int K = threads >= M ? 1 : threads * 2 >= M ? 2 : threads * 4 >= M ? 4 : threads * 8 >= M ? 8 : 0;
  TORCH_CHECK(K > 0, "solve_lap: max(R, C) = ", M, " is above the supported 8192");

  // float32 bookkeeping for float32 costs: precision 2 ("single") always, 0 ("auto") on GPUs
  // whose FP64 throughput is far below FP32 (consumer/workstation cards), 1 ("double") never.
  TORCH_CHECK(precision >= 0 && precision <= 2, "precision must be 0 (auto), 1 (double) or 2 (single)");
  int fp64_ratio = 1;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&fp64_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio,
                                        cost.device().index()));
  const bool single = precision == 2 || (precision == 0 && fp64_ratio > 4);

  AT_DISPATCH_V2(dtype, "solve_lap", AT_WRAP([&] {
    auto launch = [&](auto acc_tag) {
      using A = decltype(acc_tag);
      const size_t smem = sap::shared_bytes<scalar_t, A>(M, N);
      auto kernel = K == 1 ? sap::solve_padded<scalar_t, A, 1>
                  : K == 2 ? sap::solve_padded<scalar_t, A, 2>
                  : K == 4 ? sap::solve_padded<scalar_t, A, 4>
                           : sap::solve_padded<scalar_t, A, 8>;
      int max_smem = 0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                            cost.device().index()));
      TORCH_CHECK(smem + 64 * (sizeof(A) + sizeof(int)) <= (size_t)max_smem,
                  "solve_lap: problem too large for shared memory (max(R, C) = ", M, ")");
      if (smem > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
      if (transposed_copy)
      {
        TORCH_CHECK(B <= 65535 && (R + 31) / 32 <= 65535, "solve_lap: batch too large for transposed_copy");
        const dim3 grid((unsigned)((C + 31) / 32), (unsigned)((R + 31) / 32), (unsigned)B);
        sap::transpose_valid<scalar_t><<<grid, dim3(32, 8), 0, stream>>>(
            c.data_ptr<scalar_t>(), cT.data_ptr<scalar_t>(), (int)R, (int)C, nr.data_ptr<int64_t>(),
            nc.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      kernel<<<B, threads, smem, stream>>>(c.data_ptr<scalar_t>(),
                                           transposed_copy ? cT.data_ptr<scalar_t>() : nullptr, (int)R,
                                           (int)C, nr.data_ptr<int64_t>(), nc.data_ptr<int64_t>(),
                                           order.data_ptr<int64_t>(), out.data_ptr<int64_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if constexpr (std::is_same<scalar_t, float>::value || std::is_same<scalar_t, at::Half>::value ||
                  std::is_same<scalar_t, at::BFloat16>::value)
    {
      if (single) launch(float{});
      else launch(double{});
    }
    else
    {
      launch(typename sap::Acc<scalar_t>::type{});
    }
  }), AT_EXPAND(AT_FLOATING_TYPES), at::kHalf, at::kBFloat16, at::kInt, at::kLong);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("solve_lap", &solve_lap,
        "Exact LAP for a batch of padded rectangular cost matrices (shortest augmenting path)",
        pybind11::arg("cost"), pybind11::arg("n_rows"), pybind11::arg("n_cols"),
        pybind11::arg("threads_per_problem") = 0, pybind11::arg("transposed_copy") = true,
        pybind11::arg("precision") = 0);
}