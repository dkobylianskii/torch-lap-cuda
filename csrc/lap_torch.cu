#include <algorithm>
#include <optional>
#include <type_traits>
#include <torch/torch.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Dispatch_v2.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "LAP/sap_kernels.cuh"

// Padded, rectangular batch: problem b uses cost[b, :n_rows[b], :n_cols[b]].
// n_rows / n_cols may be nullopt, in which case nr_const / nc_const is used for every problem.
// Returns [B, R] int64: the column matched to each row, or -1. Runs on the current
// stream without host synchronization.
torch::Tensor solve_lap(torch::Tensor const& cost, std::optional<torch::Tensor> const& n_rows,
                        std::optional<torch::Tensor> const& n_cols, int64_t nr_const, int64_t nc_const,
                        int64_t threads_per_problem, bool transposed_copy, int64_t precision) {
  TORCH_CHECK(cost.is_cuda(), "cost must be a CUDA tensor");
  TORCH_CHECK(cost.dim() == 3, "cost must be 3D [B, R, C]");
  auto dtype = cost.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble || dtype == at::kHalf || dtype == at::kBFloat16 ||
                  dtype == at::kInt || dtype == at::kLong,
              "solve_lap: expected cost dtype to be one of int32, int64, float16, bfloat16, float32, float64, but got ",
              dtype);
  const int64_t B = cost.size(0), R = cost.size(1), C = cost.size(2);
  TORCH_CHECK(R < (1 << 30) && C < (1 << 30), "solve_lap: matrix too large");
  TORCH_CHECK(!n_rows || (n_rows->dim() == 1 && n_rows->size(0) == B), "n_rows must have shape [B]");
  TORCH_CHECK(!n_cols || (n_cols->dim() == 1 && n_cols->size(0) == B), "n_cols must have shape [B]");
  const int nr_c = (int)std::clamp<int64_t>(nr_const, 0, R);
  const int nc_c = (int)std::clamp<int64_t>(nc_const, 0, C);

  at::cuda::CUDAGuard guard(cost.device());
  auto out = at::empty({B, R}, cost.options().dtype(at::kLong));
  if (B == 0 || R == 0) return out;
  if (C == 0 || (!n_rows && nr_c == 0) || (!n_cols && nc_c == 0)) {
    out.fill_(-1);
    return out;
  }

  auto c = cost.contiguous();
  torch::Tensor nr, nc;
  if (n_rows) nr = n_rows->to(cost.device(), at::kLong).contiguous();
  if (n_cols) nc = n_cols->to(cost.device(), at::kLong).contiguous();
  const int64_t *nr_ptr = n_rows ? nr.data_ptr<int64_t>() : nullptr;
  const int64_t *nc_ptr = n_cols ? nc.data_ptr<int64_t>() : nullptr;

  // Problems with fewer valid columns than rows are searched over columns; a transposed copy
  // of their valid blocks makes those reads coalesced. Skipped when no problem needs it.
  const bool do_transpose = transposed_copy && (nc_ptr ? 0 : nc_c) < (nr_ptr ? R : nr_c);
  torch::Tensor cT;
  if (do_transpose) cT = at::empty({B, C, R}, cost.options());

  // Launch the largest problems (by the side the search iterates over) first; no sort when
  // all problems have the same size.
  torch::Tensor order;
  if (B > 1 && (nr_ptr || nc_ptr)) {
    auto side = nr_ptr && nc_ptr ? at::minimum(nr.clamp(0, R), nc.clamp(0, C))
                : nr_ptr         ? nr.clamp(0, std::min<int64_t>(R, nc_c))
                                 : nc.clamp(0, std::min<int64_t>(C, nr_c));
    order = std::get<1>(side.sort(/*dim=*/0, /*descending=*/true));
  }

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

  // float32 bookkeeping for float32/float16/bfloat16 costs: precision 2 ("single") always,
  // 0 ("auto") on GPUs whose FP64 throughput is far below FP32, 1 ("double") never.
  TORCH_CHECK(precision >= 0 && precision <= 2, "precision must be 0 (auto), 1 (double) or 2 (single)");
  int fp64_ratio = 1;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&fp64_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio,
                                        cost.device().index()));
  const bool single = precision == 2 || (precision == 0 && fp64_ratio > 4);
  const cudaDeviceProp *prop = at::cuda::getDeviceProperties(cost.device().index());  // cached

  AT_DISPATCH_V2(dtype, "solve_lap", AT_WRAP([&] {
    // Generic lambdas, so that `if constexpr` below only instantiates the kernels in use.
    auto launch = [&](auto scalar_tag, auto acc_tag) {
      using T = decltype(scalar_tag);
      using A = decltype(acc_tag);
      auto kernel = K == 1 ? sap::solve_padded<T, A, 1>
                  : K == 2 ? sap::solve_padded<T, A, 2>
                  : K == 4 ? sap::solve_padded<T, A, 4>
                           : sap::solve_padded<T, A, 8>;
      cudaFuncAttributes attr;
      C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
      // The Jonker-Volgenant start needs extra shared memory; without it the search starts
      // from the row minima only.
      const size_t max_smem = prop->sharedMemPerBlockOptin - attr.sharedSizeBytes;
      const bool use_arr = sap::shared_bytes<T, A>(M, N, true) <= max_smem;
      const size_t smem = sap::shared_bytes<T, A>(M, N, use_arr);
      TORCH_CHECK(smem <= max_smem, "solve_lap: problem too large for shared memory (max(R, C) = ", M, ")");
      if (smem > (size_t)attr.maxDynamicSharedSizeBytes)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
      const T *cT_ptr = do_transpose ? cT.data_ptr<T>() : nullptr;
      if (do_transpose) {
        const dim3 grid((unsigned)B, (unsigned)((C + 31) / 32), (unsigned)((R + 31) / 32));
        sap::transpose_valid<T><<<grid, dim3(32, 8), 0, stream>>>(
            c.data_ptr<T>(), cT.data_ptr<T>(), (int)R, (int)C, nr_ptr, nc_ptr, nr_c, nc_c);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      kernel<<<(unsigned)B, threads, smem, stream>>>(
          c.data_ptr<T>(), cT_ptr, (int)R, (int)C, nr_ptr, nc_ptr, nr_c, nc_c,
          order.defined() ? order.data_ptr<int64_t>() : nullptr, use_arr, out.data_ptr<int64_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    auto pick_acc = [&](auto scalar_tag) {
      using T = decltype(scalar_tag);
      if constexpr (std::is_same<T, float>::value || std::is_same<T, at::Half>::value ||
                    std::is_same<T, at::BFloat16>::value) {
        if (single) launch(scalar_tag, float{});
        else launch(scalar_tag, double{});
      } else {
        launch(scalar_tag, typename sap::Acc<T>::type{});
      }
    };
    pick_acc(scalar_t{});
  }), AT_EXPAND(AT_FLOATING_TYPES), at::kHalf, at::kBFloat16, at::kInt, at::kLong);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("solve_lap", &solve_lap,
        "Exact LAP for a batch of padded rectangular cost matrices (shortest augmenting path)",
        pybind11::arg("cost"), pybind11::arg("n_rows") = std::nullopt,
        pybind11::arg("n_cols") = std::nullopt, pybind11::arg("nr_const") = 0,
        pybind11::arg("nc_const") = 0, pybind11::arg("threads_per_problem") = 0,
        pybind11::arg("transposed_copy") = true, pybind11::arg("precision") = 0);
}
