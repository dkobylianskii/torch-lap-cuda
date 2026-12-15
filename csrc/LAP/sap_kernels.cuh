#pragma once
// Batched exact LAP for padded, rectangular cost matrices.
//
// Shortest augmenting path with dual potentials (Crouse 2016, as in scipy's
// rectangular_lsap.cpp), one CUDA block per problem. Problem b uses only the block
// cost[b, :n_rows[b], :n_cols[b]]; nothing outside it is read, so padding may hold
// anything (NaN included). The smaller side is iterated: every row is matched when
// n_rows <= n_cols, otherwise every column is.
//
// Inside a block, thread t owns columns j = t + k * blockDim (k < K) and keeps their
// state in registers: dual v, path cost d, and "visited"/"assigned" bits. One Dijkstra
// step relaxes the owned columns from the current row, then takes a block-wide argmin.
// Shared memory holds what other threads read: row duals u, path (for the
// augmentation), and the assignment.
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <stdint.h>

// Two code paths, chosen per compiled architecture:
//  - sm_80+ (A100 and newer): warp argmin with redux.sync.
//  - older GPUs, or any GPU when built with -DSAP_FORCE_LEGACY (to test this path on new
//    hardware): warp argmin with shuffles.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || defined(SAP_FORCE_LEGACY))
#define SAP_LEGACY_PATH 1
#endif

namespace sap {

constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int ASSIGNED_BIT = 1 << 30;  // in argmin keys: prefer unassigned columns

// Path costs and duals are accumulated in double (float inputs) or int64 (int inputs).
// float32/float16/bfloat16 inputs can also use float accumulation (precision="single"): faster on
// GPUs with slow FP64 (consumer/workstation cards), but no longer exact on near-ties.
template <typename T> struct Acc { using type = double; };
template <> struct Acc<int32_t> { using type = int64_t; };
template <> struct Acc<int64_t> { using type = int64_t; };

template <typename A>
__device__ __forceinline__ A inf()
{
  using L = cuda::std::numeric_limits<A>;
  return L::has_infinity ? L::infinity() : L::max();
}

// Order-preserving maps of double / int64 to uint64, so a min can use integer reductions.
__device__ __forceinline__ uint64_t to_ordered(double x)
{
  const uint64_t b = (uint64_t)__double_as_longlong(x);
  return (b >> 63) ? ~b : (b | 0x8000000000000000ull);
}
__device__ __forceinline__ uint64_t to_ordered(int64_t x) { return (uint64_t)x ^ 0x8000000000000000ull; }
__device__ __forceinline__ uint64_t to_ordered(float x)
{
  const uint32_t b = (uint32_t)__float_as_int(x);
  return (uint64_t)((b >> 31) ? ~b : (b | 0x80000000u)) << 32;
}
__device__ __forceinline__ void from_ordered(uint64_t k, double &x)
{
  x = __longlong_as_double((long long)((k >> 63) ? (k & 0x7fffffffffffffffull) : ~k));
}
__device__ __forceinline__ void from_ordered(uint64_t k, int64_t &x) { x = (int64_t)(k ^ 0x8000000000000000ull); }
__device__ __forceinline__ void from_ordered(uint64_t k, float &x)
{
  const uint32_t o = (uint32_t)(k >> 32);
  x = __int_as_float((int)((o >> 31) ? (o & 0x7fffffffu) : ~o));
}

// Lexicographic min of (val, key >= 0) over the warp. On sm_80+ three redux.sync
// instructions: high word, low word, then key among the lanes that hold the minimum.
template <typename A>
__device__ __forceinline__ void warp_argmin(A &val, int &key)
{
#ifdef SAP_LEGACY_PATH  // shuffle reduction
  for (int off = 16; off > 0; off >>= 1)
  {
    A ov = __shfl_xor_sync(FULL_MASK, val, off);
    int ok = __shfl_xor_sync(FULL_MASK, key, off);
    if (ov < val || (ov == val && ok < key)) { val = ov; key = ok; }
  }
#else
  const uint64_t k = to_ordered(val);
  const unsigned hi = (unsigned)(k >> 32), lo = (unsigned)k;
  const unsigned min_hi = __reduce_min_sync(FULL_MASK, hi);
  const unsigned min_lo = __reduce_min_sync(FULL_MASK, hi == min_hi ? lo : 0xffffffffu);
  const bool holds_min = hi == min_hi && lo == min_lo;
  key = (int)__reduce_min_sync(FULL_MASK, holds_min ? (unsigned)key : 0xffffffffu);
  from_ordered(((uint64_t)min_hi << 32) | min_lo, val);
#endif
}

// Lexicographic min of (val, key) over the block; every thread gets the result.
// One barrier: each warp writes its result to rv/rk (32 entries), then every warp
// reduces those itself. Callers alternate between two rv/rk buffers so that a warp
// still reading one step's results cannot see the next step's writes.
template <typename A>
__device__ __forceinline__ void block_argmin(A &val, int &key, A *rv, int *rk)
{
  warp_argmin(val, key);
  if (blockDim.x == 32) return;  // one warp per problem: no barrier needed
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { rv[warp] = val; rk[warp] = key; }
  __syncthreads();
  const int n_warps = blockDim.x >> 5;
  val = lane < n_warps ? rv[lane] : inf<A>();
  key = lane < n_warps ? rk[lane] : INT32_MAX;
  warp_argmin(val, key);
}

// Integer and 16-bit float costs tie often: their searches take every column at the
// minimum distance in one step (see solve_padded). float32/64 costs keep one per step.
template <typename scalar_t>
constexpr bool batch_ties() { return cuda::std::is_integral<scalar_t>::value || sizeof(scalar_t) == 2; }

template <typename scalar_t, typename A>
__host__ __device__ inline size_t shared_bytes(int M, int N)
{
  // acc: u[N] | int: path[M], row4col[M], col4row[N] (+ frontier[2][N] when batching ties)
  return sizeof(A) * (size_t)N + sizeof(int) * (2 * (size_t)M + N + (batch_ties<scalar_t>() ? 2 * (size_t)N : 0));
}

#ifndef SAP_MIN_BLOCKS_1024
#define SAP_MIN_BLOCKS_1024 1  // blocks of 1024 threads per SM the register budget must allow
#endif

// cost:  [B, R, C] contiguous; costT: the same, transposed to [B, C, R] contiguous, or
//        nullptr: transposed problems then read cost with a stride (no copy).
// order: problem index for each block (largest problems first, to shorten the tail).
// out:   [B, R]; out[b, r] = column matched to row r, or -1 (padded or unmatched row).
// A:     accumulation type for path costs and duals (see Acc).
// K:     columns per thread; blockDim.x * K must cover max(R, C).
template <typename scalar_t, typename A, int K>
__global__ void __launch_bounds__(1024, SAP_MIN_BLOCKS_1024)
solve_padded(const scalar_t *__restrict__ cost, const scalar_t *__restrict__ costT, int R, int C,
             const int64_t *__restrict__ n_rows, const int64_t *__restrict__ n_cols,
             const int64_t *__restrict__ order, int64_t *__restrict__ out)
{
  const A INF = inf<A>();
  const int M = max(R, C), N = min(R, C);

  extern __shared__ __align__(16) unsigned char smem[];
  A *u = reinterpret_cast<A *>(smem);
  int *path = reinterpret_cast<int *>(u + N);
  int *row4col = path + M;
  int *col4row = row4col + M;
  int *frontier = col4row + N;  // [2][N], used only when batching ties
  __shared__ int n_front[2];
  __shared__ A red_val[2][32];
  __shared__ int red_key[2][32];
  int buf = 0;

  const int b = (int)order[blockIdx.x], tid = threadIdx.x, nthr = blockDim.x;
  const int64_t nr64 = n_rows[b], nc64 = n_cols[b];
  const int nr = nr64 < 0 ? 0 : (nr64 > R ? R : (int)nr64);  // clamp to [0, R]
  const int nc = nc64 < 0 ? 0 : (nc64 > C ? C : (int)nc64);
  const bool tr = nc < nr;  // iterate over the original columns
  const int n = tr ? nc : nr, m = tr ? nr : nc;
  // Element (i, j) of the iterated problem is base[i * si + j * sj].
  const scalar_t *base = (tr && costT) ? costT + (int64_t)b * C * R : cost + (int64_t)b * R * C;
  const int64_t si = tr ? (costT ? R : 1) : C;
  const int64_t sj = (tr && !costT) ? C : 1;

  // Per-thread column state, k-th owned column j = tid + k * nthr.
  A v[K], d[K];
  int pred[K];  // register copy of path[] for the tie-break in batched steps
  unsigned visited = 0, assigned = 0, valid = 0;
#pragma unroll
  for (int k = 0; k < K; ++k)
  {
    v[k] = 0;
    if (tid + k * nthr < m) valid |= 1u << k;
  }

  // Start: u_i = min_j c_ij, v = 0 (all reduced costs >= 0). Each row proposes its
  // cheapest column; the lowest proposing row gets it (reduced cost 0, so the partial
  // matching is optimal for these duals). Only the remaining rows need a search.
  for (int j = tid; j < m; j += nthr) row4col[j] = INT32_MAX;
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, n_warps = nthr >> 5;
  for (int i = warp; i < n; i += n_warps)
  {
    const scalar_t *row = base + i * si;
    A best = INF;
    int best_j = INT32_MAX;
    for (int j = lane; j < m; j += 32)
    {
      const A c = (A)row[j * sj];
      if (c < best) { best = c; best_j = j; }  // lanes visit j in increasing order
    }
    warp_argmin(best, best_j);
    if (lane == 0)
    {
      const bool finite = best < INF;
      u[i] = finite ? best : 0;
      col4row[i] = finite ? best_j : -1;  // proposal
      if (finite) atomicMin(&row4col[best_j], i);
    }
  }
  __syncthreads();
  for (int i = tid; i < n; i += nthr)
    if (col4row[i] >= 0 && row4col[col4row[i]] != i) col4row[i] = -1;  // lost the column
  __syncthreads();
  for (int j = tid; j < m; j += nthr)
    if (row4col[j] == INT32_MAX) row4col[j] = -1;
  __syncthreads();

#pragma unroll
  for (int k = 0; k < K; ++k)
    if ((valid >> k & 1) && row4col[tid + k * nthr] >= 0) assigned |= 1u << k;
  __syncthreads();

  bool feasible = true;
  for (int cur = 0; cur < n; ++cur)
  {
    if (col4row[cur] >= 0) continue;  // matched at the start (uniform across the block)
#pragma unroll
    for (int k = 0; k < K; ++k) d[k] = INF;
    visited = 0;

    // Dijkstra over columns from row `cur` until a free column (sink) is reached.
    // With batched ties, each step scans a frontier of rows (all reached at distance
    // min_val) and then takes every unvisited column at the new minimum distance; that is
    // still an exact shortest-path search, it only settles equal distances together.
    int i = cur, sink = -1, fb = 0;
    A min_val = 0;
    if constexpr (batch_ties<scalar_t>())
    {
      if (tid == 0) { frontier[0] = cur; n_front[0] = 1; }
      __syncthreads();
    }
    while (true)
    {
      A best = INF;
      int best_key = INT32_MAX;
      if constexpr (batch_ties<scalar_t>())
      {
        const int f = n_front[fb];
        if (tid == 0) n_front[fb ^ 1] = 0;  // its last readers passed the previous barriers
        const int *rows = frontier + fb * N;
        for (int t = 0; t < f; ++t)
        {
          const int ri = rows[t];
          const scalar_t *row = base + ri * si;
          const A ui = u[ri];
#pragma unroll
          for (int k = 0; k < K; ++k)
          {
            if (!((valid & ~visited) >> k & 1)) continue;
            const int j = tid + k * nthr;
            const A r = min_val + (A)row[j * sj] - ui - v[k];
            // Equal distances go to the lowest row, so the result does not depend on the
            // order in which rows joined the frontier (atomicAdd): runs are reproducible.
            if (r < d[k] || (r == d[k] && ri < pred[k])) { d[k] = r; pred[k] = ri; path[j] = ri; }
          }
        }
      }
      else
      {
        const scalar_t *row = base + i * si;
        const A ui = u[i];
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
          if (!((valid & ~visited) >> k & 1)) continue;
          const int j = tid + k * nthr;
          const A r = min_val + (A)row[j * sj] - ui - v[k];
          if (r < d[k]) { d[k] = r; path[j] = i; }
        }
      }
#pragma unroll
      for (int k = 0; k < K; ++k)
      {
        if (!((valid & ~visited) >> k & 1)) continue;
        const int key = (assigned >> k & 1 ? ASSIGNED_BIT : 0) | (tid + k * nthr);
        if (d[k] < best || (d[k] == best && key < best_key)) { best = d[k]; best_key = key; }
      }
      block_argmin(best, best_key, red_val[buf], red_key[buf]);
      buf ^= 1;
      if (!(best < INF)) { feasible = false; break; }  // no finite path: infeasible
      min_val = best;
      const int j = best_key & (ASSIGNED_BIT - 1);
      if (!(best_key & ASSIGNED_BIT))  // free column: the search ends
      {
#pragma unroll
        for (int k = 0; k < K; ++k)  // owner marks it (cheaper than j % nthr)
          if (tid + k * nthr == j) visited |= 1u << k;
        sink = j;
        break;
      }
      if constexpr (batch_ties<scalar_t>())
      {
        // All unvisited columns at min_val are assigned (a free one would have won the
        // tie-break); mark them and queue their rows as the next frontier.
#pragma unroll
        for (int k = 0; k < K; ++k)
          if (((valid & ~visited) >> k & 1) && d[k] == min_val)
          {
            visited |= 1u << k;
            frontier[(fb ^ 1) * N + atomicAdd(&n_front[fb ^ 1], 1)] = row4col[tid + k * nthr];
          }
        __syncthreads();
        fb ^= 1;
      }
      else
      {
#pragma unroll
        for (int k = 0; k < K; ++k)
          if (tid + k * nthr == j) visited |= 1u << k;
        i = row4col[j];
      }
    }
    if (!feasible) break;

    // Duals: each visited column j moves v_j and the dual of its row (scipy updates the
    // same rows through SR); the starting row gets min_val. No row is touched twice.
    if (tid == 0) u[cur] += min_val;
#pragma unroll
    for (int k = 0; k < K; ++k)
      if (visited >> k & 1)
      {
        const A delta = min_val - d[k];
        v[k] -= delta;
        const int r = row4col[tid + k * nthr];
        if (r >= 0) u[r] += delta;
      }
#pragma unroll
    for (int k = 0; k < K; ++k)
      if (tid + k * nthr == sink) assigned |= 1u << k;
    __syncthreads();  // all reads of row4col/path for this search are done
    if (tid == 0)
    {
      int j = sink;
      while (true)
      {
        const int r = path[j];
        row4col[j] = r;
        const int prev = col4row[r];
        col4row[r] = j;
        j = prev;
        if (r == cur) break;
      }
    }
    __syncthreads();
  }

  int64_t *o = out + (int64_t)b * R;
  for (int r = tid; r < R; r += nthr)
  {
    int64_t c = -1;
    if (feasible)
    {
      if (!tr && r < n) c = col4row[r];
      if (tr && r < m) c = row4col[r];
    }
    o[r] = c;
  }
}

// Transposed copy of only the valid block, for problems that are searched over columns
// (n_cols < n_rows): costT[b, :nc, :nr] = cost[b, :nr, :nc]^T. Everything else in costT
// is left unwritten; the solver never reads it. Grid (ceil(C/32), ceil(R/32), B), block (32, 8).
template <typename scalar_t>
__global__ void transpose_valid(const scalar_t *__restrict__ cost, scalar_t *__restrict__ costT, int R,
                                int C, const int64_t *__restrict__ n_rows, const int64_t *__restrict__ n_cols)
{
  __shared__ scalar_t tile[32][33];
  const int b = blockIdx.z;
  const int64_t nr64 = n_rows[b], nc64 = n_cols[b];
  const int nr = nr64 < 0 ? 0 : (nr64 > R ? R : (int)nr64);
  const int nc = nc64 < 0 ? 0 : (nc64 > C ? C : (int)nc64);
  const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
  if (!(nc < nr) || r0 >= nr || c0 >= nc) return;  // uniform across the block
  const scalar_t *src = cost + (int64_t)b * R * C;
  scalar_t *dst = costT + (int64_t)b * C * R;
  for (int y = threadIdx.y; y < 32; y += 8)
  {
    const int r = r0 + y, c = c0 + threadIdx.x;
    if (r < nr && c < nc) tile[y][threadIdx.x] = src[(int64_t)r * C + c];
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8)
  {
    const int c = c0 + y, r = r0 + threadIdx.x;
    if (c < nc && r < nr) dst[(int64_t)c * R + r] = tile[threadIdx.x][y];
  }
}

} // namespace sap
