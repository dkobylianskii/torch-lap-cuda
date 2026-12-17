#pragma once
// Batched exact LAP for padded, rectangular cost matrices.
//
// Shortest augmenting path with dual potentials (Crouse 2016, as in scipy's
// rectangular_lsap.cpp), one CUDA block per problem. Problem b uses only the block
// cost[b, :n_rows[b], :n_cols[b]]; nothing outside it is read, so padding may hold
// anything (NaN included). The smaller side is iterated: every row is matched when
// n_rows <= n_cols, otherwise every column is.
//
// The search starts from a Jonker-Volgenant style initialization (row reduction with
// reduction transfer, column reduction for square problems, two rounds of augmenting row
// reduction), so only the rows it leaves unmatched need a shortest-path search.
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

// Warp min of (value, key) pairs. On sm_80+ values are first mapped to unsigned integers
// in the same order (float -> 32 bits, double / int64 -> 64 bits), so the min takes 2 or 3
// redux.sync instructions; -0.0 maps like +0.0. The legacy path reduces the values as they
// are, with shuffles.
#ifdef SAP_LEGACY_PATH
template <typename A> using ord_t = A;
template <typename A> __device__ __forceinline__ A to_ord(A x) { return x; }
template <typename A> __device__ __forceinline__ void from_ord(A o, A &x) { x = o; }
template <typename A> __device__ __forceinline__ A ord_max() { return inf<A>(); }
template <typename V>
__device__ __forceinline__ void warp_min_ord(V &o, int &key)
{
  for (int off = 16; off > 0; off >>= 1)
  {
    const V ov = __shfl_xor_sync(FULL_MASK, o, off);
    const int ok = __shfl_xor_sync(FULL_MASK, key, off);
    if (ov < o || (ov == o && ok < key)) { o = ov; key = ok; }
  }
}
#else
template <typename A> using ord_t = cuda::std::conditional_t<sizeof(A) == 4, uint32_t, uint64_t>;
template <typename A> __device__ __forceinline__ ord_t<A> ord_max() { return ~ord_t<A>(0); }
__device__ __forceinline__ uint32_t to_ord(float x)
{
  uint32_t b = (uint32_t)__float_as_int(x);
  if (b == 0x80000000u) b = 0u;
  return (b >> 31) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ uint64_t to_ord(double x)
{
  uint64_t b = (uint64_t)__double_as_longlong(x);
  if (b == 0x8000000000000000ull) b = 0ull;
  return (b >> 63) ? ~b : (b | 0x8000000000000000ull);
}
__device__ __forceinline__ uint64_t to_ord(int64_t x) { return (uint64_t)x ^ 0x8000000000000000ull; }
__device__ __forceinline__ void from_ord(uint32_t o, float &x) { x = __int_as_float((int)((o >> 31) ? (o & 0x7fffffffu) : ~o)); }
__device__ __forceinline__ void from_ord(uint64_t o, double &x)
{
  x = __longlong_as_double((long long)((o >> 63) ? (o & 0x7fffffffffffffffull) : ~o));
}
__device__ __forceinline__ void from_ord(uint64_t o, int64_t &x) { x = (int64_t)(o ^ 0x8000000000000000ull); }
__device__ __forceinline__ void warp_min_ord(uint32_t &o, int &key)  // keys >= 0
{
  const uint32_t m = __reduce_min_sync(FULL_MASK, o);
  key = (int)__reduce_min_sync(FULL_MASK, o == m ? (unsigned)key : 0xffffffffu);
  o = m;
}
__device__ __forceinline__ void warp_min_ord(uint64_t &o, int &key)  // high word, low word, key
{
  const unsigned hi = (unsigned)(o >> 32), lo = (unsigned)o;
  const unsigned min_hi = __reduce_min_sync(FULL_MASK, hi);
  const unsigned min_lo = __reduce_min_sync(FULL_MASK, hi == min_hi ? lo : 0xffffffffu);
  key = (int)__reduce_min_sync(FULL_MASK, hi == min_hi && lo == min_lo ? (unsigned)key : 0xffffffffu);
  o = ((uint64_t)min_hi << 32) | min_lo;
}
#endif

// Lexicographic min of (val, key >= 0) over the warp; every lane gets the result.
template <typename A>
__device__ __forceinline__ void warp_argmin(A &val, int &key)
{
  ord_t<A> o = to_ord(val);
  warp_min_ord(o, key);
  from_ord(o, val);
}

// Min of val over the warp.
template <typename A>
__device__ __forceinline__ A warp_min(A val)
{
  int key = 0;
  warp_argmin(val, key);
  return val;
}

// Per-warp results for block_argmin, double-buffered across steps so one barrier suffices.
// Values are stored as 32-bit words (64-bit ones in two halves): measured faster than 64-bit
// shared-memory accesses.
struct RedBuf
{
  uint32_t hi[2][32], lo[2][32];
  int key[2][32];
};

template <typename V>
__device__ __forceinline__ void put_words(uint32_t &hi, uint32_t &lo, V v)
{
  uint32_t w[2] = {0, 0};
  memcpy(w, &v, sizeof(V));
  hi = w[sizeof(V) == 8];  // little endian: the high word comes second
  lo = w[0];
}
template <typename V>
__device__ __forceinline__ V get_words(uint32_t hi, uint32_t lo)
{
  const uint32_t w[2] = {sizeof(V) == 8 ? lo : hi, hi};
  V v;
  memcpy(&v, w, sizeof(V));
  return v;
}

// Lexicographic min of (val, key) over the block; every thread gets the result.
template <typename A>
__device__ __forceinline__ void block_argmin(A &val, int &key, RedBuf &rb, int buf)
{
  ord_t<A> o = to_ord(val);
  warp_min_ord(o, key);
  if (blockDim.x > 32)  // one warp per problem needs no barrier
  {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { put_words(rb.hi[buf][warp], rb.lo[buf][warp], o); rb.key[buf][warp] = key; }
    __syncthreads();
    const bool has = lane < (int)(blockDim.x >> 5);
    o = has ? get_words<ord_t<A>>(rb.hi[buf][lane], rb.lo[buf][lane]) : ord_max<A>();
    key = has ? rb.key[buf][lane] : INT32_MAX;
    warp_min_ord(o, key);
  }
  from_ord(o, val);
}

// Integer and 16-bit float costs tie often: their searches take every column at the
// minimum distance in one step (see solve_padded). float32/64 costs keep one per step.
template <typename scalar_t>
constexpr bool batch_ties() { return cuda::std::is_integral<scalar_t>::value || sizeof(scalar_t) == 2; }

template <typename A>
__host__ __device__ inline size_t shared_bytes_perm(int M, int N)
{
  // u[N] (A) | row4col[M], col4row[N], path[M] (int), padded to 8B for trailing scratch.
  const size_t raw = sizeof(A) * (size_t)N + sizeof(int) * (2 * (size_t)M + (size_t)N);
  return (raw + 7u) & ~size_t(7u);
}

template <typename scalar_t, typename A>
__host__ __device__ inline size_t shared_bytes(int M, int N, bool use_arr = false)
{
  const size_t perm = shared_bytes_perm<A>(M, N);
  size_t scratch = use_arr ? (sizeof(A) * (size_t)M + sizeof(int) * (size_t)N) : 0;
  if constexpr (batch_ties<scalar_t>())
  {
    const size_t dijk_scratch = sizeof(int) * 2 * (size_t)N;
    if (dijk_scratch > scratch) scratch = dijk_scratch;
  }
  return perm + scratch;
}

#ifndef SAP_MIN_BLOCKS_1024
#define SAP_MIN_BLOCKS_1024 1  // blocks of 1024 threads per SM the register budget must allow
#endif

// cost:  [B, R, C] contiguous; costT: the same, transposed to [B, C, R] contiguous, or
//        nullptr: transposed problems then read cost with a stride (no copy).
// n_rows/n_cols: [B] device pointers, or nullptr to use nr_const/nc_const for every problem.
// order: problem index for each block (largest problems first), or nullptr for identity.
// use_arr: true when trailing shared memory is sized for v_smem[M] + unm[N] (JV init).
// out:   [B, R]; out[b, r] = column matched to row r, or -1 (padded or unmatched row).
// A:     accumulation type for path costs and duals (see Acc).
// K:     columns per thread; blockDim.x * K must cover max(R, C).
template <typename scalar_t, typename A, int K>
__global__ void __launch_bounds__(1024, SAP_MIN_BLOCKS_1024)
solve_padded(const scalar_t *__restrict__ cost, const scalar_t *__restrict__ costT, int R, int C,
             const int64_t *__restrict__ n_rows, const int64_t *__restrict__ n_cols,
             int nr_const, int nc_const,
             const int64_t *__restrict__ order, bool use_arr, int64_t *__restrict__ out)
{
  const A INF = inf<A>();
  const int M = max(R, C), N = min(R, C);

  extern __shared__ __align__(16) unsigned char smem[];
  A *u = reinterpret_cast<A *>(smem);
  int *row4col = reinterpret_cast<int *>(u + N);
  int *col4row = row4col + M;
  int *path = col4row + N;  // also reused as claim[M] during initialization
  unsigned char *scratch = smem + shared_bytes_perm<A>(M, N);
  int *frontier = reinterpret_cast<int *>(scratch);  // [2][N], Dijkstra-only (batch_ties)
  A *v_smem = reinterpret_cast<A *>(scratch);        // [M], init-only (overlays frontier)
  int *unm = reinterpret_cast<int *>(v_smem + M);    // [N], init-only (overlays frontier)
  __shared__ int n_front[2];
  __shared__ RedBuf red_buf;
  int buf = 0;

  const int b = order ? (int)order[blockIdx.x] : (int)blockIdx.x;
  const int tid = threadIdx.x, nthr = blockDim.x;
  const int64_t nr64 = n_rows ? n_rows[b] : (int64_t)nr_const;
  const int64_t nc64 = n_cols ? n_cols[b] : (int64_t)nc_const;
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
  unsigned assigned = 0, valid = 0;
#pragma unroll
  for (int k = 0; k < K; ++k)
    if (tid + k * nthr < m) valid |= 1u << k;

  // Initialization (parallel Jonker-Volgenant style):
  //  1. Row reduction + greedy match + reduction transfer (u_i += gap, v_j -= gap).
  //  2. Square only (n == m): coalesced column reduction on unmatched columns + free claims.
  //  3. Up to 2 deterministic chunked parallel ARR rounds (stops early if no claims succeed).
  // All invariants hold on exit: c_ij - u_i - v_j >= 0, tight on matched pairs, and
  // v_j == 0 on every unmatched column when n < m.
  {
    const int warp = tid >> 5, lane = tid & 31, n_warps = nthr >> 5;
    for (int j = tid; j < m; j += nthr) row4col[j] = INT32_MAX;
    __syncthreads();
    for (int i = warp; i < n; i += n_warps)
    {
      const scalar_t *row = base + i * si;
      A b1 = INF, b2 = INF;
      int bj1 = INT32_MAX;
      for (int j = lane; j < m; j += 32)
      {
        const A c = (A)row[j * sj];
        if (c < b1) { b2 = b1; b1 = c; bj1 = j; }
        else if (c < b2) { b2 = c; }
      }
      A u1 = b1;
      int j1 = bj1;
      warp_argmin(u1, j1);
      const A u2 = use_arr ? warp_min(bj1 == j1 ? b2 : b1) : INF;
      if (lane == 0)
      {
        const bool finite = u1 < INF;
        u[i] = finite ? u1 : 0;
        col4row[i] = finite ? j1 : -1;
        if (finite) atomicMin(&row4col[j1], i);
        if (use_arr) v_smem[i] = (finite && u2 < INF) ? (u2 - u1) : (A)0;
      }
    }
    __syncthreads();
    for (int i = tid; i < n; i += nthr)
      if (col4row[i] >= 0 && row4col[col4row[i]] != i) col4row[i] = -1;
    for (int j = tid; j < m; j += nthr)
      if (row4col[j] == INT32_MAX) row4col[j] = -1;
    __syncthreads();

    if (use_arr)
    {
      // Reduction transfer for matched rows: u_r += gap, v_j = -gap. v_smem holds the gaps by
      // row and then the duals by column, so the new duals go through registers.
#pragma unroll
      for (int k = 0; k < K; ++k)
      {
        A vj = 0;
        if ((valid >> k) & 1u)
        {
          const int r = row4col[tid + k * nthr];
          if (r >= 0)
          {
            const A gap = v_smem[r];
            vj = -gap;
            u[r] += gap;
          }
        }
        v[k] = vj;
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < K; ++k)
        if ((valid >> k) & 1u) v_smem[tid + k * nthr] = v[k];
      __syncthreads();

      // Pass 2 (square only): coalesced column reduction on unmatched columns + free claims.
      if (n == m && m > 1)
      {
        for (int i = tid; i < n; i += nthr) path[i] = INT32_MAX;
        __syncthreads();
        for (int j = tid; j < m; j += nthr)
        {
          if (row4col[j] >= 0) continue;
          A vmin = INF;
          int best_i = -1;
          bool best_free = false;
          for (int i = 0; i < n; ++i)
          {
            const A rc = (A)base[i * si + j * sj] - u[i];
            const bool is_free = col4row[i] < 0;
            if (rc < vmin || (rc == vmin && is_free && !best_free))
            {
              vmin = rc;
              best_i = i;
              best_free = is_free;
            }
          }
          if (vmin < INF)
          {
            v_smem[j] = vmin;
            if (best_free) atomicMin(&path[best_i], j);
          }
        }
        __syncthreads();
        for (int i = tid; i < n; i += nthr)
        {
          const int j = path[i];
          if (j != INT32_MAX) { col4row[i] = j; row4col[j] = i; }
        }
        __syncthreads();
      }

      // Pass 3: deterministic chunked parallel augmenting row reduction (up to 2 rounds).
      if (n > 1 && m > 1)
      {
        for (int j = tid; j < m; j += nthr) path[j] = INT32_MAX;
        __syncthreads();

        for (int round = 0; round < 2; ++round)
        {
          if (tid == 0)
          {
            int cnt = 0;
            for (int i = 0; i < n; ++i)
              if (col4row[i] < 0) unm[cnt++] = i;
            n_front[0] = cnt;
            n_front[1] = 0;  // changed flag
          }
          __syncthreads();
          const int n_unm = n_front[0];
          if (n_unm == 0) break;

          for (int c0 = 0; c0 < n_unm; c0 += n_warps)
          {
            const int idx = c0 + warp;
            int i = -1, j1 = INT32_MAX;
            A u1 = INF, u2 = INF;
            bool can_propose = false;
            if (idx < n_unm)
            {
              i = unm[idx];
              const scalar_t *row = base + i * si;
              A b1 = INF, b2 = INF;
              int bk1 = INT32_MAX;
              for (int j = lane; j < m; j += 32)
              {
                const A val = (A)row[j * sj] - v_smem[j];
                const int key = (row4col[j] >= 0 ? ASSIGNED_BIT : 0) | j;
                if (val < b1 || (val == b1 && key < bk1)) { b2 = b1; b1 = val; bk1 = key; }
                else if (val < b2) { b2 = val; }
              }
              u1 = b1;
              int k1 = bk1;
              warp_argmin(u1, k1);
              j1 = k1 & (ASSIGNED_BIT - 1);
              u2 = warp_min((bk1 & (ASSIGNED_BIT - 1)) == j1 ? b2 : b1);
              if (lane == 0 && u1 < INF)
              {
                u[i] = u1;
                can_propose = (row4col[j1] < 0) || (u2 < INF && u2 > u1);
                if (can_propose) atomicMin(&path[j1], i);
              }
            }
            __syncthreads();
            const bool won = (lane == 0 && can_propose && path[j1] == i);
            if (won)
            {
              const int prev = row4col[j1];
              if (prev >= 0) col4row[prev] = -1;
              if (u2 < INF)
              {
                v_smem[j1] -= (u2 - u1);
                u[i] = u2;
              }
              col4row[i] = j1;
              row4col[j1] = i;
              atomicOr(&n_front[1], 1);
            }
            __syncthreads();
            if (won) path[j1] = INT32_MAX;
            __syncthreads();
          }
          if (round == 0)
          {
            const int changed = n_front[1];
            __syncthreads();
            if (!changed) break;
          }
        }
      }
    }
  }

#pragma unroll
  for (int k = 0; k < K; ++k)
  {
    const int j = tid + k * nthr;
    if ((valid >> k) & 1u)
    {
      v[k] = use_arr ? v_smem[j] : (A)0;
      if (row4col[j] >= 0) assigned |= 1u << k;
    }
    else
    {
      v[k] = 0;
    }
  }
  if (use_arr) __syncthreads();  // finish reading v_smem before Dijkstra uses frontier

  bool feasible = true;
  for (int cur = 0; cur < n; ++cur)
  {
    if (col4row[cur] >= 0) continue;  // matched at the start (uniform across the block)
#pragma unroll
    for (int k = 0; k < K; ++k) d[k] = INF;
    unsigned active = valid;  // valid & ~visited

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
            if (!((active >> k) & 1u)) continue;
            const int j = tid + k * nthr;
            const A r = ((A)row[j * sj] - ui) + min_val - v[k];
            // Equal finite distances go to the lowest row, so the result does not depend on
            // the order in which rows joined the frontier (atomicAdd): runs are reproducible.
            if (r < d[k] || (r == d[k] && r < INF && ri < path[j])) { d[k] = r; path[j] = ri; }
          }
        }
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
          if (!((active >> k) & 1u)) continue;
          const int key = (((assigned >> k) & 1u) ? ASSIGNED_BIT : 0) | (tid + k * nthr);
          if (K == 1 || d[k] < best || (d[k] == best && key < best_key)) { best = d[k]; best_key = key; }
        }
      }
      else
      {
        const scalar_t *row = base + i * si;
        const A ui = u[i];
#pragma unroll
        for (int k = 0; k < K; ++k)  // relax the owned columns from row i and pick their best
        {
          if (!((active >> k) & 1u)) continue;
          const int j = tid + k * nthr;
          const A r = ((A)row[j * sj] - ui) + min_val - v[k];
          if (r < d[k]) { d[k] = r; path[j] = i; }
          const int key = (((assigned >> k) & 1u) ? ASSIGNED_BIT : 0) | j;
          if (K == 1 || d[k] < best || (d[k] == best && key < best_key)) { best = d[k]; best_key = key; }
        }
      }
      block_argmin(best, best_key, red_buf, buf);
      buf ^= 1;
      if (!(best < INF)) { feasible = false; break; }  // no finite path: infeasible
      min_val = best;
      const int j = best_key & (ASSIGNED_BIT - 1);
      if (!(best_key & ASSIGNED_BIT))  // free column: the search ends (delta = 0, no dual update)
      {
        sink = j;
        break;
      }
      if constexpr (batch_ties<scalar_t>())
      {
        // All unvisited columns at min_val are assigned (a free one would have won the
        // tie-break); mark them and queue their rows as the next frontier (warp-aggregated).
        if (blockDim.x == 32) __syncwarp();  // make lane 0's n_front[fb^1] = 0 visible
        const int lane = tid & 31;
#pragma unroll
        for (int k = 0; k < K; ++k)
        {
          const bool hit = ((active >> k) & 1u) && d[k] == min_val;
          if (hit) active &= ~(1u << k);
          const unsigned mask = __ballot_sync(FULL_MASK, hit);
          if (mask)
          {
            const int count = __popc(mask);
            const int leader = __ffs(mask) - 1;
            int base_pos = 0;
            if (lane == leader) base_pos = atomicAdd(&n_front[fb ^ 1], count);
            base_pos = __shfl_sync(FULL_MASK, base_pos, leader);
            if (hit)
            {
              const int rank = __popc(mask & ((1u << lane) - 1u));
              frontier[(fb ^ 1) * N + base_pos + rank] = row4col[tid + k * nthr];
            }
          }
        }
        __syncthreads();
        fb ^= 1;
      }
      else
      {
#pragma unroll
        for (int k = 0; k < K; ++k)
          if (tid + k * nthr == j) active &= ~(1u << k);
        i = row4col[j];
      }
    }
    if (!feasible) break;

    // Duals: each visited assigned column j moves v_j and the dual of its row (scipy updates
    // the same rows through SR); the starting row gets min_val. No row is touched twice.
    if (tid == 0) u[cur] += min_val;
    const unsigned visited = valid & ~active;
#pragma unroll
    for (int k = 0; k < K; ++k)
      if ((visited >> k) & 1u)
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
// is left unwritten; the solver never reads it. Grid (B, ceil(C/32), ceil(R/32)), block (32, 8).
template <typename scalar_t>
__global__ void transpose_valid(const scalar_t *__restrict__ cost, scalar_t *__restrict__ costT, int R,
                                int C, const int64_t *__restrict__ n_rows, const int64_t *__restrict__ n_cols,
                                int nr_const, int nc_const)
{
  __shared__ scalar_t tile[32][33];
  const int b = blockIdx.x;
  const int64_t nr64 = n_rows ? n_rows[b] : (int64_t)nr_const;
  const int64_t nc64 = n_cols ? n_cols[b] : (int64_t)nc_const;
  const int nr = nr64 < 0 ? 0 : (nr64 > R ? R : (int)nr64);
  const int nc = nc64 < 0 ? 0 : (nc64 > C ? C : (int)nc64);
  const int c0 = blockIdx.y * 32, r0 = blockIdx.z * 32;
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
