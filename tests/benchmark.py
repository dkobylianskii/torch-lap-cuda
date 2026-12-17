"""Benchmark batched LAP solvers on full, padded or rectangular cost matrices.

Problem: `cost` is a [B, R, C] tensor on the GPU. Sample b uses only the block
cost[b, :n_rows[b], :n_cols[b]]; everything outside it is padding with arbitrary values.
With --full every sample uses the whole matrix (no padding).
Every method returns a [B, R] int64 tensor on the GPU: the column matched to each row,
or -1 for padded and unmatched rows. When n_rows != n_cols, min(n_rows, n_cols) pairs
are matched, as in scipy.optimize.linear_sum_assignment.

Times are end to end: GPU tensors in, GPU tensor out, so CPU methods pay for the
transfers. Every result is checked against SciPy's optimal cost.

Methods (optional ones run when their package can be imported; bench_results/vendor
is searched too):
    scipy      scipy.optimize.linear_sum_assignment, one sample after another
    scipy_mt   as scipy, samples spread over --threads threads
    lapjv_mt   lapx (pip install lapx, the `lap` module), Jonker-Volgenant, over --threads threads
    lap1015_mp LAP1015 solver (lap_late) over --threads processes: it holds the GIL, so
               threads do not help
    tla        torch-linear-assignment (GPU, Triton); no per-sample sizes, so it solves the
               full padded matrices with the padding set to a large constant
    cuda_sap   torch_lap_cuda.solve_lap

With --step-ms, each method is also timed inside a training-like loop (fake forward,
matcher, fake backward, a single sync at the end). The overhead column is what the matcher
adds to a step, including GPU idle time caused by syncs and transfers.

Examples:
    python tests/benchmark.py                                       # default padded sweep
    python tests/benchmark.py --full --batch 1 64 256 --rows 64 256 512  # full square matrices
    python tests/benchmark.py --batch 64 --rows 100 --cols 50 \\
        --row-fill 1 1 --col-fill 0.1 1                             # MaskFormer-like
    python tests/benchmark.py --pad-fill nan --out results.csv
    python tests/benchmark.py --step-ms 20                         # also time in a training step

To add a solver, write fn(cost, n_rows, n_cols) -> [B, R] tensor and decorate it with
@method("name").
"""

import argparse
import csv
import itertools
import os
import sys
import time
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from torch_lap_cuda import solve_lap

VENDOR = os.path.join(os.path.dirname(__file__), "..", "bench_results", "vendor")
if os.path.isdir(VENDOR):  # optional solvers installed with pip install --target
    sys.path.append(VENDOR)

try:  # https://github.com/ivan-chai/torch-linear-assignment
    from torch_linear_assignment import _triton as tla_triton
except ImportError:
    tla_triton = None
try:  # https://github.com/rathaROG/lapx
    import lap
except ImportError:
    lap = None
try:  # https://github.com/sguthe/lap-solver (Python binding built from source)
    import lap1015
except ImportError:
    lap1015 = None

METHODS = {}
POOL = None  # thread pool for scipy_mt and lapjv_mt, created in main()
PROCS = None  # process pool for lap1015_mp, forked in main() before CUDA starts
PRECISION = "auto"  # solve_lap precision, set in main()


def method(name):
    def register(fn):
        METHODS[name] = fn
        return fn

    return register


def valid_mask(n_rows, n_cols, rows, cols):
    """[B, rows, cols] bool mask of the valid block of each sample."""
    r = torch.arange(rows, device=n_rows.device)
    c = torch.arange(cols, device=n_cols.device)
    return (r[None, :, None] < n_rows[:, None, None]) & (c[None, None, :] < n_cols[:, None, None])


def make_problem(batch, rows, cols, row_fill, col_fill, dist, dtype, pad_fill, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, rows, cols)
    if dist == "uniform":
        cost = 1e3 * torch.rand(shape, device="cuda", generator=g)
    elif dist == "normal":
        cost = torch.randn(shape, device="cuda", generator=g)
    else:
        cost = torch.randint(0, 1024, shape, device="cuda", generator=g)
    cost = cost.to(dtype)

    def sizes(n, fill):
        lo = min(n, max(1, round(fill[0] * n)))
        hi = min(n, max(lo, round(fill[1] * n)))
        return torch.randint(lo, hi + 1, (batch,), device="cuda", generator=g)

    n_rows, n_cols = sizes(rows, row_fill), sizes(cols, col_fill)
    if pad_fill == "nan":
        cost[~valid_mask(n_rows, n_cols, rows, cols)] = float("nan")
    return cost, n_rows, n_cols


# ---------------------------------------------------------------- methods


def cpu_batch(solve, cost, n_rows, n_cols, map_fn):
    """Cut each sample to its valid block, solve it on the CPU with solve(block) ->
    (rows, cols), and return the [B, R] result on the GPU."""
    c = cost.cpu().numpy()
    blocks = [c[b, :nr, :nc] for b, (nr, nc) in enumerate(zip(n_rows.tolist(), n_cols.tolist()))]
    out = np.full(c.shape[:2], -1, dtype=np.int64)
    for b, (rows, cols) in enumerate(map_fn(solve, blocks)):
        out[b, rows] = cols
    return torch.from_numpy(out).to(cost.device)


@method("scipy")
def scipy_loop(cost, n_rows, n_cols):
    return cpu_batch(linear_sum_assignment, cost, n_rows, n_cols, map)


@method("scipy_mt")
def scipy_mt(cost, n_rows, n_cols):
    return cpu_batch(linear_sum_assignment, cost, n_rows, n_cols, POOL.map)


if lap is not None:

    def lapjv_solve(c):
        c = np.asarray(c, dtype=np.float64)
        return lap.lapjvx(c, extend_cost=c.shape[0] != c.shape[1], return_cost=False)

    @method("lapjv_mt")
    def lapjv_mt(cost, n_rows, n_cols):
        return cpu_batch(lapjv_solve, cost, n_rows, n_cols, POOL.map)


if lap1015 is not None:

    def lap1015_solve(c):
        c = np.asarray(c, dtype=np.float32)
        n, m = c.shape
        if n <= m:  # lap1015 needs rows <= cols
            return np.arange(n), lap1015.lap_late(np.ascontiguousarray(c))[:n]
        return lap1015.lap_late(np.ascontiguousarray(c.T))[:m], np.arange(m)

    @method("lap1015_mp")
    def lap1015_mp(cost, n_rows, n_cols):
        return cpu_batch(lap1015_solve, cost, n_rows, n_cols, PROCS.map)


def fill_padding(cost, n_rows, n_cols):
    """Set everything outside each valid block to a constant above every valid cost."""
    mask = valid_mask(n_rows, n_cols, cost.shape[1], cost.shape[2])
    floating = cost.is_floating_point()
    lowest = torch.finfo(cost.dtype).min if floating else torch.iinfo(cost.dtype).min
    top = cost.masked_fill(~mask, lowest).amax(dim=(1, 2), keepdim=True)
    pad = top + (top.abs() + 1 if floating else 1)  # > top even for huge float costs
    return torch.where(mask, cost, pad)


def mask_result(cols, n_rows, n_cols):
    """-1 for padded rows and for rows matched to a padded column."""
    rows = torch.arange(cols.shape[1], device=cols.device)
    matched = (rows[None] < n_rows[:, None]) & (cols >= 0) & (cols < n_cols[:, None])
    return torch.where(matched, cols, -1)


if tla_triton is not None:

    @method("tla")
    def tla(cost, n_rows, n_cols):
        # validation is off: its checks sync with the host
        cols = tla_triton.batch_linear_assignment(fill_padding(cost, n_rows, n_cols), validation="off")
        return mask_result(cols, n_rows, n_cols)


@method("cuda_sap")
def cuda_sap(cost, n_rows, n_cols):
    return solve_lap(cost, n_rows, n_cols, precision=PRECISION)


# ---------------------------------------------------------------- checks and timing


def check(cost, n_rows, n_cols, result, ref_costs):
    """Return (ok, max relative cost gap to SciPy) for a [B, R] result."""
    c = cost.double().cpu().numpy()
    res = result.cpu().numpy()
    ok, max_gap = True, 0.0
    for b, (nr, nc) in enumerate(zip(n_rows.tolist(), n_cols.tolist())):
        r = res[b]
        rows = np.flatnonzero(r >= 0)
        cols = r[rows]
        ok &= bool(
            (rows < nr).all()
            and (cols < nc).all()
            and len(np.unique(cols)) == len(cols) == min(nr, nc)
        )
        gap = abs(c[b, rows, cols].sum() - ref_costs[b]) / max(1.0, abs(ref_costs[b]))
        max_gap = max(max_gap, gap)
    return ok and max_gap < 1e-6, max_gap


def time_method(fn, args, warmup, repeats):
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), float(np.min(times))


def kernel_latency_ms():
    """Median time of a tiny kernel: ~0.01 ms on a free GPU, ms when time-sliced."""
    x = torch.zeros(1, device="cuda")
    return 1e3 * time_method(lambda: x.add_(1), (), warmup=3, repeats=20)[0]


class FakeModel:
    """Stand-in for a model's forward or backward pass: `kernels` small GPU kernels
    whose total time is about `ms`. Small kernels make CPU launch overhead matter,
    as in a real model, so a matcher that syncs also stops the CPU from running ahead."""

    def __init__(self, ms, kernels):
        self.kernels = kernels
        self.x = torch.rand(1 << 12, device="cuda")
        for _ in range(3):  # elementwise kernels: time grows ~linearly with size
            t = 1e3 * time_method(self, (self.x,), warmup=1, repeats=5)[0]
            n = int(self.x.numel() * ms / t)
            self.x = torch.rand(min(max(n, 1 << 12), 1 << 28), device="cuda")
        self.ms = 1e3 * time_method(self, (self.x,), warmup=1, repeats=5)[0]

    def __call__(self, x):
        for _ in range(self.kernels):
            x = x * 0.999
        return x


def time_steps(fn, cost, n_rows, n_cols, model, iters):
    """Time per training-like step: forward -> cost -> matcher -> backward, with a
    single sync at the end. fn=None runs the step without a matcher."""

    def step():
        h = model(model.x)
        c = cost + (h[:1] * 0).to(cost.dtype)  # the cost depends on the forward pass
        if fn is not None:
            a = fn(c, n_rows, n_cols)
            h = h + (a[0, :1] * 0).to(h.dtype)  # the backward pass depends on the matching
        model(h)

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / iters


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64, 128])
    p.add_argument("--rows", type=int, nargs="+", default=[64, 128, 256], help="padded rows R")
    p.add_argument("--cols", type=int, nargs="+", default=None, help="padded cols C (default: = rows)")
    p.add_argument("--row-fill", type=float, nargs=2, default=[0.25, 1.0], metavar=("LO", "HI"),
                   help="n_rows is drawn uniformly from [LO*R, HI*R]")
    p.add_argument("--col-fill", type=float, nargs=2, default=[0.25, 1.0], metavar=("LO", "HI"))
    p.add_argument("--full", action="store_true", help="no padding: same as --row-fill 1 1 --col-fill 1 1")
    p.add_argument("--dist", nargs="+", default=["uniform"], choices=["uniform", "normal", "integer"])
    p.add_argument("--dtype", nargs="+", default=["float32"],
                   choices=["int32", "int64", "float32", "float64"])
    p.add_argument("--pad-fill", default="random", choices=["random", "nan"],
                   help="values in the padded region (nan: float dtypes only)")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--baseline", default="scipy_mt", help="method that speedups are relative to")
    p.add_argument("--precision", default="auto", choices=["auto", "double", "single"],
                   help="solve_lap precision for float32 costs")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count()), help="threads (scipy_mt, lapjv_mt) or processes (lap1015_mp)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step-ms", type=float, default=0,
                   help="also time each method inside a training-like step whose forward and backward"
                        " each take this long on the GPU (0: off)")
    p.add_argument("--step-kernels", type=int, default=200, help="kernels per forward/backward")
    p.add_argument("--step-iters", type=int, default=10)
    p.add_argument("--out", help="append results to this CSV file")
    args = p.parse_args()
    if args.full:
        args.row_fill = args.col_fill = [1.0, 1.0]

    global POOL, PROCS, PRECISION
    POOL = ThreadPoolExecutor(args.threads)
    if "lap1015_mp" in args.methods:  # fork before CUDA is initialized
        PROCS = multiprocessing.get_context("fork").Pool(args.threads)
    PRECISION = args.precision
    gpu = torch.cuda.get_device_name()
    print(f"GPU: {gpu} | torch {torch.__version__} | CPU workers: {args.threads}")
    latency = kernel_latency_ms()
    print(f"tiny kernel latency: {latency:.3f} ms")
    if latency > 0.1:
        print("WARNING: the GPU looks shared with other jobs (a tiny kernel should take ~0.01 ms);"
              " timings are not reliable")
    print(f"fill: rows {args.row_fill}, cols {args.col_fill} | pad fill: {args.pad_fill}")
    model = None
    if args.step_ms > 0:
        model = FakeModel(args.step_ms, args.step_kernels)
        print(f"training step: forward and backward of {args.step_kernels} kernels, "
              f"{model.ms:.2f} ms each on the GPU")

    header = f"{'method':<10} {'median ms':>10} {'min ms':>10} {'speedup':>8} {'ok':>4} {'max gap':>9}"
    if model:
        # step: time per training step; overhead: what the matcher adds to a step
        header += f" {'step ms':>9} {'overhead':>9}"
    records = []
    configs = itertools.product(
        args.batch, args.rows, args.cols or [None], args.dist, args.dtype
    )
    for batch, rows, cols, dist, dtype in configs:
        cols = cols or rows
        if args.pad_fill == "nan" and not dtype.startswith("float"):
            print(f"skip {dtype}: --pad-fill nan needs a float dtype")
            continue
        cost, n_rows, n_cols = make_problem(
            batch, rows, cols, args.row_fill, args.col_fill, dist,
            getattr(torch, dtype), args.pad_fill, args.seed,
        )
        c = cost.double().cpu().numpy()
        ref_costs = []
        for b, (nr, nc) in enumerate(zip(n_rows.tolist(), n_cols.tolist())):
            r, k = linear_sum_assignment(c[b, :nr, :nc])
            ref_costs.append(c[b, r, k].sum())

        print(f"\nB={batch} R={rows} C={cols} {dist} {dtype} | "
              f"n_rows {n_rows.min().item()}-{n_rows.max().item()}, "
              f"n_cols {n_cols.min().item()}-{n_cols.max().item()}")
        print(header)
        results = {}
        step_none = time_steps(None, cost, n_rows, n_cols, model, args.step_iters) if model else None
        for name in args.methods:
            fn = METHODS[name]
            result = fn(cost, n_rows, n_cols)
            ok, gap = check(cost, n_rows, n_cols, result, ref_costs)
            median, best = time_method(fn, (cost, n_rows, n_cols), args.warmup, args.repeats)
            results[name] = dict(median_ms=1e3 * median, min_ms=1e3 * best, ok=ok, max_gap=gap,
                                 step_ms=float("nan"), step_overhead_ms=float("nan"))
            if model:
                step = time_steps(fn, cost, n_rows, n_cols, model, args.step_iters)
                results[name].update(step_ms=step, step_overhead_ms=step - step_none)
        base = results.get(args.baseline, next(iter(results.values())))["median_ms"]
        for name, r in results.items():
            r["speedup"] = base / r["median_ms"]
            print(f"{name:<10} {r['median_ms']:>10.3f} {r['min_ms']:>10.3f} "
                  f"{r['speedup']:>7.2f}x {'yes' if r['ok'] else 'NO':>4} {r['max_gap']:>9.2g}"
                  + (f" {r['step_ms']:>9.3f} {r['step_overhead_ms']:>9.3f}" if model else ""))
            records.append(dict(
                gpu=gpu, batch=batch, rows=rows, cols=cols, dist=dist, dtype=dtype,
                row_fill=args.row_fill, col_fill=args.col_fill, pad_fill=args.pad_fill,
                threads=args.threads, kernel_latency_ms=latency,
                step_fwd_ms=model.ms if model else float("nan"),
                step_kernels=args.step_kernels if model else 0,
                step_none_ms=step_none if model else float("nan"), method=name, **r,
            ))
    POOL.shutdown()
    if PROCS is not None:
        PROCS.close()

    if args.out and records:
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            if new:
                writer.writeheader()
            writer.writerows(records)
        print(f"\nappended {len(records)} rows to {args.out}")


if __name__ == "__main__":
    main()
