# CUDA LAP Solver
[![PyPI version](https://badge.fury.io/py/torch-lap-cuda.svg)](https://badge.fury.io/py/torch-lap-cuda)
[![Downloads](https://static.pepy.tech/badge/torch-lap-cuda)](https://pepy.tech/project/torch-lap-cuda)
[![License](https://img.shields.io/badge/MIT-blue.svg)](https://opensource.org/licenses/MIT)

<h4 align="left">
    <p>
        <a href="#Installation">Installation</a> |
        <a href="#Usage">Usage</a> |
        <a href="#padded-and-rectangular-problems">Padded problems</a> |
        <a href="#Benchmarks">Benchmarks</a>
    <p>
</h4>

A fast CUDA implementation of the Linear Assignment Problem (LAP) solver for PyTorch, for batches of cost matrices that stay on the GPU.

The solver is an exact, batched shortest augmenting path algorithm: the algorithm behind `scipy.optimize.linear_sum_assignment` (D. F. Crouse, "On implementing 2D rectangular assignment algorithms", IEEE Transactions on Aerospace and Electronic Systems, 2016), with one CUDA block per problem. A Jonker-Volgenant style initialization matches most rows before the search starts. One function, `solve_lap`, handles square, rectangular and **padded** cost matrices.

## Features

- Fast CUDA-based implementation of the LAP solver
- Batched processing support for multiple cost matrices
- Padded and rectangular problems: each matrix in the batch can have its own number of valid rows and columns
- Exact: the same optimal total cost as SciPy
- Faster than the alternatives (SciPy, lapx, LAP1015, torch-linear-assignment) in every case of the [benchmarks](#benchmarks), from single problems to large batches. On padded batches it is up to 109× faster than SciPy with 16 threads and up to 22× faster than torch-linear-assignment.
- Asynchronous: no host synchronization, so it does not stall a training loop
- Seamless integration with PyTorch
- Supported cost types: `torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64`

## Requirements

- Python >= 3.9
- CUDA >= 11.0
- PyTorch
- NVIDIA GPU with compute capability >= 7.5 (A100 / sm_80 and newer use a faster code path)

## Installation

To install the package, you can use pip:

```bash
pip install torch-lap-cuda --no-build-isolation
```

You can install the package directly from source:

```bash
git clone https://github.com/dkobylianskii/torch-lap-cuda.git
cd torch-lap-cuda
pip install . --no-build-isolation
```

## Usage

Here's a simple example of how to use the LAP solver:

```python
import torch
from torch_lap_cuda import solve_lap

# Create a random cost matrix (batch_size x N x N)
batch_size = 128
size = 256
cost_matrix = torch.randn((batch_size, size, size), device="cuda")

# Solve the assignment problem
# assignments shape will be (batch_size, size)
# Each batch element contains the column indices for optimal assignment
assignments = solve_lap(cost_matrix)

# Calculate total costs
batch_idxs = torch.arange(batch_size, device=assignments.device).unsqueeze(1)
row_idxs = torch.arange(size, device=assignments.device).unsqueeze(0)
total_cost = cost_matrix[batch_idxs, row_idxs, assignments].sum()
```

The solver also supports 2D inputs for single matrices:

```python
# Single cost matrix (N x N)
cost_matrix = torch.randn((size, size), device="cuda")
assignments = solve_lap(cost_matrix)  # Shape: (size,)
```

In case of having multiple GPUs, you can specify the device for lap solver using the `device` argument:

```python
cost_matrix = torch.randn((batch_size, size, size), device="cuda:0")
assignments = solve_lap(cost_matrix, device="cuda:1")  # assignments will be on cuda:0
```

## Padded and rectangular problems

With `n_rows` / `n_cols`, `solve_lap` solves a batch of problems stored in one padded tensor `[B, R, C]`. Problem `b` uses only the block `cost[b, :n_rows[b], :n_cols[b]]`. Values outside that block are never read, so the padding can hold anything, including `NaN`. When a block is not square, `min(n_rows[b], n_cols[b])` pairs are matched, as in SciPy.

The result is a `[B, R]` tensor of column indices, with `-1` for padded rows and for rows left unmatched.

```python
import torch
from torch_lap_cuda import solve_lap

B, R, C = 64, 100, 150
cost = torch.randn(B, R, C, device="cuda")
n_rows = torch.randint(1, R + 1, (B,), device="cuda")  # valid rows per problem
n_cols = torch.randint(1, C + 1, (B,), device="cuda")  # valid columns per problem

assignment = solve_lap(cost, n_rows, n_cols)  # [B, R], int64

# Matched (row, column) pairs of problem 0
rows = torch.nonzero(assignment[0] >= 0).squeeze(1)
cols = assignment[0, rows]
```

The sizes can be `[B]` tensors, a single `int` for every problem, or `None` for the full size. Padding usually comes as a boolean mask with the valid entries first; pass `mask.sum(-1)`:

```python
query_valid = torch.ones(B, R, dtype=torch.bool, device="cuda")
target_valid = torch.arange(C, device="cuda") < n_cols[:, None]  # [B, C], valid entries first
assignment = solve_lap(cost, query_valid.sum(-1), target_valid.sum(-1))
```

### Matching predictions to targets

DETR/MaskFormer-style losses match a fixed set of predictions (queries) to a padded set of targets, and then reorder the predictions so that prediction `i` lines up with target `i`. `assignment_to_permutation` builds that ordering on the GPU. Position `i` holds the prediction matched to target `i`, and the unmatched predictions follow in ascending order:

```python
from torch_lap_cuda import solve_lap, assignment_to_permutation

num_queries, max_targets = 150, 150
costs = torch.rand(B, num_queries, max_targets, device="cuda")  # [batch, prediction, target]
n_targets = torch.randint(1, num_queries, (B,), device="cuda")   # n_targets <= num_queries

assignment = solve_lap(costs, num_queries, n_targets)
perm = assignment_to_permutation(assignment, max_targets)        # [B, num_queries]

pred_logits = torch.randn(B, num_queries, 6, device="cuda")
aligned = pred_logits[torch.arange(B, device="cuda")[:, None], perm]  # aligned[:, i] <-> target i
```

Matching several decoder layers at once is just a bigger batch: stack the costs as `[layers * batch, Q, T]`.

### Options and limits

- `threads_per_problem` (default `0`, automatic): CUDA threads per problem, a multiple of 32. The default (about one thread per column) was the fastest in our tests.
- `transposed_copy` (default `True`): problems with fewer valid columns than rows are searched over their columns. The solver first copies those valid blocks transposed so that reads are coalesced. `False` skips the copy and reads with a stride, which saves memory but is slower.
- `precision` (default `"auto"`), for float32/float16/bfloat16 costs: `"double"` keeps the solver's bookkeeping in double precision and is exact. `"single"` uses float32, which is much faster on GPUs with slow FP64 (consumer and workstation cards such as Titan RTX, RTX 30/40, A6000, L4). It can pick a slightly worse assignment when costs nearly tie. `"auto"` uses `"single"` only on such GPUs and `"double"` on A100/H100-class GPUs.
- `max(R, C)` can be at most 8192.
- float64 costs always use double precision and integer costs int64, so those results are exact.
- If a valid block has no finite assignment (for example a row of `inf`), that problem returns `-1` for every row. `NaN` and `-inf` inside a valid block are not supported.

## Input Requirements

- Cost matrices must be on a CUDA device
- Input can be 2D (R x C, a single problem) or 3D (B x R x C), square or rectangular, with optional per-problem valid sizes
- Supported cost types: `torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64`

## Benchmarks

Measured on a Perlmutter GPU node: NVIDIA A100-SXM4-80GB, AMD EPYC 7763 (CUDA 13.2, PyTorch 2.9.1). Median times in ms.
- **Timing:** end to end, from GPU tensors in to a GPU tensor out, so the CPU solvers include their copies to and from the GPU.
- **Correctness:** every result is checked against SciPy's optimal cost; all solvers below found it in every case.
- **Solvers:**
  - SciPy: `scipy.optimize.linear_sum_assignment` (1.17), one problem after another, or spread over 16 threads.
  - [lapx](https://github.com/rathaROG/lapx) (0.13): `lap.lapjvx`, Jonker-Volgenant, over 16 threads. Rectangular problems are padded to square.
  - lap1015: `lap_late` from [LAP1015](https://github.com/sguthe/lap-solver) (S. Guthe and D. Thuerck, ACM TOMS Algorithm 1015), Python binding built from source, over 16 processes (it holds the GIL, so threads do not help).
  - [torch-linear-assignment](https://github.com/ivan-chai/torch-linear-assignment) (0.1.0): GPU, one warp per problem. It has no per-problem sizes, so in the padded benchmark it solves the full padded matrices, with the padding set to a large constant.

### Full matrices

Square cost matrices with no padding. float32 costs drawn from a normal distribution:

| Problems (B × R × C) | SciPy | SciPy, 16 threads | lapx, 16 threads | lap1015, 16 processes | torch-linear-assignment | `solve_lap` |
|---|---|---|---|---|---|---|
| 1 × 64 × 64 | 0.215 | 0.313 | 0.235 | 1.96 | 0.540 | **0.156** |
| 1 × 256 × 256 | 2.00 | 2.07 | 1.81 | 4.50 | 3.46 | **0.537** |
| 1 × 512 × 512 | 9.25 | 9.30 | 16.3 | 11.7 | 16.8 | **1.84** |
| 64 × 64 × 64 | 8.31 | 1.92 | 2.80 | 4.97 | 0.637 | **0.279** |
| 64 × 256 × 256 | 138 | 12.7 | 17.3 | 22.1 | 4.94 | **1.23** |
| 64 × 512 × 512 | 609 | 60.0 | 87.0 | 128 | 25.8 | **3.56** |
| 1024 × 64 × 64 | 129 | 25.3 | 39.5 | 27.5 | 0.732 | **0.371** |
| 1024 × 256 × 256 | 2257 | 191 | 207 | 331 | 9.51 | **3.43** |
| 1024 × 512 × 512 | 9888 | 783 | 1082 | 1999 | 55.8 | **19.8** |

int32 costs drawn uniformly from 0–1023:

| Problems (B × R × C) | SciPy | SciPy, 16 threads | lapx, 16 threads | lap1015, 16 processes | torch-linear-assignment | `solve_lap` |
|---|---|---|---|---|---|---|
| 1 × 64 × 64 | 0.180 | 0.299 | 0.209 | 1.91 | 0.511 | **0.166** |
| 1 × 256 × 256 | 2.49 | 2.62 | 0.743 | 5.54 | 4.45 | **0.675** |
| 1 × 512 × 512 | 8.09 | 8.19 | 2.26 | 13.7 | 13.2 | **1.54** |
| 64 × 64 × 64 | 8.56 | 2.02 | 2.96 | 5.08 | 0.698 | **0.290** |
| 64 × 256 × 256 | 144 | 12.8 | 5.43 | 21.9 | 4.54 | **1.02** |
| 64 × 512 × 512 | 586 | 53.7 | 23.7 | 111 | 21.2 | **2.81** |
| 1024 × 64 × 64 | 136 | 25.0 | 38.9 | 26.3 | 0.755 | **0.412** |
| 1024 × 256 × 256 | 2365 | 193 | 106 | 345 | 10.2 | **3.65** |
| 1024 × 512 × 512 | 9638 | 743 | 303 | 2049 | 52.7 | **14.4** |

### Padded and rectangular problems

float32 normal costs with `NaN` padding. Every row is valid. The valid columns per problem are drawn at random: 10–99% of the columns for 150 × 150, and 25–100% for 512 × 512. This is the matching setup of a MaskFormer-style model: a fixed number of queries and a variable number of targets.

| Problems (B × R × C) | SciPy | SciPy, 16 threads | lapx, 16 threads | lap1015, 16 processes | torch-linear-assignment | `solve_lap` |
|---|---|---|---|---|---|---|
| 2560 × 150 × 150 | 485 | 121 | 232 | 294 | 10.3 | **1.32** |
| 16 × 512 × 512 | 54.4 | 12.3 | 24.2 | 36.0 | 29.1 | **1.35** |
| 128 × 512 × 512 | 407 | 54.5 | 129 | 189 | 35.8 | **1.59** |
| 512 × 512 × 512 | 1813 | 196 | 478 | 684 | 47.4 | **4.78** |
| 2048 × 512 × 512 | 7045 | 759 | 1851 | 2876 | 110 | **6.98** |

### Running the benchmark

`tests/benchmark.py` runs all of these. Optional solvers are used when they can be imported; `--help` lists the options. `--step-ms` also times each solver inside a training-like step.

```bash
python tests/benchmark.py --full --batch 1 64 1024 --rows 64 256 512 --dist normal      # full matrices
python tests/benchmark.py --batch 2560 --rows 150 --cols 150 \
    --row-fill 1 1 --col-fill 0.1 0.99 --dist normal --pad-fill nan                    # padded
```

## Testing

To run the test suite:

```bash
pytest tests/
```
