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

The solver is an exact, batched shortest augmenting path algorithm: the algorithm behind `scipy.optimize.linear_sum_assignment` (D. F. Crouse, "On implementing 2D rectangular assignment algorithms", IEEE Transactions on Aerospace and Electronic Systems, 2016), with one CUDA block per problem. It handles **padded and rectangular** cost matrices (`solve_lap_padded`) as well as plain square ones (`solve_lap`).

## Features

- Fast CUDA-based implementation of the LAP solver 
- Batched processing support for multiple cost matrices
- Padded and rectangular problems: each matrix in the batch can have its own number of valid rows and columns
- Exact: the same optimal total cost as SciPy
- Asynchronous: no host synchronization, so it does not stall a training loop
- Seamless integration with PyTorch
- Supports single and double precision types: `torch.int32, torch.int64, torch.float32, torch.float64`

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

`solve_lap_padded` solves a batch of problems stored in one padded tensor `[B, R, C]`. Problem `b` uses only the block `cost[b, :n_rows[b], :n_cols[b]]`. Values outside that block are never read, so the padding can hold anything, including `NaN`. When a block is not square, `min(n_rows[b], n_cols[b])` pairs are matched, as in SciPy.

The result is a `[B, R]` tensor of column indices, with `-1` for padded rows and for rows left unmatched.

```python
import torch
from torch_lap_cuda import solve_lap_padded

B, R, C = 64, 100, 150
cost = torch.randn(B, R, C, device="cuda")
n_rows = torch.randint(1, R + 1, (B,), device="cuda")  # valid rows per problem
n_cols = torch.randint(1, C + 1, (B,), device="cuda")  # valid columns per problem

assignment = solve_lap_padded(cost, n_rows, n_cols)  # [B, R], int64

# Matched (row, column) pairs of problem 0
rows = torch.nonzero(assignment[0] >= 0).squeeze(1)
cols = assignment[0, rows]
```

The sizes can be `[B]` tensors, a single `int` for every problem, or `None` for the full size. Padding usually comes as a boolean mask with the valid entries first; pass `mask.sum(-1)`:

```python
query_valid = torch.ones(B, R, dtype=torch.bool, device="cuda")
target_valid = torch.arange(C, device="cuda") < n_cols[:, None]  # [B, C], valid entries first
assignment = solve_lap_padded(cost, query_valid.sum(-1), target_valid.sum(-1))
```

### Matching predictions to targets

DETR/MaskFormer-style losses match a fixed set of predictions (queries) to a padded set of targets, and then reorder the predictions so that prediction `i` lines up with target `i`. `assignment_to_permutation` builds that ordering on the GPU. Position `i` holds the prediction matched to target `i`, and the unmatched predictions follow in ascending order:

```python
from torch_lap_cuda import solve_lap_padded, assignment_to_permutation

num_queries, max_targets = 150, 150
costs = torch.rand(B, num_queries, max_targets, device="cuda")  # [batch, prediction, target]
n_targets = torch.randint(1, num_queries, (B,), device="cuda")   # n_targets <= num_queries

assignment = solve_lap_padded(costs, num_queries, n_targets)
perm = assignment_to_permutation(assignment, max_targets)        # [B, num_queries]

pred_logits = torch.randn(B, num_queries, 6, device="cuda")
aligned = pred_logits[torch.arange(B, device="cuda")[:, None], perm]  # aligned[:, i] <-> target i
```

Matching several decoder layers at once is just a bigger batch: stack the costs as `[layers * batch, Q, T]`.

### Options and limits

- `threads_per_problem` (default `0`, automatic): CUDA threads per problem, a multiple of 32. The default (about one thread per column) was the fastest in our tests.
- `transposed_copy` (default `True`): problems with fewer valid columns than rows are searched over their columns. The solver first copies those valid blocks transposed so that reads are coalesced. `False` skips the copy and reads with a stride, which saves memory but is slower.
- `precision` (default `"auto"`), for float32 costs: `"double"` keeps the solver's bookkeeping in double precision and is exact. `"single"` uses float32, which is much faster on GPUs with slow FP64 (consumer and workstation cards such as Titan RTX, RTX 30/40, A6000, L4). It can pick a slightly worse assignment when costs nearly tie. `"auto"` uses `"single"` only on such GPUs and `"double"` on A100/H100-class GPUs.
- `max(R, C)` can be at most 8192.
- float64 costs always use double precision and integer costs int64, so those results are exact.
- If a valid block has no finite assignment (for example a row of `inf`), that problem returns `-1` for every row. `NaN` and `-inf` inside a valid block are not supported.

## Input Requirements

- Cost matrices must be on a CUDA device
- `solve_lap`: input can be either 2D (N x N) or 3D (batch_size x N x N), and matrices must be square
- `solve_lap_padded`: input can be 2D (R x C) or 3D (B x R x C), with per-problem valid sizes
- Supports single and double precision types: `torch.int32, torch.int64, torch.float32, torch.float64`

## Benchmarks

### Padded and rectangular problems

Measured on an NVIDIA A100-SXM4-80GB (CUDA 13.2, PyTorch 2.9.1).
- **Costs:** normal random, float32, with `NaN` padding.
- **Problems:** every row is valid; the valid columns per problem are drawn at random (10–99% for 150 × 150, 25–100% for 512 × 512).
- **Timing:** end to end, from GPU tensors in to a GPU tensor out, so SciPy includes its CPU copies. All results have SciPy's optimal cost.

| Batch of padded problems | SciPy, 16 threads | [torch-linear-assignment](https://github.com/ivan-chai/torch-linear-assignment) | `solve_lap_padded` |
|---|---|---|---|
| 2560 × 150 × 150 | 127 ms | 10.3 ms | **1.4 ms** |
| 16 × 512 × 512 | 11.5 ms | 29.1 ms | **2.9 ms** |
| 128 × 512 × 512 | 54.6 ms | 36.0 ms | **2.8 ms** |
| 512 × 512 × 512 | 198 ms | 47.5 ms | **8.7 ms** |
| 2048 × 512 × 512 | 756 ms | 112 ms | **11.0 ms** |

torch-linear-assignment has no per-problem sizes, so it solves the full padded matrices.

To run this benchmark (`--help` lists the options; `--step-ms` also times each solver inside a training-like step):

```bash
python tests/benchmark_padded.py --batch 64 --rows 150 --cols 150 --row-fill 1 1 --col-fill 0.1 1 --pad-fill nan
```

## Testing

To run the test suite:

```bash
pytest tests/
```
