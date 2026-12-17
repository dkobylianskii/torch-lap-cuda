import torch
import torch_lap_cuda_lib
from typing import Union


@torch.no_grad()
def solve_lap(
    cost_matrix: torch.Tensor,
    n_rows: Union[torch.Tensor, int, None] = None,
    n_cols: Union[torch.Tensor, int, None] = None,
    *,
    device: Union[torch.device, str, int, None] = None,
    threads_per_problem: int = 0,
    transposed_copy: bool = True,
    precision: str = "auto",
) -> torch.Tensor:
    """
    Solve a batch of linear assignment problems exactly on the GPU.

    The matrices may be rectangular and padded: problem b uses only
    cost_matrix[b, :n_rows[b], :n_cols[b]], and values outside that block are never read
    (they may be NaN). min(n_rows[b], n_cols[b]) pairs are matched, as in
    scipy.optimize.linear_sum_assignment. Runs asynchronously on the current CUDA stream.

    Args:
        cost_matrix (torch.Tensor): Costs [B, R, C] (or [R, C] for a single problem) on a
            CUDA device; int32, int64, float16, bfloat16, float32 or float64.
            16-bit costs are read as is (half the memory traffic) and solved exactly
            for those values.
        n_rows, n_cols: Valid rows/columns per problem: a [B] tensor, an int for all
            problems, or None for the full size. For prefix masks use mask.sum(-1).
        device: GPU to solve on; the result is returned on the input's device.
        threads_per_problem: CUDA threads working on each problem (a multiple of 32);
            0 picks a default from the matrix size. Raised if needed so that each thread
            owns at most 8 columns. max(R, C) can be at most 8192.
        transposed_copy: Problems with fewer valid columns than rows are searched over
            columns. If True, a transposed copy of the costs makes those reads coalesced;
            if False they are strided (no extra memory).
        precision: Bookkeeping precision for float32/float16/bfloat16 costs. "double" is
            exact (same optimal cost as SciPy). "single" uses float32, which is much faster on GPUs with slow
            FP64 (consumer and workstation cards) but can pick a slightly worse assignment
            when costs nearly tie. "auto" picks "single" only on such GPUs.
            float64 costs always use double, integer costs int64.

    Returns:
        torch.Tensor: [B, R] (or [R]) int64; the column assigned to each row, or -1 for
        padded and unmatched rows.
    """
    if not isinstance(cost_matrix, torch.Tensor):
        raise TypeError("Input must be a PyTorch tensor")
    if cost_matrix.device.type != "cuda":
        raise ValueError("Input tensor must be on CUDA device")
    if precision not in ("auto", "double", "single"):
        raise ValueError(f"precision must be 'auto', 'double' or 'single', got {precision!r}")
    squeeze = cost_matrix.dim() == 2
    if squeeze:
        cost_matrix = cost_matrix.unsqueeze(0)
    if cost_matrix.dim() != 3:
        raise ValueError(f"Input tensor must be 2D or 3D, got {cost_matrix.dim()}D")
    B, R, C = cost_matrix.shape
    solve_device = torch.device(device) if device is not None else cost_matrix.device
    if solve_device.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {solve_device!r}")

    def parse_size(n, full, name):  # -> ([B] tensor or None, size used without a tensor)
        if n is None or (isinstance(n, int) and not isinstance(n, bool)):
            return None, full if n is None else n
        if isinstance(n, torch.Tensor) and not (n.is_floating_point() or n.dtype == torch.bool):
            return n.reshape(B).to(solve_device), full
        got = n.dtype if isinstance(n, torch.Tensor) else type(n).__name__
        raise TypeError(f"{name} must be an int, an integer tensor or None, got {got}")

    nr_tensor, nr_const = parse_size(n_rows, R, "n_rows")
    nc_tensor, nc_const = parse_size(n_cols, C, "n_cols")

    with torch.cuda.device(solve_device):
        assignments = torch_lap_cuda_lib.solve_lap(
            cost_matrix.to(solve_device), nr_tensor, nc_tensor, nr_const, nc_const,
            threads_per_problem, transposed_copy,
            {"auto": 0, "double": 1, "single": 2}[precision],
        )
    assignments = assignments.to(cost_matrix.device)
    return assignments.squeeze(0) if squeeze else assignments


def assignment_to_permutation(assignment: torch.Tensor, n_cols: int) -> torch.Tensor:
    """
    Turn a row -> column assignment into a permutation of the rows ordered by column.

    Position i of the result holds the row matched to column i, for every matched column
    in increasing order, followed by the unmatched rows in increasing order. When every
    valid column is matched (n_cols[b] <= rows), positions 0..n_cols[b]-1 line up with
    the columns, which is the layout MaskFormer-style matchers use to gather predictions
    (rows = predictions/queries, columns = targets).

    Args:
        assignment (torch.Tensor): [B, R] or [R] from solve_lap (column or -1).
        n_cols (int): Padded number of columns C of the cost matrix.

    Returns:
        torch.Tensor: [B, R] or [R] int64 permutation of the rows. No host sync.
    """
    rows = torch.arange(assignment.shape[-1], device=assignment.device)
    key = torch.where(assignment >= 0, assignment, n_cols + rows)  # all keys distinct
    return torch.argsort(key, dim=-1)
