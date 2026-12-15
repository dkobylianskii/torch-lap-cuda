import torch
import warnings
import torch_lap_cuda_lib
from typing import Union


@torch.no_grad()
def solve_lap(cost_matrix: torch.Tensor, device: Union[torch.device, str, int] = None) -> torch.Tensor:
    """
    Solve a batch of square Linear Assignment Problems on the GPU.

    A convenience wrapper around solve_lap_padded for full square matrices.

    Args:
        cost_matrix (torch.Tensor): A square matrix of costs (BxNxN) on GPU.
        The first dimension is the batch size, and the last two dimensions are the cost matrix.
        If the input is 2D, it is assumed to be a single batch (B=1).
        device: GPU to solve on; the result is returned on the input's device.

    Returns:
        torch.Tensor: Assignment vector where index i contains the column assigned to row i.
    """
    squeeze_ = False
    if not isinstance(cost_matrix, torch.Tensor):
        raise TypeError("Input must be a PyTorch tensor")
    if cost_matrix.device.type != "cuda":
        raise ValueError("Input tensor must be on CUDA device")
    if cost_matrix.dim() != 3:
        warnings.warn(
            f"Input tensor should be 3D (batch_size, size, size), but got {cost_matrix.dim()}D"
            " - assuming batch_size=1 for 2D input.",
            UserWarning,
        )
        squeeze_ = True
        cost_matrix = cost_matrix.unsqueeze(0)
    if cost_matrix.size(1) != cost_matrix.size(2):
        raise ValueError("Input tensor must be square (size, size) for each batch")
    if device is None:
        device = cost_matrix.device

    solve_device = torch.device(device)
    with torch.cuda.device(solve_device):
        assignments = solve_lap_padded(cost_matrix.to(solve_device)).to(cost_matrix.device)
    return assignments.squeeze(0) if squeeze_ else assignments


@torch.no_grad()
def solve_lap_padded(
    cost_matrix: torch.Tensor,
    n_rows: Union[torch.Tensor, int, None] = None,
    n_cols: Union[torch.Tensor, int, None] = None,
    threads_per_problem: int = 0,
    transposed_copy: bool = True,
    precision: str = "auto",
) -> torch.Tensor:
    """
    Solve a batch of padded, possibly rectangular, linear assignment problems exactly.

    Problem b uses only cost_matrix[b, :n_rows[b], :n_cols[b]]; values outside that block
    are never read (they may be NaN). min(n_rows[b], n_cols[b]) pairs are matched, as in
    scipy.optimize.linear_sum_assignment. Runs asynchronously on the current CUDA stream.

    Args:
        cost_matrix (torch.Tensor): Costs [B, R, C] (or [R, C]) on a CUDA device;
            int32, int64, float32 or float64.
        n_rows, n_cols: Valid rows/columns per problem: a [B] tensor, an int for all
            problems, or None for the full size. For prefix masks use mask.sum(-1).
        threads_per_problem: CUDA threads working on each problem (a multiple of 32);
            0 picks a default from the matrix size. Raised if needed so that each thread
            owns at most 8 columns. max(R, C) can be at most 8192.
        transposed_copy: Problems with fewer valid columns than rows are searched over
            columns. If True, a transposed copy of the costs makes those reads coalesced;
            if False they are strided (no extra memory).
        precision: Bookkeeping precision for float32 costs. "double" is exact (same optimal
            cost as SciPy). "single" uses float32, which is much faster on GPUs with slow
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
    squeeze = cost_matrix.dim() == 2
    if squeeze:
        cost_matrix = cost_matrix.unsqueeze(0)
    if cost_matrix.dim() != 3:
        raise ValueError(f"Input tensor must be 2D or 3D, got {cost_matrix.dim()}D")
    B, R, C = cost_matrix.shape

    def sizes(n, full):
        if n is None:
            n = full
        if isinstance(n, int):
            return torch.full((B,), n, dtype=torch.long, device=cost_matrix.device)
        return n.reshape(B)

    assignments = torch_lap_cuda_lib.solve_lap_padded(
        cost_matrix, sizes(n_rows, R), sizes(n_cols, C), threads_per_problem, transposed_copy,
        {"auto": 0, "double": 1, "single": 2}[precision],
    )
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
        assignment (torch.Tensor): [B, R] or [R] from solve_lap_padded (column or -1).
        n_cols (int): Padded number of columns C of the cost matrix.

    Returns:
        torch.Tensor: [B, R] or [R] int64 permutation of the rows. No host sync.
    """
    rows = torch.arange(assignment.shape[-1], device=assignment.device)
    key = torch.where(assignment >= 0, assignment, n_cols + rows)  # all keys distinct
    return torch.argsort(key, dim=-1)
