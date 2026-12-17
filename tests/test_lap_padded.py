import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from torch_lap_cuda import assignment_to_permutation, solve_lap


def make_costs(batch, rows, cols, dtype, kind, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, rows, cols)
    if kind == "randint":
        return torch.randint(0, 64, shape, device="cuda", generator=g).to(dtype)
    if kind == "randn":
        return torch.randn(shape, device="cuda", generator=g).to(dtype)
    return (1e3 * torch.rand(shape, device="cuda", generator=g)).to(dtype)


def check_against_scipy(cost, n_rows, n_cols, result, exact_pairs):
    c = cost.double().cpu().numpy()
    res = result.cpu().numpy()
    R = cost.shape[1]
    for b, (nr, nc) in enumerate(zip(n_rows.tolist(), n_cols.tolist())):
        r = res[b]
        assert (r[nr:] == -1).all(), "padded rows must be -1"
        rows = np.flatnonzero(r >= 0)
        cols = r[rows]
        assert (rows < nr).all() and (cols < nc).all(), "matched outside the valid block"
        assert len(np.unique(cols)) == len(cols) == min(nr, nc)
        ref_rows, ref_cols = linear_sum_assignment(c[b, :nr, :nc])
        ref_cost = c[b, ref_rows, ref_cols].sum()
        np.testing.assert_allclose(c[b, rows, cols].sum(), ref_cost, rtol=1e-9, atol=1e-9)
        if exact_pairs:
            ref = np.full(R, -1)
            ref[ref_rows] = ref_cols
            assert np.array_equal(ref, r)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["rand", "randn", "randint"])
@pytest.mark.parametrize("rows, cols", [(1, 1), (7, 5), (64, 64), (100, 150), (150, 100), (257, 300)])
@pytest.mark.parametrize("threads", [0, 32, 64])
def test_padded_random(dtype, kind, rows, cols, threads):
    batch = 32
    g = torch.Generator(device="cuda").manual_seed(1)
    n_rows = torch.randint(1, rows + 1, (batch,), device="cuda", generator=g)
    n_cols = torch.randint(1, cols + 1, (batch,), device="cuda", generator=g)
    cost = make_costs(batch, rows, cols, dtype, kind)
    result = solve_lap(cost, n_rows, n_cols, threads_per_problem=threads)
    assert result.shape == (batch, rows) and result.dtype == torch.int64
    exact = kind != "randint" and dtype in (torch.float32, torch.float64)
    check_against_scipy(cost, n_rows, n_cols, result, exact_pairs=exact)


@pytest.mark.parametrize("pad", [float("nan"), -1e30, float("inf"), float("-inf")])
def test_padding_is_never_read(pad):
    batch, rows, cols = 64, 120, 150
    g = torch.Generator(device="cuda").manual_seed(2)
    n_rows = torch.randint(1, rows + 1, (batch,), device="cuda", generator=g)
    n_cols = torch.randint(1, cols + 1, (batch,), device="cuda", generator=g)
    cost = make_costs(batch, rows, cols, torch.float32, "randn")
    clean = solve_lap(cost, n_rows, n_cols)
    r = torch.arange(rows, device="cuda")[None, :, None] < n_rows[:, None, None]
    c = torch.arange(cols, device="cuda")[None, None, :] < n_cols[:, None, None]
    poisoned = cost.masked_fill(~(r & c), pad)
    assert torch.equal(solve_lap(poisoned, n_rows, n_cols), clean)
    check_against_scipy(cost, n_rows, n_cols, clean, exact_pairs=True)


def test_edge_sizes():
    cost = torch.randn(6, 10, 12, device="cuda")
    n_rows = torch.tensor([0, 10, 1, 10, 3, 10], device="cuda")
    n_cols = torch.tensor([5, 0, 12, 1, 12, 12], device="cuda")
    result = solve_lap(cost, n_rows, n_cols)
    assert (result[0] == -1).all() and (result[1] == -1).all()
    check_against_scipy(cost, n_rows, n_cols, result, exact_pairs=True)


def test_constant_costs():
    cost = torch.ones(4, 50, 80, device="cuda")
    n_rows = torch.tensor([50, 20, 50, 1], device="cuda")
    n_cols = torch.tensor([80, 80, 30, 1], device="cuda")
    check_against_scipy(cost, n_rows, n_cols, solve_lap(cost, n_rows, n_cols), exact_pairs=False)


def test_defaults_and_2d():
    cost = torch.randn(30, 40, device="cuda")
    result = solve_lap(cost)
    assert result.shape == (30,)
    _, ref_cols = linear_sum_assignment(cost.cpu().numpy())
    assert np.array_equal(result.cpu().numpy(), ref_cols)
    batch = torch.randn(3, 30, 40, device="cuda")
    assert torch.equal(solve_lap(batch, 20, 40)[:, 20:], torch.full((3, 10), -1, device="cuda"))


def test_large_values():
    # far above INT_MAX / float32 precision of small differences relative to an offset
    cost = (1e12 + torch.randint(0, 1000, (8, 64, 96), device="cuda")).to(torch.int64)
    n = torch.full((8,), 64, device="cuda")
    check_against_scipy(cost, n, torch.full((8,), 96, device="cuda"), solve_lap(cost, n, 96), exact_pairs=False)


def test_no_host_sync():
    cost = torch.randn(256, 150, 150, device="cuda")
    n_rows = torch.full((256,), 150, device="cuda")
    n_cols = torch.randint(15, 150, (256,), device="cuda")
    solve_lap(cost, n_rows, n_cols)  # warm up
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        solve_lap(cost, n_rows, n_cols)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_permutation_matches_reference_matcher():
    # reference matcher: solve valid targets x queries with scipy, then append unmatched queries ascending
    batch, queries, targets = 64, 150, 150
    cost = torch.randn(batch, queries, targets, device="cuda")
    n_t = torch.randint(1, queries, (batch,), device="cuda")
    perm = assignment_to_permutation(solve_lap(cost, queries, n_t), targets)
    c = cost.cpu().numpy()
    for b, nt in enumerate(n_t.tolist()):
        _, pred = linear_sum_assignment(c[b, :, :nt].T)
        rest = np.setdiff1d(np.arange(queries), pred)
        assert np.array_equal(perm[b].cpu().numpy(), np.concatenate([pred, rest]))


@pytest.mark.parametrize("high", [2, 4, 100])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_ties_large(dtype, high):
    # many exact ties: exercises the batched tie steps and the greedy start rounds
    for seed in range(3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        cost = torch.randint(0, high, (48, 300, 512), device="cuda", generator=g).to(dtype)
        n_rows = torch.randint(1, 301, (48,), device="cuda", generator=g)
        n_cols = torch.randint(1, 513, (48,), device="cuda", generator=g)
        result = solve_lap(cost, n_rows, n_cols)
        check_against_scipy(cost, n_rows, n_cols, result, exact_pairs=False)


@pytest.mark.parametrize("precision", ["single", "double", "auto"])
def test_precision_modes(precision):
    # "single" may differ from the optimum by rounding only; double must be exact
    batch, rows, cols = 64, 150, 200
    g = torch.Generator(device="cuda").manual_seed(5)
    n_rows = torch.randint(1, rows + 1, (batch,), device="cuda", generator=g)
    n_cols = torch.randint(1, cols + 1, (batch,), device="cuda", generator=g)
    cost = make_costs(batch, rows, cols, torch.float32, "randn")
    result = solve_lap(cost, n_rows, n_cols, precision=precision)
    if precision == "single":
        c = cost.double().cpu().numpy()
        res = result.cpu().numpy()
        for b, (nr, nc) in enumerate(zip(n_rows.tolist(), n_cols.tolist())):
            rows_ = np.flatnonzero(res[b] >= 0)
            assert len(np.unique(res[b][rows_])) == len(rows_) == min(nr, nc)
            r, k = linear_sum_assignment(c[b, :nr, :nc])
            assert c[b, rows_, res[b][rows_]].sum() <= c[b, r, k].sum() + 1e-4
    else:
        check_against_scipy(cost, n_rows, n_cols, result, exact_pairs=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int32])
def test_reproducible(dtype):
    # tie batching builds frontiers with atomics; the result must not depend on their order
    g = torch.Generator(device="cuda").manual_seed(11)
    cost = torch.randint(0, 8, (64, 300, 400), device="cuda", generator=g).to(dtype)
    n_rows = torch.randint(1, 301, (64,), device="cuda", generator=g)
    n_cols = torch.randint(1, 401, (64,), device="cuda", generator=g)
    first = solve_lap(cost, n_rows, n_cols)
    for _ in range(10):
        assert torch.equal(solve_lap(cost, n_rows, n_cols), first)


def test_empty_dimensions():
    for shape in [(0, 4, 4), (2, 0, 4), (2, 4, 0)]:
        c = torch.empty(shape, device="cuda", dtype=torch.float32)
        r = solve_lap(c)
        assert r.shape == shape[:2] and r.dtype == torch.int64
        if r.numel():
            assert (r == -1).all()
    c = torch.randn(3, 5, 6, device="cuda")
    assert (solve_lap(c, 0, 6) == -1).all()
    assert (solve_lap(c, 5, 0) == -1).all()


def test_48kb_smem_boundary():
    # N=2450 float32 has dynamic smem near 48KB; total smem (dynamic + static) exceeds 48KB
    c = torch.randn(1, 2450, 2450, device="cuda", dtype=torch.float32)
    r = solve_lap(c)
    assert r.shape == (1, 2450)
    assert torch.equal(r[0].sort().values, torch.arange(2450, device="cuda"))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_signed_zero_and_inf_entries(dtype):
    # -0.0 must compare equal to +0.0 (lowest column index wins)
    c_zero = torch.tensor([[[0.0, -0.0], [0.0, 0.0]]], device="cuda", dtype=dtype)
    assert solve_lap(c_zero)[0].tolist() == [0, 1]

    # Partially +inf feasible matrix (some rows have only one finite entry, so 2nd min is +inf)
    inf = float("inf")
    c_part = torch.tensor([[[1.0, inf, inf], [2.0, 3.0, inf], [inf, 4.0, 5.0]]], device="cuda", dtype=dtype)
    assert solve_lap(c_part)[0].tolist() == [0, 1, 2]

    # Infeasible matrix (a column of all +inf in a square problem) -> all -1
    c_inf = torch.tensor([[[1.0, inf], [2.0, inf]]], device="cuda", dtype=dtype)
    assert solve_lap(c_inf)[0].tolist() == [-1, -1]


def test_large_batch_transposed_copy():
    # Exercises B > 65535 with nc < nr (transposed_copy grid.x = B)
    B = 70000
    c = torch.tensor([[1.0], [0.0]], device="cuda").expand(B, 2, 1).contiguous()
    r = solve_lap(c)
    assert r.shape == (B, 2)
    assert (r[:, 0] == -1).all() and (r[:, 1] == 0).all()


def test_invalid_device_and_size_types():
    c = torch.randn(2, 4, 4, device="cuda")
    with pytest.raises(ValueError, match="CUDA"):
        solve_lap(c, device="cpu")
    with pytest.raises(TypeError):
        solve_lap(c, n_rows=torch.tensor([4.0, 4.0], device="cuda"))
    with pytest.raises(TypeError):
        solve_lap(c, n_rows=True)
