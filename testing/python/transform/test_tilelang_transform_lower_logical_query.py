"""Tests for LowerLogicalQuery unifying T.any_of / T.all_of with ReduceOp."""

from __future__ import annotations

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.backend.target import determine_target
from tilelang.layout import make_swizzled_layout
from tvm import IRModule, tirx


_CUDA_TARGET = {"kind": "cuda", "arch": "sm_90a"}
_ROCM_GFX90A_TARGET = {"kind": "rocm", "mcpu": "gfx90a"}
_ROCM_GFX1100_TARGET = {"kind": "rocm", "mcpu": "gfx1100"}


def _logical_op(op: str, buf):
    return T.any_of(buf) if op == "any_of" else T.all_of(buf)


def _expected_reducer_name(op: str) -> str:
    return "tl::AnyOp" if op == "any_of" else "tl::AllOp"


def _expected_reduce_kind(op: str) -> str:
    return '"any"' if op == "any_of" else '"all"'


def _run_lower_logical_query(func, target=_CUDA_TARGET) -> str:
    mod = IRModule({"main": func})
    mod = tirx.transform.BindTarget(determine_target(target, return_object=True))(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=True, default_threads=128)(mod)
    mod = tilelang.transform.LowerLogicalQuery()(mod)
    return mod["main"].script()


# ---------------------------------------------------------------------------
# Pure-IR pass tests (runnable on any host without GPU/CUDA build)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize(
    "target,threads",
    [
        (_CUDA_TARGET, 32),
        (_CUDA_TARGET, 128),
        (_ROCM_GFX90A_TARGET, 64),
        (_ROCM_GFX1100_TARGET, 32),
    ],
)
def test_ir_uniform_shared_query_uses_collective_reduce(op, target, threads):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "int32"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((128,), "int32")
            T.copy(A, shared)
            if _logical_op(op, shared):
                Out[0] = True
            else:
                Out[0] = False

    ir_str = _run_lower_logical_query(kernel, target=target)
    assert "T.reduce(" in ir_str
    assert _expected_reduce_kind(op) in ir_str
    assert "T.any_of(" not in ir_str
    assert "T.all_of(" not in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_uniform_fragment_query_uses_collective_reduce(op):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "float32"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            frag = T.alloc_fragment((128,), "float32")
            out_frag = T.alloc_fragment((1,), "bool")
            T.copy(A, frag)
            out_frag[0] = _logical_op(op, frag)
            T.copy(out_frag, Out)

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" in ir_str
    assert _expected_reduce_kind(op) in ir_str
    assert "T.any_of(" not in ir_str
    assert "T.all_of(" not in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize(
    "target,threads",
    [
        (_CUDA_TARGET, 48),
        (_ROCM_GFX90A_TARGET, 32),
    ],
)
def test_ir_partial_warp_shared_query_falls_back_to_serial_scan(op, target, threads):
    @T.prim_func
    def kernel(A: T.Tensor((70,), "bool"), Out: T.Tensor((threads,), "bool")):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((70,), "bool")
            for i in T.serial(70):
                shared[i] = A[i]
            Out[tx] = _logical_op(op, shared)

    ir_str = _run_lower_logical_query(kernel, target=target)
    assert "T.reduce(" not in ir_str
    assert "T.any_of(" not in ir_str
    assert "T.all_of(" not in ir_str
    assert "logical_idx_" in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_divergent_if_shared_query_falls_back_to_serial_scan(op):
    @T.prim_func
    def kernel(A: T.Tensor((64,), "bool"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((64,), "bool")
            T.copy(A, shared)
            if tx == 0:
                Out[0] = _logical_op(op, shared)

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" not in ir_str
    assert "logical_idx_" in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("extent,chunked", [(16, False), (64, True)])
def test_ir_serial_scan_exits_early_between_chunks(op, extent, chunked):
    @T.prim_func
    def kernel(A: T.Tensor((extent,), "bool"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((extent,), "bool")
            T.copy(A, shared)
            if tx == 0:
                Out[0] = _logical_op(op, shared)

    ir_str = _run_lower_logical_query(kernel)
    assert "T.unroll(" in ir_str
    # Regions larger than one chunk stop scanning once the result is decided.
    assert ("while " in ir_str) == chunked, ir_str
    assert ("_chunk_" in ir_str) == chunked, ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_divergent_bind_alias_falls_back_to_serial_scan(op):
    @T.prim_func
    def kernel(A: T.Tensor((64,), "bool"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            lane_alias = tx % 32
            shared = T.alloc_shared((64,), "bool")
            T.copy(A, shared)
            if lane_alias == 0:
                Out[0] = _logical_op(op, shared)

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" not in ir_str
    assert "logical_idx_" in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_divergent_loop_shared_query_falls_back_to_serial_scan(op):
    @T.prim_func
    def kernel(A: T.Tensor((64,), "bool"), Out: T.Tensor((128,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((64,), "bool")
            T.copy(A, shared)
            for _ in T.serial(tx + 1):
                Out[tx] = _logical_op(op, shared)

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" not in ir_str
    assert "logical_idx_" in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_lane_dependent_region_falls_back_to_serial_scan(op):
    @T.prim_func
    def kernel(A: T.Tensor((256,), "bool"), Out: T.Tensor((128,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((256,), "bool")
            T.copy(A, shared)
            Out[tx] = _logical_op(op, shared[tx : tx + 8])

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" not in ir_str
    assert "logical_idx_" in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_divergent_fragment_query_rejected(op):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "bool"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            frag = T.alloc_fragment((128,), "bool")
            T.copy(A, frag)
            if tx == 0:
                Out[0] = _logical_op(op, frag)

    with pytest.raises(Exception, match="collective reduction"):
        _run_lower_logical_query(kernel)


def test_ir_while_fragment_query_rewrites_condition_loop():
    @T.prim_func
    def kernel(A: T.Tensor((128,), "int32"), Count: T.Tensor((1,), "int32")):
        with T.Kernel(1, threads=128):
            frag = T.alloc_fragment((128,), "int32")
            T.copy(A, frag)
            iters = T.alloc_local((1,), "int32")
            iters[0] = 0
            with T.While(T.any_of(frag) and iters[0] < 3):
                T.clear(frag)
                iters[0] = iters[0] + 1
            Count[0] = iters[0]

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" in ir_str
    assert "break_loop" in ir_str
    assert "tl.any_of" not in ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_swizzled_shared_row_query_uses_collective_reduce(op):
    @T.prim_func
    def kernel(A: T.Tensor((16, 64), "float16"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({shared: make_swizzled_layout(shared)})
            T.copy(A, shared)
            Out[0] = _logical_op(op, shared[7:8, :])

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" in ir_str
    assert _expected_reduce_kind(op) in ir_str


def _is_guarded_by(ir_str: str, marker: str, guard_text: str) -> bool:
    """Whether the first line containing ``marker`` is nested in an ``if``
    whose condition contains ``guard_text``."""
    lines = ir_str.splitlines()
    idx = next(i for i, line in enumerate(lines) if marker in line)
    indent = len(lines[idx]) - len(lines[idx].lstrip())
    for line in reversed(lines[:idx]):
        stripped = line.strip()
        line_indent = len(line) - len(line.lstrip())
        if not stripped or line_indent >= indent:
            continue
        if stripped.startswith("if ") and guard_text in stripped:
            return True
        indent = line_indent
    return False


@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("form", ["if_then_else", "and"])
def test_ir_uniform_guarded_query_keeps_guard(op, form):
    # S[n, :] is only in bounds when n < 4: the hoisted copy/reduce must stay
    # under that (block-uniform) guard instead of running unconditionally.
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), "int32"), n: T.int32, Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((4, 8), "int32")
            T.copy(A, shared)
            if form == "if_then_else":
                Out[0] = T.if_then_else(n < 4, _logical_op(op, shared[n, 0:8]), False)
            else:
                Out[0] = n < 4 and _logical_op(op, shared[n, 0:8])

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" in ir_str
    assert _is_guarded_by(ir_str, "T.reduce(", "n < 4")
    # The hoisted staging copy reads S[n, :]; the A -> S copy above is unguarded.
    assert _is_guarded_by(ir_str, "T.copy(T.region(shared[n", "n < 4")


@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("form", ["if_then_else", "or"])
def test_ir_divergent_guarded_query_keeps_guard_on_serial_scan(op, form):
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), "int32"), n: T.int32, Out: T.Tensor((128,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((4, 8), "int32")
            T.copy(A, shared)
            if form == "if_then_else":
                Out[tx] = T.if_then_else(tx < n, _logical_op(op, shared[n, 0:8]), False)
            else:
                Out[tx] = tx >= n or _logical_op(op, shared[n, 0:8])

    ir_str = _run_lower_logical_query(kernel)
    assert "T.reduce(" not in ir_str
    assert "logical_idx_" in ir_str
    guard = "tx < n" if form == "if_then_else" else "not tx >= n"
    assert _is_guarded_by(ir_str, "logical_idx_", guard), ir_str


@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_ir_in_bounds_query_under_divergent_guard_stays_collective(op):
    # A full fragment query cannot fault, so it is evaluated speculatively and
    # stays a converged collective even under a lane-dependent condition.
    @T.prim_func
    def kernel(A: T.Tensor((128,), "int32"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            frag = T.alloc_fragment((128,), "int32")
            T.copy(A, frag)
            if tx == 0:
                Out[0] = T.if_then_else(tx == 0, _logical_op(op, frag), False)

    with pytest.raises(Exception, match="collective reduction"):
        # The enclosing IfThenElse statement is still divergent.
        _run_lower_logical_query(kernel)

    @T.prim_func
    def kernel_expr_only(A: T.Tensor((128,), "int32"), Out: T.Tensor((128,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            frag = T.alloc_fragment((128,), "int32")
            T.copy(A, frag)
            Out[tx] = tx == 0 and _logical_op(op, frag)

    ir_str = _run_lower_logical_query(kernel_expr_only)
    assert "T.reduce(" in ir_str
    assert not _is_guarded_by(ir_str, "T.reduce(", "tx == 0")


# ---------------------------------------------------------------------------
# End-to-end CUDA codegen & GPU runtime tests
# ---------------------------------------------------------------------------


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("threads", [32, 128])
def test_cuda_codegen_uniform_shared_uses_warp_vote_allreduce(op, threads):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "int32"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((128,), "int32")
            T.copy(A, shared)
            Out[0] = _logical_op(op, shared)

    compiled = tilelang.compile(kernel, out_idx=-1, target="cuda")
    src = compiled.get_kernel_source()
    assert "tl::AllReduce<" in src
    assert _expected_reducer_name(op) in src
    assert "tl::Any(" not in src
    assert "tl::All(" not in src


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cuda_partial_warp_70_elements_index_20(op):
    @T.prim_func
    def kernel(A: T.Tensor((70,), "bool"), Out: T.Tensor((48,), "bool")):
        with T.Kernel(1, threads=48):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((70,), "bool")
            for i in T.serial(70):
                shared[i] = A[i]
            Out[tx] = _logical_op(op, shared)

    compiled = tilelang.compile(kernel, out_idx=-1, target="cuda")
    src = compiled.get_kernel_source()
    assert "tl::AllReduce<" not in src
    if op == "any_of":
        data = torch.zeros(70, dtype=torch.bool, device="cuda")
        data[20] = True
        expected = torch.ones(48, dtype=torch.bool, device="cuda")
    else:
        data = torch.ones(70, dtype=torch.bool, device="cuda")
        data[20] = False
        expected = torch.zeros(48, dtype=torch.bool, device="cuda")
    out = compiled(data)
    torch.testing.assert_close(out, expected)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cuda_divergent_chunked_scan_positions(op):
    # 2-D region of 5 x 23 = 115 elements: 8 chunks of 16 with a 3-element tail,
    # and chunks that straddle rows. Every decisive position must be found.
    rows, cols = 5, 23

    @T.prim_func
    def kernel(A: T.Tensor((8, cols), "int32"), Out: T.Tensor((128,), "bool")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((8, cols), "int32")
            T.copy(A, shared)
            Out[tx] = False
            if tx % 2 == 0:
                Out[tx] = _logical_op(op, shared[2 : 2 + rows, :])

    compiled = tilelang.compile(kernel, out_idx=-1, target="cuda")
    assert "tl::AllReduce<" not in compiled.get_kernel_source()
    even = torch.arange(128, device="cuda") % 2 == 0
    base, decisive = (0, 7) if op == "any_of" else (7, 0)
    # Values outside the queried rows are decisive too, so leaks are caught.
    data = torch.full((8, cols), decisive, dtype=torch.int32, device="cuda")
    data[2 : 2 + rows] = base
    expected_none = op == "all_of"
    assert torch.equal(compiled(data), even & expected_none)
    for pos in [0, 15, 16, 22, 23, 47, 111, 112, 114]:
        d = data.clone()
        d[2 + pos // cols, pos % cols] = decisive
        assert torch.equal(compiled(d), even & (not expected_none)), pos


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("row", [0, 7, 15])
def test_cuda_swizzled_shared_row_query(op, row):
    @T.prim_func
    def kernel(A: T.Tensor((16, 64), "float16"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({shared: make_swizzled_layout(shared)})
            T.copy(A, shared)
            Out[0] = _logical_op(op, shared[row : row + 1, :])

    compiled = tilelang.compile(kernel, out_idx=-1, target="cuda")
    if op == "any_of":
        # Set every other row to 1 and queried row to 0 so cross-row leaks fail.
        data = torch.ones((16, 64), dtype=torch.float16, device="cuda")
        data[row] = 0
        assert compiled(data).item() is False
        data[row, 37] = 1
        assert compiled(data).item() is True
    else:
        data = torch.zeros((16, 64), dtype=torch.float16, device="cuda")
        data[row] = 1
        assert compiled(data).item() is True
        data[row, 37] = 0
        assert compiled(data).item() is False


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cuda_fragment_query_and_truth_conversion(op):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "int32"), Out: T.Tensor((1,), "bool")):
        with T.Kernel(1, threads=128):
            frag = T.alloc_fragment((128,), "int32")
            out_frag = T.alloc_fragment((1,), "bool")
            T.copy(A, frag)
            out_frag[0] = _logical_op(op, frag)
            T.copy(out_frag, Out)

    compiled = tilelang.compile(kernel, out_idx=-1, target="cuda")
    # Mix of 1 and 2: bitwise AND would be 0, logical all_of must be True.
    data = torch.tensor([1 if i % 2 == 0 else 2 for i in range(128)], dtype=torch.int32, device="cuda")
    assert compiled(data).item() is True
    data[95] = 0
    assert compiled(data).item() is (op == "any_of")
    data.zero_()
    assert compiled(data).item() is False


@tilelang.testing.requires_cuda
def test_cuda_while_fragment_query_reevaluates():
    @T.prim_func
    def kernel(A: T.Tensor((128,), "int32"), Count: T.Tensor((1,), "int32")):
        with T.Kernel(1, threads=128):
            frag = T.alloc_fragment((128,), "int32")
            T.copy(A, frag)
            iters = T.alloc_local((1,), "int32")
            iters[0] = 0
            with T.While(T.any_of(frag) and iters[0] < 3):
                T.clear(frag)
                iters[0] = iters[0] + 1
            Count[0] = iters[0]

    compiled = tilelang.compile(kernel, out_idx=-1, target="cuda")
    data = torch.zeros(128, dtype=torch.int32, device="cuda")
    assert compiled(data).item() == 0
    data[77] = 5
    assert compiled(data).item() == 1
