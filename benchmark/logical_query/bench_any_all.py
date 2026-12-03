"""Benchmark T.any_of / T.all_of lowering: warp-vote ReduceOp vs. legacy scan.

The legacy baseline is the two-argument ``tl.any_of(access_ptr, elems)`` /
``tl.all_of(...)`` call, which still lowers to ``tl::Any`` / ``tl::All``
exactly as on ``main`` (``LowerLogicalQuery`` leaves two-argument calls
alone). Both variants are therefore compiled by the same build, on the same
kernel source, and timed with the same harness.

Timings are kernel-only (``do_bench(backend="cupti")``, median), so launch
overhead does not set a floor. Each micro kernel issues ``REPS`` queries per
block; the per-query cost is ``(t(REPS) - t(0)) / REPS``. The row a query reads
is ``(r * stride) % ROWS`` with ``stride`` a runtime kernel argument, so the
compiler cannot prove two queries read the same row and fold them, while the
region stays block-uniform.

Usage::

    python benchmark/logical_query/bench_any_all.py --out results.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics

import torch

import tilelang
import tilelang.language as T
from tilelang.profiler import do_bench
from tvm import tirx

ROWS = 8
STRIDE = 3  # odd, so the queries cycle through all ROWS rows
# Blocks share GROUPS distinct data slices (block bx reads slice bx % GROUPS).
# The slices stay L2-resident, so staging them is cheap and does not hide the
# query cost behind DRAM traffic in the t(REPS) - t(0) difference.
GROUPS = 16


def legacy_query(op: str, buf, row, elems: int):
    """Emit main's lowering: tl::Any/tl::All over a flat pointer."""
    load = tirx.BufferLoad(buf, [row, 0])
    return T.call_intrin("bool", tirx.op.Op.get(f"tl.{op}"), T.access_ptr(load, "r", extent=elems), elems)


def new_query(op: str, region):
    return T.any_of(region) if op == "any_of" else T.all_of(region)


def query(impl: str, op: str, buf, row, elems: int):
    if impl == "legacy":
        return legacy_query(op, buf, row, elems)
    return new_query(op, buf[row, 0:elems])


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def micro_kernel(impl, op, blocks, threads, elems, reps, divergent=False):
    """Every block stages ROWS x elems int32 (slice bx % GROUPS) into shared memory and issues
    ``reps`` queries over its rows. ``divergent`` puts the query under a
    lane-dependent condition (half the threads), which forces the fallback."""

    @T.prim_func
    def uniform(A: T.Tensor((GROUPS, ROWS, elems), "int32"), stride: T.int32, Out: T.Tensor((blocks, threads), "int32")):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((ROWS, elems), "int32")
            cnt = T.alloc_var("int32")
            T.copy(A[bx % GROUPS, 0:ROWS, 0:elems], shared)
            cnt = 0
            for r in T.serial(reps):
                if query(impl, op, shared, (r * stride) % ROWS, elems):
                    cnt = cnt + 1
            Out[bx, tx] = cnt

    @T.prim_func
    def divergent_lanes(A: T.Tensor((GROUPS, ROWS, elems), "int32"), stride: T.int32, Out: T.Tensor((blocks, threads), "int32")):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding(0)
            shared = T.alloc_shared((ROWS, elems), "int32")
            cnt = T.alloc_var("int32")
            T.copy(A[bx % GROUPS, 0:ROWS, 0:elems], shared)
            cnt = 0
            for r in T.serial(reps):
                if tx % 2 == 0:
                    if query(impl, op, shared, (r * stride) % ROWS, elems):
                        cnt = cnt + 1
            Out[bx, tx] = cnt

    return divergent_lanes if divergent else uniform


def blocksparse_kernel(impl, op, M, N, K, condition_dim, block_M=128, block_N=128, block_K=32, threads=128):
    mask_shape = (M // block_M, N // block_N, K // block_K, condition_dim)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        BlockMask: T.Tensor(mask_shape, "bool"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), "float16")
            B_shared = T.alloc_shared((block_K, block_N), "float16")
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            mask_shared = T.alloc_shared((1, condition_dim), "bool")
            C_shared = T.alloc_shared((block_M, block_N), "float16")
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                for i in T.serial(condition_dim):
                    mask_shared[0, i] = BlockMask[by, bx, k, i]
                if query(impl, op, mask_shared, 0, condition_dim):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])

    return main


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def micro_data(op, blocks, elems, pattern, gen):
    """``pattern`` is the position of the decisive element (the first nonzero
    for any_of, the first zero for all_of): first / mid / last / none (full
    scan, no decisive element) / random."""
    base = 0 if op == "any_of" else 1
    a = torch.full((blocks, ROWS, elems), base, dtype=torch.int32)
    if pattern == "none":
        return a.cuda()
    if pattern == "random":
        pos = torch.randint(0, elems, (blocks, ROWS), generator=gen)
    else:
        p = {"first": 0, "mid": elems // 2, "last": elems - 1}[pattern]
        pos = torch.full((blocks, ROWS), p, dtype=torch.long)
    a.scatter_(2, pos.unsqueeze(-1), 1 - base)
    return a.cuda()


def blocksparse_mask(op, shape, pattern, sparsity, gen):
    """Each (i, j, k) block is active with probability 1 - sparsity. For
    any_of an active block has one True at the decisive position; for all_of
    an inactive block has one False there. Rows with no decisive element are
    fully scanned by the legacy path."""
    *outer, cdim = shape
    active = torch.rand(outer, generator=gen) >= sparsity
    if pattern == "random":
        pos = torch.randint(0, cdim, outer, generator=gen)
    else:
        pos = torch.full(outer, {"first": 0, "mid": cdim // 2, "last": cdim - 1}[pattern], dtype=torch.long)
    onehot = torch.zeros(shape, dtype=torch.bool)
    onehot.scatter_(-1, pos.unsqueeze(-1), True)
    if op == "any_of":
        mask = onehot & active.unsqueeze(-1)
    else:
        mask = ~(onehot & ~active.unsqueeze(-1))
    return mask.cuda(), active


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------


def bench(fn, backend):
    return do_bench(fn, warmup=25, rep=200, backend=backend, return_mode="median")


def expected_micro(op, a, reps, stride):
    hit = (a != 0).any(-1) if op == "any_of" else (a != 0).all(-1)  # (blocks, ROWS)
    rows = (torch.arange(reps) * stride) % ROWS
    return hit[:, rows].sum(-1).int()


def run_micro(args, backend, results):
    gen = torch.Generator().manual_seed(0)
    configs = list(itertools.product(["any_of", "all_of"], args.threads, args.elems))
    for op, threads, elems in configs:
        for divergent in ([False, True] if args.divergent else [False]):
            kernels = {}
            for impl in ("legacy", "new"):
                kernels[impl] = {
                    reps: tilelang.compile(micro_kernel(impl, op, args.blocks, threads, elems, reps, divergent), out_idx=-1)
                    for reps in (0, args.reps)
                }
            src = kernels["new"][args.reps].get_kernel_source()
            path = "vote" if ("tl::AnyOp" in src or "tl::AllOp" in src) else "serial-scan"
            for pattern in args.patterns:
                a = micro_data(op, GROUPS, elems, pattern, gen)
                row = {"bench": "micro", "op": op, "threads": threads, "elems": elems, "divergent": divergent,
                       "pattern": pattern, "new_path": path}
                ref = expected_micro(op, a.cpu(), args.reps, STRIDE)[torch.arange(args.blocks) % GROUPS]
                for impl in ("legacy", "new"):
                    out = kernels[impl][args.reps](a, STRIDE)
                    got = out[:, 0]  # lane 0 issues the queries in both variants
                    assert torch.equal(got.cpu(), ref), f"{impl} {op} T={threads} E={elems} {pattern} mismatch"
                    t0 = bench(lambda k=kernels[impl][0]: k(a, STRIDE), backend)
                    t1 = bench(lambda k=kernels[impl][args.reps]: k(a, STRIDE), backend)
                    row[f"{impl}_us"] = t1 * 1e3
                    row[f"{impl}_base_us"] = t0 * 1e3
                    row[f"{impl}_ns_per_query"] = max(t1 - t0, 0.0) * 1e6 / args.reps
                row["speedup"] = row["legacy_us"] / row["new_us"]
                row["query_speedup"] = (row["legacy_ns_per_query"] / row["new_ns_per_query"]
                                        if row["new_ns_per_query"] > 0 else float("nan"))
                print(json.dumps(row), flush=True)
                results.append(row)


def run_blocksparse(args, backend, results):
    gen = torch.Generator().manual_seed(1)
    M = N = K = args.bs_size
    cdim = 128
    block_M, block_N, block_K = 128, 128, 32
    shape = (M // block_M, N // block_N, K // block_K, cdim)
    a = torch.randn(M, K, dtype=torch.float16, device="cuda")
    b = torch.randn(K, N, dtype=torch.float16, device="cuda")
    for op in ("any_of", "all_of"):
        kernels = {impl: tilelang.compile(blocksparse_kernel(impl, op, M, N, K, cdim), out_idx=-1)
                   for impl in ("legacy", "new")}
        for sparsity, pattern in itertools.product(args.sparsity, args.patterns):
            if pattern == "none":
                continue
            mask, active = blocksparse_mask(op, shape, pattern, sparsity, gen)
            row = {"bench": "blocksparse", "op": op, "size": M, "sparsity": sparsity, "pattern": pattern}
            outs = {}
            for impl, k in kernels.items():
                outs[impl] = k(a, b, mask)
                row[f"{impl}_us"] = bench(lambda k=k: k(a, b, mask), backend) * 1e3
            torch.testing.assert_close(outs["legacy"], outs["new"], rtol=0, atol=0)
            row["speedup"] = row["legacy_us"] / row["new_us"]
            print(json.dumps(row), flush=True)
            results.append(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, default=2048)
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--threads", type=int, nargs="+", default=[32, 128, 256])
    p.add_argument("--elems", type=int, nargs="+", default=[128, 512, 1024])
    p.add_argument("--patterns", nargs="+", default=["first", "mid", "last", "none", "random"])
    p.add_argument("--sparsity", type=float, nargs="+", default=[0.5, 0.9])
    p.add_argument("--bs-size", type=int, default=4096)
    p.add_argument("--no-divergent", dest="divergent", action="store_false")
    p.add_argument("--only", choices=["micro", "blocksparse"], default=None)
    p.add_argument("--backend", default="cupti")
    p.add_argument("--out", default="bench_any_all.json")
    args = p.parse_args()

    backend = args.backend
    try:
        bench(lambda: torch.empty(1, device="cuda"), backend)
    except Exception as e:  # noqa: BLE001
        print(f"backend {backend} unavailable ({e}); falling back to event")
        backend = "event"

    results = []
    if args.only in (None, "micro"):
        run_micro(args, backend, results)
    if args.only in (None, "blocksparse"):
        run_blocksparse(args, backend, results)
    meta = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "timer": backend,
            "cuda": torch.version.cuda}
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1)
    if results:
        print("geomean speedup:", statistics.geometric_mean([r["speedup"] for r in results]))


if __name__ == "__main__":
    main()
