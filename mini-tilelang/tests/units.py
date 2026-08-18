"""M1-3 / M1-4 的单元测试 kernel 与不变量断言（SPEC §10.2）。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402
import mtl.lang as T          # noqa: E402


# ---------------------------------------------------------------------------
# M1-3：copy 各方向往返恒等 G→S→F→S→G
# ---------------------------------------------------------------------------
@mtl.jit(out_idx=[1])
def roundtrip(M, N, block_M=64, block_N=64, threads=128, dtype="float32"):
    @T.prim_func
    def main(X: T.Tensor((M, N), dtype), Y: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            S1 = T.alloc_shared((block_M, block_N), dtype)
            F1 = T.alloc_fragment((block_M, block_N), dtype)
            S2 = T.alloc_shared((block_M, block_N), dtype)
            T.copy(X[by * block_M, bx * block_N], S1)      # G→S
            T.copy(S1, F1)                                  # S→F
            T.copy(F1, S2)                                  # F→S
            T.copy(S2, Y[by * block_M, bx * block_N])       # S→G
    return main


@mtl.jit(out_idx=[1])
def fill_clear(M, N, block_M=64, block_N=64, threads=128, value=3.5):
    @T.prim_func
    def main(X: T.Tensor((M, N), "float32"), Y: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            F = T.alloc_fragment((block_M, block_N), "float32")
            S = T.alloc_shared((block_M, block_N), "float32")
            T.clear(F)
            for i, j in T.Parallel(block_M, block_N):
                F[i, j] = F[i, j] + value
            T.copy(F, S)
            T.copy(S, Y[by * block_M, bx * block_N])
    return main


@mtl.jit(out_idx=[2])
def parallel_elemwise(M, N, block_M=64, block_N=64, threads=128):
    """逐元素：Y = X*2 + Z 的 fragment 驱动形态。"""
    @T.prim_func
    def main(X: T.Tensor((M, N), "float32"), Z: T.Tensor((M, N), "float32"),
             Y: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            Xs = T.alloc_shared((block_M, block_N), "float32")
            Zs = T.alloc_shared((block_M, block_N), "float32")
            Ys = T.alloc_shared((block_M, block_N), "float32")
            T.copy(X[by * block_M, bx * block_N], Xs)
            T.copy(Z[by * block_M, bx * block_N], Zs)
            for i, j in T.Parallel(block_M, block_N):
                Ys[i, j] = Xs[i, j] * 2.0 + Zs[i, j]
            T.copy(Ys, Y[by * block_M, bx * block_N])
    return main


@mtl.jit(out_idx=[1])
def compile_time_if(M, N, mode="double", block_M=64, block_N=64, threads=128):
    """编译期 if 消解：`mode` 是闭包常量，两个分支只有一个进入 IR。"""
    @T.prim_func
    def main(X: T.Tensor((M, N), "float32"), Y: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            Xs = T.alloc_shared((block_M, block_N), "float32")
            Ys = T.alloc_shared((block_M, block_N), "float32")
            T.copy(X[by * block_M, bx * block_N], Xs)
            if mode == "double":
                for i, j in T.Parallel(block_M, block_N):
                    Ys[i, j] = Xs[i, j] * 2.0
            else:
                for i, j in T.Parallel(block_M, block_N):
                    Ys[i, j] = Xs[i, j] * -1.0
            T.copy(Ys, Y[by * block_M, bx * block_N])
    return main
