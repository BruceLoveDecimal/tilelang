"""K6 silu_mul 与 K7 add_residual（SPEC §9.1）。

silu 的 sigmoid 走 exp2 而不是 exp：SPEC §3.2 规定数值路径统一用 exp2/log2，
`sigmoid(x) = 1 / (1 + exp2(-x·log2 e))`。这样整个项目只依赖 `ex2.approx.ftz.f32`
一条超越函数指令，跨架构行为一致，也不必再引入 `exp` 的模板包装。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402
import mtl.lang as T          # noqa: E402

LOG2E = 1.4426950408889634
CONFIGS = {a: [dict(block_M=8, block_N=512, threads=256),
               dict(block_M=16, block_N=256, threads=256),
               dict(block_M=4, block_N=512, threads=128),
               dict(block_M=8, block_N=1024, threads=512)]
           for a in ("sm_89", "sm_90", "sm_120")}


@mtl.jit(out_idx=[1], configs=CONFIGS)
def silu_mul(M, I, block_M=8, block_N=512, threads=256, dtype="bfloat16"):
    """输入是 gate_up 融合 GEMM 的输出 (M, 2I)：前 I 列是 gate，后 I 列是 up。"""
    @T.prim_func
    def main(GU: T.Tensor((M, 2 * I), dtype), Y: T.Tensor((M, I), dtype)):
        with T.Kernel(T.ceildiv(I, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            g_s = T.alloc_shared((block_M, block_N), dtype)
            u_s = T.alloc_shared((block_M, block_N), dtype)
            o_s = T.alloc_shared((block_M, block_N), dtype)
            T.copy(GU[by * block_M, bx * block_N], g_s)
            T.copy(GU[by * block_M, I + bx * block_N], u_s)
            for i, j in T.Parallel(block_M, block_N):
                o_s[i, j] = (g_s[i, j] / (1.0 + T.exp2(-g_s[i, j] * LOG2E))
                             * u_s[i, j])
            T.copy(o_s, Y[by * block_M, bx * block_N])

    return main


@mtl.jit(out_idx=[2], configs=CONFIGS)
def add_residual(M, N, block_M=8, block_N=512, threads=256, dtype="bfloat16"):
    @T.prim_func
    def main(X: T.Tensor((M, N), dtype), R: T.Tensor((M, N), dtype),
             Y: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            x_s = T.alloc_shared((block_M, block_N), dtype)
            r_s = T.alloc_shared((block_M, block_N), dtype)
            o_s = T.alloc_shared((block_M, block_N), dtype)
            T.copy(X[by * block_M, bx * block_N], x_s)
            T.copy(R[by * block_M, bx * block_N], r_s)
            for i, j in T.Parallel(block_M, block_N):
                o_s[i, j] = x_s[i, j] + r_s[i, j]
            T.copy(o_s, Y[by * block_M, bx * block_N])

    return main
