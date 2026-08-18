"""G4 语料：TileLang 官方 `examples/gemm/example_gemm.py` 的**机械修改**版。

SPEC §1.1 G4 要求「改 import、eager 风格改 lazy 风格」后能在 mini 上编译运行。
逐条列出改动，便于核对「机械」二字：

1. `import tilelang` / `import tilelang.language as T` → `import mtl` / `import mtl.lang as T`
2. `@tilelang.jit(out_idx=[-1])` → `@mtl.jit(out_idx=[2])`（mini 不支持负下标）
3. eager 风格的 `T.const` / `T.empty` → lazy 风格：显式声明第三个参数为输出
4. dtype 字面量 `"float16"` 保留

kernel 主体（with T.Kernel / alloc_shared / alloc_fragment / clear / Pipelined /
copy / gemm / copy）**逐字未动**——这正是 G4 想验证的东西。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402  (原文 import tilelang)
import mtl.lang as T          # noqa: E402  (原文 import tilelang.language as T)


@mtl.jit(out_idx=[2])         # 原文 @tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M, block_N, block_K, dtype="float16", accum_dtype="float"):

    @T.prim_func
    def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


if __name__ == "__main__":
    import torch
    kernel = matmul(1024, 1024, 1024, 128, 128, 32)
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    c = kernel(a, b)
    ref = a.float() @ b.float()
    print("cos", torch.nn.functional.cosine_similarity(
        c.float().flatten(), ref.flatten(), dim=0).item())
