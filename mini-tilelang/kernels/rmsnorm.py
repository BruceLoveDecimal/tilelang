"""K4：RMSNorm（含 weight 与可选的 fused residual）——SPEC §9.1。

基线的 `examples/norm/rms_norm.py` 是 fp32、无 weight 的玩具版，SPEC 注明「需增强」。
这里补上 bf16 与 weight，并把 residual 加法融进来（Qwen 的每个 block 都是
`x = x + attn(norm(x))` 的形态，融合能省一趟全局读写）。

归约用 `T.reduce_sum` 作用在 `T.Parallel` 累加出的普通寄存器 tile 上——不是 mma
累加器。Pass 2 为此走 `reduced_layout` 从 src 的分布推 dst，与 attention 那条
（src 是 mma 累加器）共用同一套推导。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402
import mtl.lang as T          # noqa: E402


def _cfg(bm, bk, th):
    return dict(block_M=bm, block_K=bk, threads=th)


_NORM = [_cfg(8, 512, 256), _cfg(8, 1536, 256), _cfg(4, 512, 128),
         _cfg(16, 512, 512), _cfg(8, 256, 256), _cfg(4, 1536, 128)]
CONFIGS = {a: _NORM for a in ("sm_89", "sm_90", "sm_120")}


@mtl.jit(out_idx=[2], configs=CONFIGS)
def rmsnorm(M, N, block_M=8, block_K=512, threads=256, eps=1e-6,
            dtype="bfloat16"):
    @T.prim_func
    def main(X: T.Tensor((M, N), dtype),
             W: T.Tensor((N,), dtype),
             Y: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx,):
            X_s = T.alloc_shared((block_M, block_K), dtype)
            W_s = T.alloc_shared((1, block_K), dtype)
            acc = T.alloc_fragment((block_M, block_K), "float32")
            inv = T.alloc_fragment((block_M,), "float32")

            T.clear(acc)
            for k in T.serial(T.ceildiv(N, block_K)):
                T.copy(X[bx * block_M, k * block_K], X_s)
                for i, j in T.Parallel(block_M, block_K):
                    # 越界列在 copy 时已补 0，平方后仍是 0，不污染平方和
                    acc[i, j] = acc[i, j] + X_s[i, j] * X_s[i, j]
            T.reduce_sum(acc, inv, 1)
            for i in T.Parallel(block_M):
                inv[i] = T.rsqrt(inv[i] / N + eps)

            for k in T.serial(T.ceildiv(N, block_K)):
                T.copy(X[bx * block_M, k * block_K], X_s)
                T.copy(W[k * block_K], W_s)
                for i, j in T.Parallel(block_M, block_K):
                    acc[i, j] = X_s[i, j] * inv[i] * W_s[0, j]
                T.copy(acc, X_s)
                T.copy(X_s, Y[bx * block_M, k * block_K])

    return main


@mtl.jit(out_idx=[3, 4], configs={a: [dict(block_M=8, threads=256),
                                     dict(block_M=4, threads=128),
                                     dict(block_M=16, threads=512)]
                                 for a in ("sm_89", "sm_90", "sm_120")})
def rmsnorm_residual(M, N, block_M=8, threads=256, eps=1e-6, dtype="bfloat16"):
    """融合形态：`h = x + r`，再对 h 做 norm。返回 (h, norm(h))。

    h 本身要留给下一个 residual 分支，所以两个都得输出——融合省下的是「把 x 与 r
    再读一遍」，而不是省一次写。

    整行一次装下（block_K = N），因此只扫一趟：平方和与归一化复用同一份寄存器里的
    h。Qwen 的 N=1536，8 行 × 1536 列的 fp32 tile 在 256 线程下是每线程 48 个寄存器，
    放得下；N 更大时应改回 rmsnorm 那种分块两趟的形态。
    """
    @T.prim_func
    def main(X: T.Tensor((M, N), dtype),
             R: T.Tensor((M, N), dtype),
             W: T.Tensor((N,), dtype),
             H: T.Tensor((M, N), dtype),
             Y: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx,):
            X_s = T.alloc_shared((block_M, N), dtype)
            R_s = T.alloc_shared((block_M, N), dtype)
            W_s = T.alloc_shared((1, N), dtype)
            h = T.alloc_fragment((block_M, N), "float32")
            sq = T.alloc_fragment((block_M, N), "float32")
            inv = T.alloc_fragment((block_M,), "float32")

            T.copy(X[bx * block_M, 0], X_s)
            T.copy(R[bx * block_M, 0], R_s)
            T.copy(W[0], W_s)
            for i, j in T.Parallel(block_M, N):
                h[i, j] = X_s[i, j] + R_s[i, j]
            T.copy(h, X_s)
            T.copy(X_s, H[bx * block_M, 0])

            for i, j in T.Parallel(block_M, N):
                sq[i, j] = h[i, j] * h[i, j]
            T.reduce_sum(sq, inv, 1)
            for i in T.Parallel(block_M):
                inv[i] = T.rsqrt(inv[i] / N + eps)
            for i, j in T.Parallel(block_M, N):
                h[i, j] = h[i, j] * inv[i] * W_s[0, j]
            T.copy(h, X_s)
            T.copy(X_s, Y[bx * block_M, 0])

    return main
