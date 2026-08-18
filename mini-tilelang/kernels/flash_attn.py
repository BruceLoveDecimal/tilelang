"""K2：FA-2 prefill（causal, GQA）——SPEC §9.1。

online softmax 全程留在寄存器里，靠的是两条结构性事实：

1. `policy=FullRow` 让 warp 只沿 M 切分，于是每一行的 kv 轴完整落在**单个 warp**
   内——softmax 的归约只需 warp shuffle，不需要 shared 中转，也不需要跨 warp 同步。
2. 第一个 gemm 的累加器 C 布局与第二个 gemm 的 A 操作数布局在寄存器级逐一对应：
   C 的相邻两个 n-tile（各 8 列）正好拼成 A 的一个 k16 分片。所以 P 从 QKᵀ 的结果
   变成 PV 的输入，只是一次寄存器内的打包，零搬运（见 lower_ops._pack_a_from_fragment）。

数值路径按 SPEC §3.2 走 exp2：把 1/√D 预乘 log2(e) 折进 scale，softmax 里就只剩
`exp2(x*scale - m*scale)`，与 TileLang/flash-attn 一致。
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


def _cfg(bm, bn, st, th):
    return dict(block_M=bm, block_N=bn, num_stages=st, threads=th)


_PREFILL = [
    _cfg(64, 64, 2, 128), _cfg(128, 64, 2, 128), _cfg(64, 128, 2, 128),
    _cfg(128, 128, 2, 256), _cfg(64, 64, 3, 128), _cfg(128, 64, 3, 256),
    _cfg(64, 32, 2, 128),
]
CONFIGS = {"sm_89": _PREFILL, "sm_120": _PREFILL,
           "sm_90": [_cfg(128, 128, 3, 256), _cfg(128, 64, 4, 256)] + _PREFILL}


@mtl.jit(out_idx=[3], configs=CONFIGS)
def fa2_prefill(B, S, Hq, Hkv, D, causal=True, block_M=64, block_N=64,
                num_stages=2, threads=128, dtype="bfloat16"):
    G = Hq // Hkv                       # GQA 组大小；头轴按 by // G 索引 KV
    scale = (D ** -0.5) * LOG2E
    n_blocks_full = (S + block_N - 1) // block_N

    @T.prim_func
    def main(Q: T.Tensor((B, S, Hq, D), dtype),
             K: T.Tensor((B, S, Hkv, D), dtype),
             V: T.Tensor((B, S, Hkv, D), dtype),
             O: T.Tensor((B, S, Hq, D), dtype)):
        with T.Kernel(T.ceildiv(S, block_M), Hq, B, threads=threads) as (bx, by, bz):
            Q_s = T.alloc_shared((block_M, D), dtype)
            K_s = T.alloc_shared((block_N, D), dtype)
            V_s = T.alloc_shared((block_N, D), dtype)
            acc_s = T.alloc_fragment((block_M, block_N), "float32")
            acc_o = T.alloc_fragment((block_M, D), "float32")
            m_i = T.alloc_fragment((block_M,), "float32")
            m_prev = T.alloc_fragment((block_M,), "float32")
            l_i = T.alloc_fragment((block_M,), "float32")
            l_new = T.alloc_fragment((block_M,), "float32")
            rescale = T.alloc_fragment((block_M,), "float32")

            T.copy(Q[bz, bx * block_M: bx * block_M + block_M, by, 0: D], Q_s)
            T.fill(m_i, -T.infinity("float32"))
            T.clear(l_i)
            T.clear(acc_o)

            # causal 时 k 只需扫到当前 query block 的末尾——上界依赖 blockIdx，
            # 属 SPEC §3.4 允许运行时标量出现的「循环上界」一处。
            if causal:
                n_blocks = T.ceildiv(T.min(S, bx * block_M + block_M), block_N)
            else:
                n_blocks = n_blocks_full

            for k in T.Pipelined(n_blocks, num_stages=num_stages):
                T.copy(K[bz, k * block_N: k * block_N + block_N, by // G, 0: D], K_s)
                T.copy(V[bz, k * block_N: k * block_N + block_N, by // G, 0: D], V_s)

                T.clear(acc_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True,
                       policy=T.GemmWarpPolicy.FullRow)

                if causal:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(
                            bx * block_M + i >= k * block_N + j,
                            acc_s[i, j], -T.infinity("float32"))
                else:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(
                            k * block_N + j < S, acc_s[i, j],
                            -T.infinity("float32"))

                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, 1, clear=False)
                for i in T.Parallel(block_M):
                    rescale[i] = T.exp2(m_prev[i] * scale - m_i[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - m_i[i] * scale)
                for i, j in T.Parallel(block_M, D):
                    acc_o[i, j] = acc_o[i, j] * rescale[i]
                T.reduce_sum(acc_s, l_new, 1, clear=True)
                for i in T.Parallel(block_M):
                    l_i[i] = l_i[i] * rescale[i] + l_new[i]

                T.gemm(acc_s, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] = acc_o[i, j] / l_i[i]
            T.copy(acc_o, O[bz, bx * block_M: bx * block_M + block_M, by, 0: D])

    return main
