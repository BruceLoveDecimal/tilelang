"""K5：RoPE + KV cache 写入（SPEC §9.1）。

基线没有 RoPE kernel，这个是自写的。两件事合成一个 kernel：

1. 对 Q 与 K 施加旋转位置编码（half-rotate / NeoX 形式，与 HF 的 Qwen2 一致）：
   前后半各自与 cos/sin 组合，等价于把 (x[d], x[d+D/2]) 当作复数旋转。
2. 顺手把旋转后的 K 与原样的 V 写进 KV cache 的第 `pos` 个位置。

合并的理由是 K 在这里已经在寄存器里了——分成两个 kernel 就要多一次全局往返，而
decode 阶段每步只有几百 KB 的活，纯粹是访存与 launch 开销说了算。

索引技巧：不写 `if d < D/2` 的分支，而是把「取哪一个元素」与「乘什么符号」都做成
`T.if_then_else`。这样两半走同一条指令路径，也不会产生越界的下标。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402
import mtl.lang as T          # noqa: E402

CONFIGS = {a: [dict(threads=256), dict(threads=128), dict(threads=512)]
           for a in ("sm_89", "sm_90", "sm_120")}


@mtl.jit(out_idx=[7], configs=CONFIGS)
def rope_and_append(B, S, S_max, Hq, Hkv, D, threads=256, dtype="bfloat16"):
    half = D // 2

    @T.prim_func
    def main(Q: T.Tensor((B, S, Hq, D), dtype),
             K: T.Tensor((B, S, Hkv, D), dtype),
             V: T.Tensor((B, S, Hkv, D), dtype),
             cos: T.Tensor((S_max, D), "float32"),
             sin: T.Tensor((S_max, D), "float32"),
             K_cache: T.Tensor((B, S_max, Hkv, D), dtype),
             V_cache: T.Tensor((B, S_max, Hkv, D), dtype),
             Q_out: T.Tensor((B, S, Hq, D), dtype)):
        with T.Kernel(S, B, threads=threads) as (bs, bb):
            for h, d in T.Parallel(Hq, D):
                sd = T.if_then_else(d < half, d + half, d - half)
                sg = T.if_then_else(d < half, -1.0, 1.0)
                Q_out[bb, bs, h, d] = (Q[bb, bs, h, d] * cos[bs, d]
                                       + Q[bb, bs, h, sd] * sg * sin[bs, d])
            for h, d in T.Parallel(Hkv, D):
                sd = T.if_then_else(d < half, d + half, d - half)
                sg = T.if_then_else(d < half, -1.0, 1.0)
                K_cache[bb, bs, h, d] = (K[bb, bs, h, d] * cos[bs, d]
                                         + K[bb, bs, h, sd] * sg * sin[bs, d])
                V_cache[bb, bs, h, d] = V[bb, bs, h, d]

    return main


@mtl.jit(out_idx=[8], configs=CONFIGS)
def rope_decode(B, S_max, Hq, Hkv, D, threads=256, dtype="bfloat16"):
    """decode 形态：每个 batch 只有一个 token，写入位置由 `pos` 运行时给出。

    与 prefill 版的唯一区别是位置来自 `pos[b]` 而不是块号——SPEC §3.4 允许运行时
    标量出现在索引算术里，正是为这种场景。
    """
    half = D // 2

    @T.prim_func
    def main(Q: T.Tensor((B, Hq, D), dtype),
             K: T.Tensor((B, Hkv, D), dtype),
             V: T.Tensor((B, Hkv, D), dtype),
             cos: T.Tensor((S_max, D), "float32"),
             sin: T.Tensor((S_max, D), "float32"),
             pos: T.Tensor((B,), "int32"),
             K_cache: T.Tensor((B, S_max, Hkv, D), dtype),
             V_cache: T.Tensor((B, S_max, Hkv, D), dtype),
             Q_out: T.Tensor((B, Hq, D), dtype)):
        with T.Kernel(B, threads=threads) as (bb,):
            for h, d in T.Parallel(Hq, D):
                sd = T.if_then_else(d < half, d + half, d - half)
                sg = T.if_then_else(d < half, -1.0, 1.0)
                Q_out[bb, h, d] = (Q[bb, h, d] * cos[pos[bb], d]
                                   + Q[bb, h, sd] * sg * sin[pos[bb], d])
            for h, d in T.Parallel(Hkv, D):
                sd = T.if_then_else(d < half, d + half, d - half)
                sg = T.if_then_else(d < half, -1.0, 1.0)
                K_cache[bb, pos[bb], h, d] = (K[bb, h, d] * cos[pos[bb], d]
                                              + K[bb, h, sd] * sg * sin[pos[bb], d])
                V_cache[bb, pos[bb], h, d] = V[bb, h, d]

    return main


@mtl.jit(out_idx=[6], configs=CONFIGS)
def rope_decode_qkv(B, S_max, Hq, Hkv, D, threads=256, dtype="bfloat16"):
    """decode 形态，直接吃**融合的 QKV 缓冲**。

    q/k/v 三个投影本可以合成一次 GEMM——SPEC §10.2 M1-6 列的形状「qkv 2048×1536」
    就是融合后的形态。但融合之后 q/k/v 是同一个 (B, 2048) 张量的切片，B>1 时不
    连续，没法当独立张量传给 kernel。与其为此再拷一次，不如让 rope 自己按编译期
    偏移去读——反正它本来就是逐元素访问。

    顺带把三次 launch 省成一次：decode 每步要发几百次 kernel，这类省法是实打实的。
    """
    half = D // 2
    QD, KD = Hq * D, Hkv * D

    @T.prim_func
    def main(QKV: T.Tensor((B, QD + 2 * KD), dtype),
             cos: T.Tensor((S_max, D), "float32"),
             sin: T.Tensor((S_max, D), "float32"),
             pos: T.Tensor((B,), "int32"),
             K_cache: T.Tensor((B, S_max, Hkv, D), dtype),
             V_cache: T.Tensor((B, S_max, Hkv, D), dtype),
             Q_out: T.Tensor((B, Hq, D), dtype)):
        with T.Kernel(B, threads=threads) as (bb,):
            for h, d in T.Parallel(Hq, D):
                sd = T.if_then_else(d < half, d + half, d - half)
                sg = T.if_then_else(d < half, -1.0, 1.0)
                Q_out[bb, h, d] = (QKV[bb, h * D + d] * cos[pos[bb], d]
                                   + QKV[bb, h * D + sd] * sg * sin[pos[bb], d])
            for h, d in T.Parallel(Hkv, D):
                sd = T.if_then_else(d < half, d + half, d - half)
                sg = T.if_then_else(d < half, -1.0, 1.0)
                K_cache[bb, pos[bb], h, d] = (
                    QKV[bb, QD + h * D + d] * cos[pos[bb], d]
                    + QKV[bb, QD + h * D + sd] * sg * sin[pos[bb], d])
                V_cache[bb, pos[bb], h, d] = QKV[bb, QD + KD + h * D + d]

    return main
