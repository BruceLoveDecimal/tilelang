"""K3：GQA decode（split-KV）——SPEC §9.1。

两个 `T.Kernel` 块，依序 launch（SPEC §3.2 结构原语第二条正是为此存在）：

* **partial**：把 KV 按 `num_split` 切段，每段独立做一遍 online softmax，
  写出未归一的 O 与 log-sum-exp。grid = (split, kv_head, batch)。
* **combine**：按 LSE 加权合并各段。这一步的正确性由 M2-3「split 自洽」门单独
  验证——num_split=1 与 num_split∈{4,16} 的输出必须一致。

decode 的 M 维是「一个 kv head 对应的 query 头数」G = Hq/Hkv（Qwen2.5-1.5B 是
12/2 = 6）。它小于 mma 的 m16，故 tile 取 block_H=16 并对 ≥ G 的行做边界谓词——
多算 10 行的代价远低于为此另开一条非 mma 路径。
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


def _cfg(bn, th, cth=128):
    return dict(block_N=bn, threads=th, combine_threads=cth)


_DEC = [_cfg(64, 128), _cfg(128, 128), _cfg(64, 256), _cfg(32, 128),
        _cfg(128, 256)]
CONFIGS = {"sm_89": _DEC, "sm_120": _DEC, "sm_90": _DEC}


@mtl.jit(out_idx=[4, 5, 6], configs=CONFIGS)
def gqa_decode(B, S_max, Hq, Hkv, D, num_split=4, block_N=64, threads=128,
               combine_threads=128, dtype="bfloat16"):
    G = Hq // Hkv
    # FullRow 要求 block_H 能被 16*warps 整除。G（Qwen2.5-1.5B 是 6）远小于此，
    # 故把 query 头 pad 到 block_H，只有前 G 行有效、其余行的结果直接丢弃。
    # 这正是基线 example_gqa_decode 的做法（block_H=64、valid=kv_group_num）：
    # decode 是带宽瓶颈，多算几行 mma 的代价远低于为此另开一条非 mma 路径。
    block_H = 16 * (threads // 32)
    scale = (D ** -0.5) * LOG2E

    @T.prim_func
    def main(Q: T.Tensor((B, Hq, D), dtype),
             K: T.Tensor((B, S_max, Hkv, D), dtype),
             V: T.Tensor((B, S_max, Hkv, D), dtype),
             cache_seqlens: T.Tensor((B,), "int32"),
             O_partial: T.Tensor((B, num_split, Hq, D), "float32"),
             lse: T.Tensor((B, num_split, Hq), "float32"),
             O: T.Tensor((B, Hq, D), dtype)):

        # ---------------- partial ----------------
        with T.Kernel(num_split, Hkv, B, threads=threads) as (bx, by, bz):
            Q_s = T.alloc_shared((block_H, D), dtype)
            K_s = T.alloc_shared((block_N, D), dtype)
            V_s = T.alloc_shared((block_N, D), dtype)
            acc_s = T.alloc_fragment((block_H, block_N), "float32")
            acc_o = T.alloc_fragment((block_H, D), "float32")
            m_i = T.alloc_fragment((block_H,), "float32")
            m_prev = T.alloc_fragment((block_H,), "float32")
            l_i = T.alloc_fragment((block_H,), "float32")
            l_new = T.alloc_fragment((block_H,), "float32")
            rescale = T.alloc_fragment((block_H,), "float32")

            T.copy(Q[bz, by * G: by * G + block_H, 0: D], Q_s)
            T.fill(m_i, -T.infinity("float32"))
            T.clear(l_i)
            T.clear(acc_o)

            sl = cache_seqlens[bz]
            per = T.ceildiv(sl, num_split)
            kv_start = bx * per
            kv_end = T.min(sl, kv_start + per)
            n_blocks = T.ceildiv(T.max(kv_end - kv_start, 0), block_N)

            for k in T.Pipelined(n_blocks, num_stages=2):
                T.copy(K[bz, kv_start + k * block_N:
                         kv_start + k * block_N + block_N, by, 0: D], K_s)
                T.copy(V[bz, kv_start + k * block_N:
                         kv_start + k * block_N + block_N, by, 0: D], V_s)

                T.clear(acc_s)
                T.gemm(Q_s, K_s, acc_s, transpose_B=True,
                       policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block_H, block_N):
                    acc_s[i, j] = T.if_then_else(
                        kv_start + k * block_N + j < kv_end,
                        acc_s[i, j], -T.infinity("float32"))

                T.copy(m_i, m_prev)
                T.reduce_max(acc_s, m_i, 1, clear=False)
                for i in T.Parallel(block_H):
                    rescale[i] = T.exp2(m_prev[i] * scale - m_i[i] * scale)
                for i, j in T.Parallel(block_H, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - m_i[i] * scale)
                for i, j in T.Parallel(block_H, D):
                    acc_o[i, j] = acc_o[i, j] * rescale[i]
                T.reduce_sum(acc_s, l_new, 1, clear=True)
                for i in T.Parallel(block_H):
                    l_i[i] = l_i[i] * rescale[i] + l_new[i]

                T.gemm(acc_s, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)

            # 空段（kv_end <= kv_start）时 l_i 为 0：LSE 记 -inf，combine 权重为 0
            for i, j in T.Parallel(block_H, D):
                acc_o[i, j] = T.if_then_else(l_i[i] > 0.0,
                                             acc_o[i, j] / l_i[i], 0.0)
            for i in T.Parallel(block_H):
                l_i[i] = T.if_then_else(l_i[i] > 0.0,
                                        T.log2(l_i[i]) + m_i[i] * scale,
                                        -T.infinity("float32"))
            T.copy(acc_o[0: G, 0: D], O_partial[bz, bx, by * G: by * G + G, 0: D])
            T.copy(l_i[0: G], lse[bz, bx, by * G: by * G + G])

        # ---------------- combine ----------------
        with T.Kernel(Hq, B, threads=combine_threads) as (cx, cy):
            for j in T.Parallel(D):
                lse_max = -T.infinity("float32")
                for s in T.serial(num_split):
                    lse_max = T.max(lse_max, lse[cy, s, cx])
                num = 0.0
                den = 0.0
                for s in T.serial(num_split):
                    w = T.exp2(lse[cy, s, cx] - lse_max)
                    num = num + O_partial[cy, s, cx, j] * w
                    den = den + w
                O[cy, cx, j] = num / den

    return main


def pick_num_split(B: int, Hkv: int, S_max: int, block_N: int = 64,
                   sm_count: int = None) -> int:
    """按「填满 SM」反推 split 数。

    decode 的 grid 是 (num_split, Hkv, B)。B=1 的常见情形下 Hkv 只有 2，若 split 也
    只取 4，整个 kernel 就只有 8 个 block——170 个 SM 里 162 个闲着，带宽自然跑不满
    （实测此时只有 FlashInfer 的 51%）。split 数必须随 B 反向调整。

    上界是 S_max/block_N：再切下去每个 split 连一个 KV block 都不满，只是徒增
    combine 的开销。
    """
    if sm_count is None:
        try:
            from mtl.arch import get_arch
            sm_count = get_arch().sm_count
        except Exception:
            sm_count = 128
    target = max(1, (sm_count * 2) // max(1, B * Hkv))
    cap = max(1, S_max // block_N)
    ns = min(target, cap)
    # 取 2 的幂附近的值，减少 config 空间的碎片
    p = 1
    while p * 2 <= ns:
        p *= 2
    return max(1, p)
