"""K1：GEMM（SPEC §9.1）。

bf16 in / fp32 acc / bf16 out，epilogue 支持 bias（Qwen 的 QKV 需要）与 silu-mul。
这是 §3.1 的示例原样可跑的那个 kernel，也是 M1 的主对象。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402
import mtl.lang as T          # noqa: E402


# ---------------------------------------------------------------------------
# 调优 config 表（SPEC §7：按架构分表）
# ---------------------------------------------------------------------------
def _cfg(bm, bn, bk, st, th, epi="smem"):
    return dict(block_M=bm, block_N=bn, block_K=bk, num_stages=st, threads=th,
                epilogue=epi)


_SQUARE = [
    _cfg(128, 128, 64, 3, 256), _cfg(128, 128, 64, 2, 256),
    _cfg(128, 128, 32, 4, 256), _cfg(128, 256, 32, 3, 256),
    _cfg(256, 128, 32, 3, 256), _cfg(128, 128, 32, 3, 128),
    _cfg(64, 128, 64, 3, 128), _cfg(128, 64, 64, 3, 128),
]
# decode 侧的瘦长形态（M ≤ 64）。这里的取舍与方阵相反：算术强度只有 O(M)，
# 瓶颈完全在把 B 从 HBM 读进来，所以要的是**更多 block**（喂满 SM）与**更深的
# K 方向连续读**（更少的循环开销），而不是更大的 tile。
_SKINNY = [
    _cfg(16, 128, 64, 3, 64, "direct"), _cfg(16, 256, 64, 2, 128, "direct"),
    _cfg(32, 128, 64, 3, 128, "direct"), _cfg(16, 128, 128, 2, 64, "direct"),
    _cfg(16, 64, 128, 3, 64, "direct"), _cfg(16, 64, 64, 4, 64, "direct"),
    _cfg(16, 32, 128, 3, 32, "direct"), _cfg(16, 64, 256, 2, 64, "direct"),
    _cfg(16, 128, 128, 3, 128, "direct"), _cfg(32, 64, 128, 3, 64, "direct"),
    _cfg(16, 32, 256, 2, 32, "direct"), _cfg(16, 256, 128, 2, 128, "direct"),
]
CONFIGS = {
    "sm_89": _SQUARE + _SKINNY,
    "sm_120": _SQUARE + _SKINNY,
    "sm_90": [_cfg(128, 256, 64, 4, 256), _cfg(256, 128, 64, 4, 256)]
             + _SQUARE + _SKINNY,
}


@mtl.jit(out_idx=[2], configs=CONFIGS)
def matmul(M, N, K, block_M=128, block_N=128, block_K=64, num_stages=3,
           threads=256, dtype="bfloat16", accum_dtype="float32",
           trans_B=False, epilogue="smem"):
    B_shape = (N, K) if trans_B else (K, N)
    B_tile = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor(B_shape, dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared(B_tile, dtype)
            C_f = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_s)
                if trans_B:
                    T.copy(B[bx * block_N, k * block_K], B_s)
                else:
                    T.copy(B[k * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f, transpose_B=trans_B)
            if epilogue == "smem":
                # 经 shared 中转：把「每线程 2 元素、跨 8 行」的寄存器分布转成
                # 行连续，写出因此是完全合并的 16B 事务。
                C_s = T.alloc_shared((block_M, block_N), dtype)
                T.copy(C_f, C_s)
                T.copy(C_s, C[by * block_M, bx * block_N])
            else:
                T.copy(C_f, C[by * block_M, bx * block_N])

    return main


@mtl.jit(out_idx=[3], configs=CONFIGS)
def matmul_bias(M, N, K, block_M=128, block_N=128, block_K=64, num_stages=3,
                threads=256, dtype="bfloat16", accum_dtype="float32",
                trans_B=False, act="none", epilogue="smem"):
    """带 bias 的变体；`act` ∈ {"none", "silu"}，在 epilogue 里逐元素施加。"""
    B_shape = (N, K) if trans_B else (K, N)
    B_tile = (block_N, block_K) if trans_B else (block_K, block_N)
    LOG2E = 1.4426950408889634

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor(B_shape, dtype),
             bias: T.Tensor((N,), accum_dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=threads) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared(B_tile, dtype)
            C_f = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_s)
                if trans_B:
                    T.copy(B[bx * block_N, k * block_K], B_s)
                else:
                    T.copy(B[k * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f, transpose_B=trans_B)
            for i, j in T.Parallel(block_M, block_N):
                C_f[i, j] = C_f[i, j] + bias[bx * block_N + j]
            if act == "silu":
                # sigmoid(x) = 1 / (1 + exp2(-x*log2e))，走 exp2 路径（SPEC §3.2）
                for i, j in T.Parallel(block_M, block_N):
                    C_f[i, j] = C_f[i, j] / (1.0 + T.exp2(-C_f[i, j] * LOG2E))
            T.copy(C_f, C[by * block_M, bx * block_N])

    return main


# ---------------------------------------------------------------------------
# K1 的 split-K 变体：decode 侧的瘦长形态专用
# ---------------------------------------------------------------------------
_SPLITK = [dict(block_M=16, block_N=64, block_K=64, num_stages=3, threads=64,
                num_split=ns) for ns in (2, 4, 8)]
_SPLITK += [dict(block_M=16, block_N=128, block_K=64, num_stages=3, threads=128,
                 num_split=ns) for ns in (2, 4, 8)]
_SPLITK += [dict(block_M=16, block_N=64, block_K=128, num_stages=2, threads=64,
                 num_split=ns) for ns in (4, 8, 16)]
SPLITK_CONFIGS = {a: _SPLITK for a in ("sm_89", "sm_90", "sm_120")}


@mtl.jit(out_idx=[2, 3], configs=SPLITK_CONFIGS)
def matmul_splitk(M, N, K, block_M=16, block_N=64, block_K=64, num_stages=3,
                  threads=64, num_split=4, dtype="bfloat16",
                  accum_dtype="float32", trans_B=False):
    """M 很小时（decode 的 GEMV 形态）用 K 方向切分换取更多 block。

    动机很直接：M=1、N=2048、K=1536 时，按 N 切出的 block 只有 N/block_N 个——
    block_N=128 时才 16 个，喂不满 170 个 SM，于是带宽跑不满。沿 K 再切 `num_split`
    份能把 block 数乘上去，代价是一份 fp32 的部分和与一趟归约。

    归约走**第二个 T.Kernel 块**而不是 atomicAdd：SPEC §10.0 的确定性门要求
    「全部 kernel 无 atomics」，浮点原子加的累加序不可复现，会直接破坏该门。
    """
    kslice = (K + num_split - 1) // num_split
    B_shape = (N, K) if trans_B else (K, N)
    B_tile = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor(B_shape, dtype),
             Cp: T.Tensor((num_split, M, N), accum_dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), num_split,
                      threads=threads) as (bx, by, bz):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared(B_tile, dtype)
            C_f = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(kslice, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, bz * kslice + k * block_K], A_s)
                if trans_B:
                    T.copy(B[bx * block_N, bz * kslice + k * block_K], B_s)
                else:
                    T.copy(B[bz * kslice + k * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f, transpose_B=trans_B)
            T.copy(C_f, Cp[bz, by * block_M, bx * block_N])

        with T.Kernel(T.ceildiv(N, 256), M, threads=256) as (cx, cy):
            for j in T.Parallel(256):
                # 边界判断必须**包住读**：Cp 的越界读会窜到下一行（末行则越出
                # 分配），不是「读到无用值」而是真正的非法访问。
                if cx * 256 + j < N:
                    acc = 0.0
                    for s in T.serial(num_split):
                        acc = acc + Cp[s, cy, cx * 256 + j]
                    C[cy, cx * 256 + j] = acc

    return main


# ---------------------------------------------------------------------------
# 统一入口：按形状在两族 kernel 之间选择，选择结果按 (arch, GPU 型号) 落盘
# ---------------------------------------------------------------------------
def best_gemm(M, N, K, dtype="bfloat16", trans_B=False, verbose=False):
    """返回 `f(a, b) -> C`。

    M 较小时把 split-K 变体一并纳入候选——这是 SPEC §7 说的「逐个编译实测取最优」，
    只是候选集跨越了两个 kernel 家族。两族的 config 表都按架构分表，选择结果按
    (arch, GPU 型号) 落盘，跨架构不复用。
    """
    import torch
    from mtl import tune
    from mtl.arch import get_arch
    from accept.protocol import bench

    ai = get_arch()
    td = getattr(torch, dtype)
    a = torch.randn(M, K, device="cuda", dtype=td) / (K ** 0.25)
    b = torch.randn((N, K) if trans_B else (K, N), device="cuda", dtype=td) / (K ** 0.25)

    cands = [("dense", c) for c in CONFIGS.get(ai.arch, _SQUARE)
             if c["block_M"] <= max(64, M) or M > 64]
    if M <= 64 and not trans_B:
        cands += [("splitk", c) for c in SPLITK_CONFIGS[ai.arch]]

    def build(item):
        fam, cfg = item
        if fam == "dense":
            return ("dense", matmul(M, N, K, dtype=dtype, trans_B=trans_B,
                                    _tune=False, **cfg))
        return ("splitk", matmul_splitk(M, N, K, dtype=dtype, _tune=False, **cfg))

    def measure(built, item):
        fam, kern = built
        if fam == "dense":
            return bench(lambda: kern(a, b), 5, 20).p50
        return bench(lambda: kern(a, b), 5, 20).p50

    key = f"best_gemm/{dtype}/{M}x{N}x{K}/tb{int(trans_B)}"
    built, item, ms = tune.autotune(
        key, cands, ai,
        build=build, measure=measure,
        reuse=False, verbose=verbose)
    fam, kern = built
    if fam == "dense":
        return kern, f"dense {item[1]}"
    return (lambda x, y: kern(x, y)[1]), f"split-K {item[1]}"
