"""M0：layout / 流水 / 线程绑定**全部硬编码**的手构 IR GEMM（SPEC §10.1）。

存在的理由是排序依据：执行层是性能天花板所在。先用手构 IR 把天花板测出来，
之后编译器的每一步都在逼近一个**已知可达**的数字，避免「编译器写完才发现模板
不行」的返工。

这里硬编码的是**决策**——哪种 swizzle、几级流水、warp 怎么铺；发射器本身
（`emit_pipeline`）与 lowering（Pass 4）与 M1 的编译器共用同一份代码，因此 M0
测出的天花板对 M1 才有参照意义。
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

from . import ir
from .ir import (Alloc, Buffer, BufferRegion, Const, CopyOp, Evaluate, FillOp,
                 GemmOp, KernelLaunch, PrimFunc, Var, seq)
from .layout import choose_shared_layout, mma_c_layout
from .passes import lower_ops, memory, pipeline, simplify


@dataclasses.dataclass(frozen=True)
class GemmConfig:
    block_M: int = 128
    block_N: int = 128
    block_K: int = 64
    num_stages: int = 3
    warps_m: int = 4
    warps_n: int = 2
    #: "smem" 经 shared 中转以取得完全合并的 16B 写出；"direct" 由寄存器直写
    epilogue: str = "smem"

    @property
    def threads(self) -> int:
        return self.warps_m * self.warps_n * 32

    def key(self) -> tuple:
        return dataclasses.astuple(self)


def smem_bytes_estimate(cfg: GemmConfig, dtype: str) -> int:
    eb = ir.dtype_bytes(dtype)
    a = cfg.block_M * cfg.block_K * eb
    b = cfg.block_K * cfg.block_N * eb
    ring = (a + b) * cfg.num_stages
    epi = cfg.block_M * cfg.block_N * eb if cfg.epilogue == "smem" else 0
    return max(ring, epi)          # 生命周期不重叠，Pass 6 会复用


def build_gemm(M: int, N: int, K: int, dtype: str = "bfloat16",
               out_dtype: Optional[str] = None, cfg: GemmConfig = GemmConfig(),
               trans_B: bool = False, name: str = "mtl_gemm",
               smem_limit: int = 99 * 1024) -> PrimFunc:
    dtype = ir.norm_dtype(dtype)
    out_dtype = ir.norm_dtype(out_dtype or dtype)
    BM, BN, BK = cfg.block_M, cfg.block_N, cfg.block_K
    wm, wn = cfg.warps_m, cfg.warps_n

    A = Buffer("A", (M, K), dtype, "global")
    B = Buffer("B", (N, K) if trans_B else (K, N), dtype, "global")
    C = Buffer("C", (M, N), out_dtype, "global")

    tid = Var("_tid")
    bx, by = Var("_bx"), Var("_by")

    A_s = Buffer("A_s", (BM, BK), dtype, "shared",
                 choose_shared_layout(BM, BK, dtype))
    B_s = Buffer("B_s", (BN, BK) if trans_B else (BK, BN), dtype, "shared",
                 choose_shared_layout(*(((BN, BK) if trans_B else (BK, BN))), dtype))
    C_f = Buffer("C_f", (BM, BN), "float32", "fragment",
                 mma_c_layout(BM, BN, wm, wn))

    num_k = (K + BK - 1) // BK
    ko = Var("ko")

    def make_copies(it, stage):
        a_src = BufferRegion(A, [by * BM, ir.wrap(it) * BK], [BM, BK])
        a_dst = BufferRegion(A_s, [stage, Const(0), Const(0)], [1, BM, BK])
        if trans_B:
            b_src = BufferRegion(B, [bx * BN, ir.wrap(it) * BK], [BN, BK])
            b_dst = BufferRegion(B_s, [stage, Const(0), Const(0)], [1, BN, BK])
        else:
            b_src = BufferRegion(B, [ir.wrap(it) * BK, bx * BN], [BK, BN])
            b_dst = BufferRegion(B_s, [stage, Const(0), Const(0)], [1, BK, BN])
        return seq(Evaluate(CopyOp(a_src, a_dst, 0)),
                   Evaluate(CopyOp(b_src, b_dst, 0)))

    def make_compute(stage):
        a_r = BufferRegion(A_s, [stage, Const(0), Const(0)], [1, BM, BK])
        b_r = BufferRegion(B_s, [stage, Const(0), Const(0)],
                           [1, BN, BK] if trans_B else [1, BK, BN])
        c_r = BufferRegion(C_f, [Const(0), Const(0)], [BM, BN])
        return Evaluate(GemmOp(a_r, b_r, c_r, False, trans_B))

    # ---- 环形化后的 shared buffer（M0 直接写死 stage 维，不经 Pass 3 分析）----
    A_ring = Buffer("A_s", (cfg.num_stages,) + A_s.shape, dtype, "shared", A_s.layout)
    B_ring = Buffer("B_s", (cfg.num_stages,) + B_s.shape, dtype, "shared", B_s.layout)
    A_s, B_s = A_ring, B_ring

    main = pipeline.emit_pipeline(ko, num_k, cfg.num_stages, make_copies, make_compute)

    # ---- epilogue ----
    c_dst = BufferRegion(C, [by * BM, bx * BN], [BM, BN])
    c_src = BufferRegion(C_f, [Const(0), Const(0)], [BM, BN])
    if cfg.epilogue == "smem":
        C_s = Buffer("C_s", (BM, BN), out_dtype, "shared",
                     choose_shared_layout(BM, BN, out_dtype))
        epi = seq(
            Evaluate(ir.SyncThreads()),
            Evaluate(CopyOp(c_src, BufferRegion(C_s, [Const(0), Const(0)], [BM, BN]))),
            Evaluate(ir.SyncThreads()),
            Evaluate(CopyOp(BufferRegion(C_s, [Const(0), Const(0)], [BM, BN]), c_dst)),
        )
        body = Alloc(A_s, Alloc(B_s, Alloc(C_f, Alloc(C_s, seq(
            Evaluate(FillOp(c_src, Const(0.0, "float32"))), main, epi)))))
    else:
        body = Alloc(A_s, Alloc(B_s, Alloc(C_f, seq(
            Evaluate(FillOp(c_src, Const(0.0, "float32"))), main,
            Evaluate(CopyOp(c_src, c_dst))))))

    grid = (Const((N + BN - 1) // BN), Const((M + BM - 1) // BM))
    func = PrimFunc(name, [A, B, C], KernelLaunch(grid, cfg.threads, body, name),
                    [], [A, B, C])
    return finalize(func, cfg.threads, wm, wn, smem_limit)


# ---------------------------------------------------------------------------
# 调优 config 表（SPEC §7：按架构分表；tile 尺寸、num_stages、threads 因 smem
# 容量、SM 数、L2 容量、带宽/算力比而异）
# ---------------------------------------------------------------------------
_COMMON = [
    GemmConfig(128, 128, 64, 3, 4, 2),
    GemmConfig(128, 128, 64, 2, 4, 2),
    GemmConfig(128, 128, 32, 4, 4, 2),
    GemmConfig(128, 128, 32, 3, 4, 2),
    GemmConfig(128, 256, 32, 3, 4, 2),
    GemmConfig(256, 128, 32, 3, 4, 2),
    GemmConfig(128, 64, 64, 3, 4, 1),
    GemmConfig(64, 128, 64, 3, 2, 2),
    GemmConfig(64, 64, 64, 4, 2, 1),
]
#: decode 侧的瘦长形态（M 极小），单独给几组小 block_M
_SKINNY = [
    GemmConfig(16, 128, 64, 3, 1, 2, epilogue="direct"),
    GemmConfig(16, 256, 64, 2, 1, 4, epilogue="direct"),
    GemmConfig(32, 128, 64, 3, 2, 2, epilogue="direct"),
    GemmConfig(16, 128, 128, 2, 1, 2, epilogue="direct"),
    GemmConfig(32, 256, 32, 4, 2, 4, epilogue="direct"),
]
GEMM_CONFIGS = {
    # sm_89 / sm_120：smem ≈ 100 KB
    "sm_89": _COMMON + _SKINNY,
    "sm_120": _COMMON + _SKINNY,
    # sm_90：smem ≈ 227 KB，可放更大 tile / 更深流水
    "sm_90": [GemmConfig(128, 256, 64, 4, 4, 2),
              GemmConfig(256, 128, 64, 4, 4, 2),
              GemmConfig(128, 128, 64, 4, 4, 2)] + _COMMON + _SKINNY,
}


def configs_for(arch: str, M: int) -> list:
    base = GEMM_CONFIGS.get(arch, _COMMON)
    if M <= 64:
        # 瘦长形态优先，但保留一组方阵 config 作对照
        return [c for c in base if c.block_M <= 64] or base
    return [c for c in base if c.block_M >= 64]


def compile_gemm(M: int, N: int, K: int, dtype: str = "bfloat16",
                 out_dtype: Optional[str] = None, cfg: Optional[GemmConfig] = None,
                 trans_B: bool = False, arch_info=None, use_cache: bool = True):
    """构建 + 编译，返回可直接用 torch tensor 调用的 CompiledKernel。"""
    from .jit import build as jit_build
    from .arch import get_arch, smem_limit
    ai = arch_info or get_arch()
    cfg = cfg or GemmConfig()
    limit = smem_limit(ai)
    func = build_gemm(M, N, K, dtype, out_dtype, cfg, trans_B,
                      name=f"gemm_{M}x{N}x{K}", smem_limit=limit)
    return jit_build(func, out_idx=[2], config=dict(cfg=cfg.key(), M=M, N=N, K=K,
                                                    dtype=dtype, trans_B=trans_B),
                     arch_info=ai, use_cache=use_cache)


def finalize(func: PrimFunc, threads: int, warps_m: int, warps_n: int,
             smem_limit: int) -> PrimFunc:
    """tile-op IR → 完全 lower 的 IR。

    次序说明：SPEC §5 把 memory+sync 编为 Pass 6（bind 之后）。这里把它的两个
    子步骤分开——同步插入与 smem 排布都在 lower 之前完成，因为此时 tile op 仍是
    不透明节点（不变量 I1），「谁读写哪个 buffer」直接可读；lower 之后要从成千上
    万条 Load/Store 反推同一件事既慢又易错。职责与 SPEC 一致，只是时机前移。
    """
    func.body = memory.insert_sync(func.body)
    func = memory.plan_smem(func, smem_limit)
    ctx = lower_ops.Ctx(threads=threads, warps_m=warps_m, warps_n=warps_n,
                        tid=Var("_tid"))
    func = lower_ops.run(func, ctx)
    func = lower_ops.rewrite_shared_indices(func)
    func = simplify.run(func)
    return func
