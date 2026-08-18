"""mini-tilelang —— tile-level GPU kernel DSL 与编译器。

    import mini_tilelang as mtl        # 或 import mtl
    import mtl.lang as T

    @mtl.jit(out_idx=[2])
    def matmul(M, N, K, block_M=128, ...):
        @T.prim_func
        def main(A: T.Tensor((M, K), "bfloat16"), ...):
            ...
        return main

编译管线（SPEC §5，8 个 pass）：
    parse → simplify → infer_layout → pipeline → lower_tile_ops
          → bind/vectorize → plan_memory/sync → codegen
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from typing import Any, Dict, List, Optional, Sequence

from . import ir, lang, layout, parser
from . import jit as _jit_module   # 必须先于 `def jit` 导入：
#   `mtl.jit` 既是子模块名又是装饰器名（SPEC §12 与 §3.1 各自指定）。
#   先导入子模块、再用同名函数覆盖包属性，之后一律以 `from .jit import X`
#   取子模块内容（已在 sys.modules 里，不会再回填包属性）。
from .ir import Buffer, Const, Var
from .passes import bind, layout as layout_pass, lower_ops, memory, pipeline, simplify

__all__ = ["jit", "compile_primfunc", "lang", "ir"]


# ---------------------------------------------------------------------------
# 编译驱动
# ---------------------------------------------------------------------------
def compile_primfunc(pf: lang.PrimFuncDef, name: Optional[str] = None,
                     smem_limit: int = 99 * 1024, dump: bool = False):
    """跑完 8 个 pass，返回 (PrimFunc, threads)。不涉及 GPU，便于纯 CPU 侧测试。"""
    p = parser.parse(pf, name)
    func = p.func
    func = simplify.run(func)                                   # Pass 1
    if p.swizzle_panel:
        func.body = _apply_swizzle(func.body, p.swizzle_panel)

    # Pass 2–5 逐 T.Kernel 块跑：一个 prim_func 内的多个块（split-KV 的
    # partial + combine）各有自己的 threads，warp 平铺与线程绑定必须分别决定。
    launches = [x for x in ir.post_order_stmts(func.body)
                if isinstance(x, ir.KernelLaunch)]
    for kl in launches:
        sub = ir.PrimFunc(func.name, func.params, kl.body, func.scalars, func.abi)
        ctx = lower_ops.Ctx(threads=kl.threads, warps_m=0, warps_n=0,
                            tid=Var("_tid"))
        sub = layout_pass.run(sub, kl.threads, p.annotations)   # Pass 2
        sub = pipeline.run(sub)                                 # Pass 3
        sub.body = memory.insert_sync(sub.body)                 # Pass 6（同步）
        sub = lower_ops.run(sub, ctx)                           # Pass 4
        sub = bind.run(sub, ctx)                                # Pass 5
        sub = lower_ops.rewrite_shared_indices(sub)
        kl.body = sub.body

    func = memory.plan_smem(func, smem_limit)                   # Pass 6（排布）
    func = simplify.run(func)
    return func, (launches[0].threads if launches else 0)


def _apply_swizzle(body, panel: int):
    """T.use_swizzle：threadblock 光栅化重映射（SPEC §3.3，约 50 行的逃生舱）。

    把线性 block id 按 panel × gridDim.x 的竖条重排，使同一时刻在飞的 block 在
    N 方向聚集 —— 提高 B 矩阵在 L2 里的复用率。
    """
    launches = [x for x in ir.post_order_stmts(body)
                if isinstance(x, ir.KernelLaunch)]
    if not launches:
        return body
    kl = launches[0]
    gx, gy = kl.grid[0], kl.grid[1] if len(kl.grid) > 1 else Const(1)
    bx, by = Var("_bx"), Var("_by")
    idx = by * gx + bx
    psize = ir.wrap(panel) * gx
    pid = idx // psize
    inp = idx % psize
    rows = ir.Call("min", [ir.wrap(panel), gy - pid * panel], "int32")
    new_by = pid * panel + inp % rows
    new_bx = inp // rows

    def fs(s):
        return s

    kl.body = ir.subst(kl.body, {bx: new_bx, by: new_by})
    return body


# ---------------------------------------------------------------------------
# @mtl.jit
# ---------------------------------------------------------------------------
def jit(out_idx: Sequence[int] = (), configs: Optional[Dict[str, list]] = None,
        name: Optional[str] = None, tune: bool = True, verbose: bool = False):
    """把「返回 prim_func 的函数」变成「返回已编译 kernel 的函数」。

    `configs` 按架构分表（SPEC §7）；首调用取当前 arch 对应的表，逐个编译实测，
    取最优并落盘。缺失当前 arch 的表时回退到函数默认参数并告警。
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # `_tune=False`：本次调用跳过 config 实测，直接用函数默认参数。
            # 正确性网格动辄上千个形状，逐个调优纯属浪费——调优只对性能门有意义。
            do_tune = tune and kwargs.pop("_tune", True)
            return _build(fn, args, kwargs, out_idx, configs, name, do_tune, verbose)
        wrapper.mtl_source = fn
        return wrapper
    return deco


def _build(fn, args, kwargs, out_idx, configs, name, do_tune, verbose):
    from .jit import build as jit_build
    from . import tune as tunemod
    from .arch import get_arch, smem_limit

    ai = get_arch()
    limit = smem_limit(ai)
    kname = name or fn.__name__

    def compile_with(extra: dict):
        pf = fn(*args, **{**kwargs, **extra})
        if not isinstance(pf, lang.PrimFuncDef):
            raise TypeError(
                f"{fn.__name__} 必须返回一个 @T.prim_func 装饰的函数，"
                f"实得 {type(pf).__name__}")
        func, threads = compile_primfunc(pf, kname, limit)
        return jit_build(func, out_idx=out_idx,
                            config=dict(args=list(args), kwargs=kwargs, extra=extra),
                            arch_info=ai)

    table = configs.get(ai.arch) if configs else None
    if not configs or not table or not do_tune:
        if configs and not table:
            warnings.warn(
                f"调优 config 表缺少 {ai.arch} 的条目，回退到函数默认参数（SPEC §7）。")
        return compile_with({})

    probe = compile_with(table[0])
    inputs = _dummy_inputs(probe)
    if inputs is None:
        warnings.warn("kernel 含运行时标量维，无法在编译期自动实测调优；"
                      "使用 config 表的第一项。")
        return probe

    from accept.protocol import bench as _bench   # 复用统一的测量协议
    key = f"{kname}/{tuple(args)}/{tuple(sorted(kwargs.items()))}"
    k, cfg, ms = tunemod.autotune(
        key, table, ai, build=compile_with,
        measure=lambda kern, c: _bench(lambda: kern(*inputs), 5, 20).p50,
        verbose=verbose)
    return k


def _dummy_inputs(kernel):
    import torch
    outs = set(kernel.out_idx)
    xs = []
    for i, p in enumerate(kernel.func.abi):
        if i in outs:
            continue
        if isinstance(p, Var):
            return None
        if any(not isinstance(s, int) for s in p.shape):
            return None
        td = getattr(torch, ir.DTYPES[p.dtype]["torch"])
        if td.is_floating_point:
            xs.append(torch.randn(p.shape, device="cuda", dtype=td) * 0.1)
        else:
            xs.append(torch.zeros(p.shape, device="cuda", dtype=td))
    return xs
