"""Pass 2：layout 推断（SPEC §5）。

**单向传播，无全局搜索**——这是 mini 相对基线（`layout_inference/` 2,630 行的
求解引擎）最大的一处裁剪。依据是实证：目标 kernel 集在 TileLang 里零手动标注，
说明约束链条本来就是单向的：

    gemm 的操作数定死 fragment 布局与 shared 的 swizzle 需求
      → copy / Parallel 只能遵从
        → 剩下的 buffer 取默认线性布局

推断失误时的逃生舱是 `T.annotate_layout`（SPEC §3.3）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .. import ir
from ..ir import Buffer, Evaluate, GemmOp, ReduceOp, CopyOp, FillOp
from ..layout import (FragAtom, FragmentLayout, choose_shared_layout,
                      mma_c_layout, resolve_annotation, row_layout)


class LayoutError(RuntimeError):
    pass


def warp_split(policy: str, warps: int, BM: int, BN: int) -> Tuple[int, int]:
    """policy → (warps_m, warps_n)。

    Square 取让 warp tile 最接近正方的切法（寄存器占用与 ldmatrix 复用度的折中）；
    FullRow 让整行落在单个 warp 内——online softmax 的归约轴因此不跨 warp，
    这是 attention 全程留在寄存器里的前提（SPEC §10.3 M2 交付物）。
    """
    if policy == "FullRow":
        cands = [(warps, 1)]
    elif policy == "FullCol":
        cands = [(1, warps)]
    elif policy == "Square":
        cands = [(wm, warps // wm) for wm in range(1, warps + 1) if warps % wm == 0]
    else:
        raise LayoutError(f"未知 GemmWarpPolicy：{policy!r}（v0.1 支持 Square/FullRow）")
    valid = [(wm, wn) for wm, wn in cands
             if BM % (16 * wm) == 0 and BN % (8 * wn) == 0
             and (BN // wn) % 8 == 0]
    if not valid:
        raise LayoutError(
            f"policy={policy} 下无法把 {warps} 个 warp 铺到 ({BM},{BN}) 的 tile 上："
            f"要求 BM % (16*warps_m) == 0 且 BN % (8*warps_n) == 0（SPEC §3.2）。")
    return min(valid, key=lambda p: abs((BM // p[0]) - (BN // p[1])))


def default_fragment(shape: Tuple[int, ...], threads: int) -> FragmentLayout:
    """未被 gemm/reduce 约束的 fragment：最内维连续地摊给线程。"""
    total = 1
    for s in shape:
        total *= s
    if total % threads:
        raise LayoutError(
            f"fragment {shape} 的元素数 {total} 不能被 threads={threads} 整除；"
            "v0.1 不支持带尾数的寄存器 tile（SPEC §3.2 alloc_fragment）。")
    inner = shape[-1]
    if inner % 32 == 0:
        atoms = [FragAtom("lane", 32, len(shape) - 1, 1),
                 FragAtom("local", inner // 32, len(shape) - 1, 32)]
        rest = total // inner
        acc = 1
        for d in range(len(shape) - 2, -1, -1):
            atoms.append(FragAtom("local", shape[d], d, 1))
        # warp 维挂在最外层
        atoms.append(FragAtom("warp", threads // 32, 0, 0))
        return FragmentLayout(shape, atoms, threads)
    raise LayoutError(
        f"fragment {shape} 的最内维 {inner} 不是 32 的倍数，且未被任何 gemm/reduce "
        "约束；请让它作为 gemm 的累加器，或用 T.annotate_layout 手工指定（SPEC §3.3）。")


def run(func: ir.PrimFunc, threads: int,
        annotations: Optional[Dict[str, object]] = None) -> ir.PrimFunc:
    annotations = annotations or {}
    warps = threads // 32

    # ---- 1. shared：按 (rows, cols, dtype) 走 swizzle 决策树 ----
    for s in ir.post_order_stmts(func.body):
        if isinstance(s, ir.Alloc) and s.buffer.scope == "shared":
            b = s.buffer
            if b.name in annotations:
                b.layout = resolve_annotation(annotations[b.name], b.shape[-2],
                                              b.shape[-1], b.dtype)
            elif b.layout is None:
                b.layout = choose_shared_layout(b.shape[-2], b.shape[-1], b.dtype)

    # ---- 2. fragment：gemm 的 C 先定，policy 在此消解 ----
    gemms: List[GemmOp] = []
    reduces: List[ReduceOp] = []
    for s in ir.post_order_stmts(func.body):
        if isinstance(s, Evaluate):
            if isinstance(s.value, GemmOp):
                gemms.append(s.value)
            elif isinstance(s.value, ReduceOp):
                reduces.append(s.value)

    split: Dict[int, Tuple[int, int]] = {}
    for g in gemms:
        C = g.C.buffer
        BM, BN = g.C.extents[-2:]
        wm, wn = warp_split(g.policy, warps, BM, BN)
        if C.layout is None:
            if C.name in annotations:
                C.layout = annotations[C.name]
            else:
                C.layout = mma_c_layout(BM, BN, wm, wn)
        split[id(C)] = (wm, wn)
        # A 作为 fragment 时（FA-2 的 P@V），必须与产生它的 gemm 同布局
        if g.A.buffer.scope == "fragment" and g.A.buffer.layout is None:
            raise LayoutError(
                f"gemm 的 A 操作数 {g.A.buffer.name!r} 是 fragment，但它的 layout "
                "尚未由任何 gemm 定下。v0.1 只支持「上一个 gemm 的累加器直接作为"
                "下一个 gemm 的 A」这一种寄存器操作数形态（SPEC §10.3 M2）。")

    # ---- 3. reduce 的 dst：跟随 src 的行分布 ----
    for r in reduces:
        src, dst = r.src.buffer, r.dst.buffer
        if src.layout is None:
            raise LayoutError(
                f"T.reduce_* 的 src {src.name!r} 没有 layout——它必须先由某个 gemm "
                "定下分布（v0.1 的归约只作用于 mma 累加器）。")
        if dst.layout is not None:
            continue
        wm, wn = split.get(id(src), (warps, 1))
        keep = [d for d in range(len(src.layout.shape)) if d != r.dim]
        if len(keep) != 1 or keep[0] != 0:
            raise LayoutError(
                f"v0.1 只支持沿最后一维归约到 1D（实得 dim={r.dim}，"
                f"src 维数 {len(src.layout.shape)}）——SPEC §3.2。")
        dst.layout = row_layout(src.layout.shape[0], wm, wn)

    # ---- 4. 1D 行统计量：与同 block_M 的累加器共用行分布 ----
    #
    # SPEC §3.2 明确 alloc_fragment「支持 2D 累加器与 1D 行统计量两种典型形态」。
    # online softmax 里的 m/l/rescale 多数并不是某个 reduce 的 dst（它们参与
    # T.copy 与 T.Parallel 的标量运算），但必须与累加器同行分布，否则第 3 步之外
    # 的那些 1D fragment 会被当成普通寄存器 tile 摊平，与累加器对不上。
    rows_seen = {}
    for g in gemms:
        BM = g.C.extents[-2]
        rows_seen.setdefault(BM, split[id(g.C.buffer)])
    for s in ir.post_order_stmts(func.body):
        if isinstance(s, ir.Alloc) and s.buffer.scope == "fragment" \
                and s.buffer.layout is None and len(s.buffer.shape) == 1:
            n = s.buffer.shape[0]
            if n in rows_seen and s.buffer.name not in annotations:
                wm, wn = rows_seen[n]
                s.buffer.layout = row_layout(n, wm, wn)

    # ---- 5. 其余 fragment：默认布局 ----
    for s in ir.post_order_stmts(func.body):
        if isinstance(s, ir.Alloc) and s.buffer.scope == "fragment" \
                and s.buffer.layout is None:
            b = s.buffer
            if b.name in annotations:
                b.layout = annotations[b.name]
            else:
                b.layout = default_fragment(b.shape, threads)
    return func
