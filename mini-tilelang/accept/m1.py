"""M1「编译器成型」一键验收（SPEC §10.2）。

    python accept/m1.py [--quick] [--skip-sanitizer]

核对项 M1-1 … M1-9。
"""

from __future__ import annotations

import argparse
import itertools
import pathlib
import sys
import traceback

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from accept.protocol import (Check, Report, bench, compare,  # noqa: E402
                             compute_sanitizer, determinism, ncu_bank_conflicts,
                             numeric, tflops)
import mtl                                                   # noqa: E402
import mtl.lang as T                                         # noqa: E402
from mtl import codegen, ir                                  # noqa: E402
from mtl.arch import all_target_archs, get_arch, smem_limit  # noqa: E402
from mtl.jit import compile_nvrtc                            # noqa: E402
from mtl.layout import SwizzleLayout, PaddedLayout, choose_shared_layout  # noqa: E402
from kernels.gemm import best_gemm, matmul                   # noqa: E402
from tests import units                                      # noqa: E402
from tests.g4_example_gemm import matmul as g4_matmul        # noqa: E402

DIMS = [512, 1024, 2048, 4096]
OFFSETS = [0, 1, 17, -1]
TD = {"bfloat16": torch.bfloat16, "float16": torch.float16}


# 固定种子：数值门的判定必须可复现，否则「这次过了」说明不了问题
torch.manual_seed(20260818)


def mk(M, N, K, dt, trans_B):
    a = torch.randn(M, K, device="cuda", dtype=TD[dt]) / (K ** 0.25)
    b = torch.randn((N, K) if trans_B else (K, N), device="cuda",
                    dtype=TD[dt]) / (K ** 0.25)
    return a, b


def ref_of(a, b, trans_B):
    return a.float() @ (b.float().t() if trans_B else b.float())


# ---------------------------------------------------------------------------
def check_g4(rep: Report):
    """M1-1：基线 example_gemm.py 机械修改后编译运行。"""
    try:
        k = g4_matmul(1024, 1024, 1024, 128, 128, 32)
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16) / 6
        b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16) / 6
        got = k(a, b)
        nr = numeric(got, a.float() @ b.float(), "gemm",
                     also_same_dtype=torch.matmul(a, b))
        rep.add(Check("M1-1", "G4 语料：基线 example_gemm.py 机械修改后编译运行",
                      nr.ok, repr(nr)))
    except Exception as e:
        rep.add(Check("M1-1", "G4 语料：基线 example_gemm.py 机械修改后编译运行",
                      False, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"))


def check_grid(rep: Report, quick: bool):
    """M1-2：正确性网格（含非整除尾块 / 两个 dtype / transpose_B）。"""
    dims = DIMS[:2] if quick else DIMS
    offs = OFFSETS[:2] if quick else OFFSETS
    dts = ["bfloat16"] if quick else ["bfloat16", "float16"]
    fails, n, worst = [], 0, 1.0
    for (M0, N0, K0) in itertools.product(dims, dims, dims):
        for off in offs:
            M, N, K = M0 + off, N0 + off, K0 + off
            for dt in dts:
                for tb in (False, True):
                    n += 1
                    try:
                        k = matmul(M, N, K, dtype=dt, trans_B=tb, _tune=False)
                        a, b = mk(M, N, K, dt, tb)
                        got = k(a, b)
                        nr = numeric(got, ref_of(a, b, tb), "gemm")
                        worst = min(worst, nr.cos)
                        if not nr.ok:
                            fails.append(f"{M}x{N}x{K} {dt} tB={int(tb)} {nr!r}")
                    except Exception as e:
                        fails.append(f"{M}x{N}x{K} {dt} tB={int(tb)} "
                                     f"{type(e).__name__}: {str(e).splitlines()[0][:100]}")
    rep.add(Check("M1-2", "正确性网格：M/N/K∈{512..4096} × 尾块{+0,+1,+17,-1} × "
                          "{fp16,bf16} × transpose_B", not fails,
                  f"{n - len(fails)}/{n} 通过；最差 cos={worst:.6f}"
                  + ("；例：" + fails[0] if fails else "")))
    if fails:
        rep.table("M1-2 失败用例（前 20）", ["用例"], [[f] for f in fails[:20]])


def check_oob(rep: Report):
    """M1-2 附带：越界读补 0 的专项。

    构造 K 恰好比 block_K 大 1 的形状——主循环最后一拍有 block_K-1 列越界。若
    cp.async 的 src-size 谓词写错，这些位置读到的是相邻行的数据而非 0，结果会
    系统性偏大；与显式补零的参考对拍即可抓住。
    """
    try:
        M, N, K = 128, 128, 65      # block_K=64 → 尾块只有 1 列有效
        k = matmul(M, N, K, block_K=64, dtype="bfloat16", _tune=False)
        a, b = mk(M, N, K, "bfloat16", False)
        got = k(a, b)
        nr = numeric(got, ref_of(a, b, False), "gemm")
        rep.add(Check("M1-2.oob", "越界读补 0 专项（K=65, block_K=64 的尾块）",
                      nr.ok, repr(nr)))
    except Exception as e:
        rep.add(Check("M1-2.oob", "越界读补 0 专项", False,
                      f"{type(e).__name__}: {str(e).splitlines()[0][:180]}"))


def check_units(rep: Report):
    """M1-3：copy 往返恒等、fill/clear、Parallel 逐元素、编译期 if 消解。"""
    sub = []
    try:
        k = units.roundtrip(256, 256)
        x = torch.randn(256, 256, device="cuda")
        y = k(x)
        sub.append(("copy 往返 G→S→F→S→G 恒等", torch.equal(x, y)))
    except Exception as e:
        sub.append((f"copy 往返：{type(e).__name__}: {e}", False))
    try:
        k = units.fill_clear(128, 128, value=3.5)
        y = k(torch.zeros(128, 128, device="cuda"))
        sub.append(("fill/clear", bool(torch.all(y == 3.5))))
    except Exception as e:
        sub.append((f"fill/clear：{type(e).__name__}: {e}", False))
    try:
        k = units.parallel_elemwise(256, 256)
        x = torch.randn(256, 256, device="cuda")
        z = torch.randn(256, 256, device="cuda")
        y = k(x, z)
        sub.append(("Parallel 逐元素", torch.allclose(y, x * 2 + z, atol=1e-6)))
    except Exception as e:
        sub.append((f"Parallel：{type(e).__name__}: {e}", False))
    try:
        x = torch.randn(128, 128, device="cuda")
        y1 = units.compile_time_if(128, 128, mode="double")(x)
        y2 = units.compile_time_if(128, 128, mode="neg")(x)
        sub.append(("编译期 if 消解（两个变体各自正确）",
                    torch.allclose(y1, x * 2, atol=1e-6)
                    and torch.allclose(y2, -x, atol=1e-6)))
    except Exception as e:
        sub.append((f"编译期 if：{type(e).__name__}: {e}", False))
    ok = all(v for _, v in sub)
    rep.add(Check("M1-3", "单元测试：copy 往返 / fill-clear / Parallel / 编译期 if",
                  ok, "; ".join(f"{n}={'✅' if v else '❌'}" for n, v in sub)))


def check_invariants(rep: Report):
    """M1-4：Pass 不变量 I1–I3 的断言测试 + swizzle 选档 golden。"""
    msgs, ok = [], True

    pf = _dsl_gemm()
    p = mtl.parser.parse(pf, "inv")
    func = p.func
    # I1：Pass 4 之前 tile op 保持不透明
    n_tileop = sum(1 for s in ir.post_order_stmts(func.body)
                   if isinstance(s, ir.Evaluate) and isinstance(s.value, ir.TileOp))
    i1 = n_tileop > 0
    msgs.append(f"I1(lower 前 TileOp 数={n_tileop})={'✅' if i1 else '❌'}")
    ok &= i1

    # I2：shared/fragment 的 shape 恒为常量
    i2 = all(all(isinstance(x, int) for x in s.buffer.shape)
             for s in ir.post_order_stmts(func.body)
             if isinstance(s, ir.Alloc) and s.buffer.scope in ("shared", "fragment"))
    msgs.append(f"I2(alloc shape 全常量)={'✅' if i2 else '❌'}")
    ok &= i2

    lowered, _ = mtl.compile_primfunc(_dsl_gemm(), "inv2", smem_limit(get_arch()))
    # I1 下游：lower 后不应再有 TileOp
    i1b = not any(isinstance(s, ir.Evaluate) and isinstance(s.value, ir.TileOp)
                  for s in ir.post_order_stmts(lowered.body))
    msgs.append(f"I1'(lower 后无 TileOp)={'✅' if i1b else '❌'}")
    ok &= i1b
    # I3：无 parallel/pipelined 的 For；每个 shared buffer 有字节偏移
    i3a = not any(isinstance(s, ir.For) and s.kind in ("parallel", "pipelined")
                  for s in ir.post_order_stmts(lowered.body))
    i3b = all(s.buffer.smem_offset is not None
              for s in ir.post_order_stmts(lowered.body)
              if isinstance(s, ir.Alloc) and s.buffer.scope == "shared")
    msgs.append(f"I3(无 parallel/pipelined={i3a}, smem 偏移已定={i3b})")
    ok &= i3a and i3b

    # swizzle 选档 golden（决策树移植自基线 MakeGemmABLayout 的级联）
    golden = [((128, 64, "bfloat16"), "Swizzle(128B)"),
              ((128, 32, "bfloat16"), "Swizzle(64B)"),
              ((128, 16, "bfloat16"), "Swizzle(32B)"),
              ((128, 72, "bfloat16"), "Padded(pad=0)"),
              ((128, 128, "float32"), "Swizzle(128B)"),
              ((128, 8, "float32"), "Swizzle(32B)")]
    bad = []
    for (r, c, dt), want in golden:
        got = choose_shared_layout(r, c, dt).desc()
        if got != want:
            bad.append(f"({r},{c},{dt}) 得 {got} 期望 {want}")
    msgs.append(f"swizzle golden={'✅' if not bad else '❌ ' + '; '.join(bad)}")
    ok &= not bad
    rep.add(Check("M1-4", "Pass 不变量 I1–I3 + swizzle 选档 golden", ok,
                  "; ".join(msgs)))


def _dsl_gemm():
    block_M = block_N = 128
    block_K = 64

    @T.prim_func
    def main(A: T.Tensor((1024, 1024), "bfloat16"),
             B: T.Tensor((1024, 1024), "bfloat16"),
             C: T.Tensor((1024, 1024), "bfloat16")):
        with T.Kernel(T.ceildiv(1024, block_N), T.ceildiv(1024, block_M),
                      threads=256) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "bfloat16")
            B_s = T.alloc_shared((block_K, block_N), "bfloat16")
            C_f = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(1024, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_s)
                T.copy(B[k * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C[by * block_M, bx * block_N])
    return main


def check_perf_square(rep: Report):
    """M1-5：主力卡 {2048³, 8192³} ≥ 85% cuBLAS，4096³ ≥ 90%。"""
    rows, gates = [], {}
    for S, thr in ((2048, 0.85), (4096, 0.90), (8192, 0.85)):
        k = matmul(S, S, S, dtype="bfloat16")
        a, b = mk(S, S, S, "bfloat16", False)
        tm, tb, ratio = compare(lambda: k(a, b), lambda: torch.matmul(a, b))
        flop = 2.0 * S * S * S
        gates[S] = (ratio, thr)
        rows.append([f"{S}³", f"{tm.p50:.4f}", f"{tm.p90:.4f}", f"{tb.p50:.4f}",
                     f"{tflops(flop, tm.p50):.1f}", f"{tflops(flop, tb.p50):.1f}",
                     f"{ratio * 100:.1f}%", f"≥{thr:.0%}",
                     "✅" if ratio >= thr else "❌"])
    ok = all(r >= t for r, t in gates.values())
    rep.add(Check("M1-5", "性能（方阵）：2048³/8192³ ≥ 85%，4096³ ≥ 90% cuBLAS", ok,
                  "; ".join(f"{s}³={r * 100:.1f}%" for s, (r, _) in gates.items())))
    rep.table("M1-5 方阵性能", ["shape", "mini P50(ms)", "mini P90", "cuBLAS P50(ms)",
                              "mini TFLOPS", "cuBLAS TFLOPS", "比值", "门槛", "判定"],
              rows)


#: Qwen2.5-1.5B 的 K1 实际调用形状（SPEC §10.2 M1-6）
QWEN_SHAPES = [("qkv", 2048, 1536), ("o", 1536, 1536), ("gate_up", 17920, 1536),
               ("down", 1536, 8960), ("lm_head", 151936, 1536)]


def check_perf_model(rep: Report, quick: bool):
    """M1-6：模型真实形状。prefill M∈{2048,8192} ≥80%；decode M∈{1,8,16} ≥70%。"""
    rows, bad = [], []
    ms_pre = [2048] if quick else [2048, 8192]
    ms_dec = [1, 16] if quick else [1, 8, 16]
    for name, N, K in QWEN_SHAPES:
        for M in ms_pre + ms_dec:
            thr = 0.80 if M >= 2048 else 0.70
            try:
                k, choice = best_gemm(M, N, K, "bfloat16")
                a, b = mk(M, N, K, "bfloat16", False)
                got = k(a, b)
                nr = numeric(got, ref_of(a, b, False), "gemm")
                tm, tb, ratio = compare(lambda: k(a, b),
                                        lambda: torch.matmul(a, b), 10, 50)
                good = ratio >= thr and nr.ok
                rows.append([name, f"{M}x{N}x{K}", f"{tm.p50:.4f}", f"{tb.p50:.4f}",
                             f"{ratio * 100:.1f}%", f"≥{thr:.0%}",
                             ("✅" if good else "❌") + f" {choice[:34]}"])
                if not good:
                    bad.append(f"{name} M={M}: {ratio * 100:.1f}%")
            except Exception as e:
                bad.append(f"{name} M={M}: {type(e).__name__}")
                rows.append([name, f"{M}x{N}x{K}", "—", "—", "—", f"≥{thr:.0%}", "❌"])
    rep.add(Check("M1-6", "性能（模型真实形状）：prefill ≥80%，decode ≥70% cuBLAS",
                  not bad, f"{len(rows) - len(bad)}/{len(rows)} 达标"
                  + ("；未达：" + ", ".join(bad[:6]) if bad else "")))
    rep.table("M1-6 Qwen2.5-1.5B 形状", ["层", "MxNxK", "mini P50(ms)",
                                        "cuBLAS P50(ms)", "比值", "门槛", "判定"], rows)


def check_bank_conflict(rep: Report):
    """M1-7：4096³ GEMM 主循环的 shared 访问，conflict 占比 < 1%。"""
    res = ncu_bank_conflicts(str(ROOT / "accept" / "_m1_ncu_workload.py"),
                             kernel_filter="regex:matmul|gemm")
    if not res.get("ok"):
        rep.add(Check("M1-7", "Bank conflict < 1%（swizzle 生效的直接证据）",
                      False, res.get("reason", "")[:300]))
        _swizzle_ab_evidence(rep)
        return
    ratio = res["ratio"]
    rep.add(Check("M1-7", "Bank conflict < 1%（swizzle 生效的直接证据）",
                  ratio < 0.01,
                  f"conflicts={res['conflicts']:.0f} / wavefronts={res['wavefronts']:.0f}"
                  f" = {ratio * 100:.4f}%"))


def _swizzle_ab_evidence(rep: Report):
    """ncu 取不到计数器时的**补充**证据（不构成 M1-7 通过）。

    用 `T.annotate_layout` 逃生舱把同一个 kernel 的 shared layout 强制成不 swizzle
    的行主序，与默认 swizzle 版本背靠背对比。若 swizzle 没生效，两者应当同速；
    实测的差距即是 swizzle 在做功的间接证据。这只能证明「有效果」，**不能**替代
    SPEC M1-7 要的「conflict 占访问数 < 1%」这个定量判据。
    """
    try:
        import mtl.layout as mlay
        rows = []
        for S in (2048, 4096):
            a, b = mk(S, S, S, "bfloat16", False)
            k_sw = matmul(S, S, S, dtype="bfloat16", _tune=False)
            k_lin = _gemm_layout_variant(S, mlay.Linear())
            tm, tb, ratio = compare(lambda: k_sw(a, b), lambda: k_lin(a, b), 10, 50)
            rows.append([f"{S}³", f"{tm.p50:.4f}", f"{tb.p50:.4f}",
                         f"{tb.p50 / tm.p50:.2f}×"])
        rep.table("M1-7 补充证据：swizzle vs 强制线性布局（**不构成 M1-7 通过**）",
                  ["shape", "swizzle P50(ms)", "线性 P50(ms)", "加速比"], rows)
    except Exception as e:
        rep.table("M1-7 补充证据", ["说明"],
                  [[f"对照实验失败：{type(e).__name__}: {str(e).splitlines()[0][:120]}"]])


def _gemm_layout_variant(S: int, intent):
    """同一个 GEMM，但用 annotate_layout 逃生舱强制指定 A_s/B_s 的布局。"""
    from mtl.jit import build
    bm = bn = 128
    bk = 32

    @T.prim_func
    def main(A: T.Tensor((S, S), "bfloat16"), B: T.Tensor((S, S), "bfloat16"),
             C: T.Tensor((S, S), "bfloat16")):
        with T.Kernel(T.ceildiv(S, bn), T.ceildiv(S, bm), threads=256) as (bx, by):
            A_s = T.alloc_shared((bm, bk), "bfloat16")
            B_s = T.alloc_shared((bk, bn), "bfloat16")
            C_f = T.alloc_fragment((bm, bn), "float32")
            T.annotate_layout({A_s: intent, B_s: intent})
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(S, bk), num_stages=3):
                T.copy(A[by * bm, k * bk], A_s)
                T.copy(B[k * bk, bx * bn], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C[by * bm, bx * bn])

    func, _ = mtl.compile_primfunc(main, f"gemm_lin_{S}", smem_limit(get_arch()))
    return build(func, out_idx=[2], config={"variant": "linear", "S": S},
                 arch_info=get_arch())


def check_errors(rep: Report):
    """M1-8：对 §3.2/§3.4 每条约束各有一个违例用例，须报错并引用 SPEC。"""
    cases = []

    def case(name, fn, expect_kw):
        try:
            fn()
        except Exception as e:
            msg = str(e)
            cases.append((name, expect_kw in msg or "SPEC" in msg, msg[:110]))
            return
        cases.append((name, False, "未报错（静默降级）"))

    def bad_threads():
        @T.prim_func
        def m(A: T.Tensor((64, 64), "float32"), B: T.Tensor((64, 64), "float32")):
            with T.Kernel(1, 1, threads=100) as (bx, by):
                S = T.alloc_shared((64, 64), "float32")
                T.copy(A[0, 0], S)
                T.copy(S, B[0, 0])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    def bad_stages():
        @T.prim_func
        def m(A: T.Tensor((256, 256), "bfloat16"), B: T.Tensor((256, 256), "bfloat16"),
              C: T.Tensor((256, 256), "bfloat16")):
            with T.Kernel(2, 2, threads=128) as (bx, by):
                As = T.alloc_shared((128, 32), "bfloat16")
                Bs = T.alloc_shared((32, 128), "bfloat16")
                Cf = T.alloc_fragment((128, 128), "float32")
                T.clear(Cf)
                for k in T.Pipelined(8, num_stages=7):
                    T.copy(A[by * 128, k * 32], As)
                    T.copy(B[k * 32, bx * 128], Bs)
                    T.gemm(As, Bs, Cf)
                T.copy(Cf, C[by * 128, bx * 128])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    def bad_gemm_tile():
        @T.prim_func
        def m(A: T.Tensor((256, 256), "bfloat16"), B: T.Tensor((256, 256), "bfloat16"),
              C: T.Tensor((256, 256), "bfloat16")):
            with T.Kernel(2, 2, threads=128) as (bx, by):
                As = T.alloc_shared((128, 24), "bfloat16")   # K=24 不是 16 的倍数
                Bs = T.alloc_shared((24, 128), "bfloat16")
                Cf = T.alloc_fragment((128, 128), "float32")
                T.clear(Cf)
                for k in T.Pipelined(8, num_stages=2):
                    T.copy(A[by * 128, k * 24], As)
                    T.copy(B[k * 24, bx * 128], Bs)
                    T.gemm(As, Bs, Cf)
                T.copy(Cf, C[by * 128, bx * 128])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    def bad_pipeline_form():
        @T.prim_func
        def m(A: T.Tensor((256, 256), "bfloat16"), B: T.Tensor((256, 256), "bfloat16"),
              C: T.Tensor((256, 256), "bfloat16")):
            with T.Kernel(2, 2, threads=128) as (bx, by):
                As = T.alloc_shared((128, 32), "bfloat16")
                Bs = T.alloc_shared((32, 128), "bfloat16")
                Cf = T.alloc_fragment((128, 128), "float32")
                T.clear(Cf)
                for k in T.Pipelined(8, num_stages=2):
                    T.copy(A[by * 128, k * 32], As)
                    T.gemm(As, Bs, Cf)               # 计算夹在两个 copy 中间
                    T.copy(B[k * 32, bx * 128], Bs)
                T.copy(Cf, C[by * 128, bx * 128])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    def bad_dtype():
        @T.prim_func
        def m(A: T.Tensor((64, 64), "float64"), B: T.Tensor((64, 64), "float64")):
            with T.Kernel(1, 1, threads=128) as (bx, by):
                S = T.alloc_shared((64, 64), "float64")
                T.copy(A[0, 0], S)
                T.copy(S, B[0, 0])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    def bad_dynamic_alloc():
        n = 128

        @T.prim_func
        def m(A: T.Tensor((256, 256), "float32"), s: T.int32,
              B: T.Tensor((256, 256), "float32")):
            with T.Kernel(2, 2, threads=128) as (bx, by):
                S = T.alloc_shared((s, n), "float32")     # 运行时标量进 alloc shape
                T.copy(A[by * 128, bx * 128], S)
                T.copy(S, B[by * 128, bx * 128])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    def bad_smem():
        @T.prim_func
        def m(A: T.Tensor((1024, 1024), "bfloat16"), B: T.Tensor((1024, 1024), "bfloat16"),
              C: T.Tensor((1024, 1024), "bfloat16")):
            with T.Kernel(4, 4, threads=256) as (bx, by):
                As = T.alloc_shared((256, 128), "bfloat16")
                Bs = T.alloc_shared((128, 256), "bfloat16")
                Cf = T.alloc_fragment((256, 256), "float32")
                T.clear(Cf)
                for k in T.Pipelined(8, num_stages=4):
                    T.copy(A[by * 256, k * 128], As)
                    T.copy(B[k * 128, bx * 256], Bs)
                    T.gemm(As, Bs, Cf)
                T.copy(Cf, C[by * 256, bx * 256])
        mtl.compile_primfunc(m, "e", 99 * 1024)

    case("threads 非 32 倍数（§3.2）", bad_threads, "32")
    case("num_stages 超出 [1,4]（§3.2）", bad_stages, "[1, 4]")
    case("gemm tile 不满足 m16n8k16 整除（§3.2）", bad_gemm_tile, "整除")
    case("Pipelined 循环体形态（§3.2）", bad_pipeline_form, "copy")
    case("不支持的 dtype（§3.4）", bad_dtype, "dtype")
    case("运行时标量进 alloc shape（§3.4）", bad_dynamic_alloc, "§3.4")
    case("shared 预算超限（§5 Pass 6）", bad_smem, "shared")
    ok = all(v for _, v, _ in cases)
    rep.add(Check("M1-8", "编译错误质量：每条约束各一个违例用例，报错并引用 SPEC",
                  ok, f"{sum(v for _, v, _ in cases)}/{len(cases)}"))
    rep.table("M1-8 违例用例", ["约束", "判定", "报错首句"],
              [[n, "✅" if v else "❌", m.replace("|", "/")] for n, v, m in cases])


def check_arch_san_det(rep: Report, quick: bool, skip_san: bool):
    """M1-9：三 arch 编译 + Sanitizer + 确定性。"""
    rows, ok = [], True
    for st in (1, 2, 3, 4):
        for arch in all_target_archs():
            try:
                pf = matmul.mtl_source(4096, 4096, 4096, block_M=128, block_N=128,
                                       block_K=32, num_stages=st, threads=256)
                func, _ = mtl.compile_primfunc(pf, f"m1_{arch}_s{st}",
                                               smem_limit(None, arch))
                cubin = compile_nvrtc(codegen.generate(func)["source"], arch,
                                      f"m1_{arch}_s{st}")
                rows.append([f"num_stages={st}", arch, f"{len(cubin):,} B", "✅"])
            except Exception as e:
                ok = False
                rows.append([f"num_stages={st}", arch, "—",
                             f"❌ {str(e).splitlines()[0][:100]}"])
    rep.add(Check("M1-9.arch", "三 arch 编译 × num_stages∈{1,2,3,4}", ok,
                  f"{len(rows)} 次编译"))
    rep.table("M1-9 三 arch 编译", ["config", "arch", "cubin", "判定"], rows)

    k = matmul(1024, 1024, 1024, dtype="bfloat16")
    a, b = mk(1024, 1024, 1024, "bfloat16", False)
    rep.add(Check("M1-9.det", "确定性：同输入连跑 5 次逐位相同",
                  determinism(lambda: k(a, b), 5)))
    if not skip_san:
        for tool in ("memcheck", "racecheck"):
            r = compute_sanitizer(str(ROOT / "accept" / "_m1_workload.py"), tool,
                                  ["--quick"] if quick else [])
            rep.add(Check(f"M1-9.{tool}", f"compute-sanitizer --tool {tool}",
                          r["ok"], (r.get("reason", "")
                                    or r.get("tail", "")[-200:].replace("\n", " "))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-sanitizer", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    rep = Report("M1")
    print(f"== M1 验收 ==  {get_arch().describe()}\n")
    steps = [
        ("g4", lambda: check_g4(rep)),
        ("grid", lambda: check_grid(rep, args.quick)),
        ("oob", lambda: check_oob(rep)),
        ("units", lambda: check_units(rep)),
        ("inv", lambda: check_invariants(rep)),
        ("perf", lambda: check_perf_square(rep)),
        ("model", lambda: check_perf_model(rep, args.quick)),
        ("ncu", lambda: check_bank_conflict(rep)),
        ("err", lambda: check_errors(rep)),
        ("arch", lambda: check_arch_san_det(rep, args.quick, args.skip_sanitizer)),
    ]
    for name, fn in steps:
        if args.only and name not in args.only.split(","):
            continue
        try:
            fn()
        except Exception as e:
            traceback.print_exc()
            rep.add(Check(f"M1-{name}", f"步骤 {name} 抛出异常", False,
                          f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"))

    path = rep.write()
    print(f"\n报告：{path}.md / .json")
    print("结论：" + ("M1 全项通过" if rep.all_passed else "M1 未通过"))
    return 0 if rep.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
