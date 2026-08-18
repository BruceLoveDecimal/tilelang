"""M0「直通闭环」一键验收（SPEC §10.1）。

    python -m accept.m0            # 或 python accept/m0.py

核对项 M0-0 … M0-5，全项 pass 才算里程碑通过；报告写入 reports/。
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from accept.protocol import (Check, Report, bench, compare, determinism,  # noqa: E402
                             compute_sanitizer, numeric, tflops)
from mtl import tune                                            # noqa: E402
from mtl.jit import (cache_stats, compile_nvrtc,                # noqa: E402
                     reset_cache_stats)
from mtl.arch import all_target_archs, get_arch, smem_limit     # noqa: E402
from mtl.codegen import generate                                # noqa: E402
from mtl.handbuilt import (GemmConfig, build_gemm, compile_gemm,  # noqa: E402
                           configs_for)

SQUARES = [1024, 2048, 4096, 8192]


# 固定种子：数值门的判定必须可复现，否则「这次过了」说明不了问题
torch.manual_seed(20260818)


def make_inputs(M, N, K, dtype):
    td = getattr(torch, dtype)
    a = torch.randn(M, K, device="cuda", dtype=td) / (K ** 0.25)
    b = torch.randn(K, N, device="cuda", dtype=td) / (K ** 0.25)
    return a, b


# ---------------------------------------------------------------------------
def check_env(rep: Report):
    """M0-0：环境就绪（§14）。复用 accept/env_probe.py 的八项核对。"""
    from accept import env_probe
    r = env_probe.build_report()
    checks = env_probe.evaluate_checks(r)
    rt = baseline_runtime_check()
    checks.append(rt)
    # M0-0.h 用主环境的 pip 列表判断，看不到装在独立 venv 里的 vLLM（它固定的
    # torch 版本与主环境冲突，必须分装）。以 M0-0.i 的**实跑**结果为准补正。
    for c in checks:
        if c["id"] == "M0-0.h" and c["status"] == "fail":
            det = dict(c.get("detail") or {})
            if not det.get("vllm") and str(rt["detail"].get("vllm", "")).startswith("0."):
                det["vllm"] = rt["detail"]["vllm"] + "（独立 venv，见 M0-0.i）"
                c["detail"] = det
                if all(det.get(n) for n in ("flash-attn", "flashinfer-python", "vllm")):
                    c["status"] = "pass"
    bad = [c for c in checks if c.get("status") == "fail"]
    skipped = [c for c in checks if c.get("status") == "skipped"]
    detail = f"{len(checks) - len(bad) - len(skipped)}/{len(checks)} 通过"
    if bad:
        detail += "；失败：" + ", ".join(c["id"] for c in bad)
    if skipped:
        detail += "；未执行：" + ", ".join(c["id"] for c in skipped)
    rep.add(Check("M0-0", "环境就绪（§14）：三 arch 编译 / torch SASS / ncu 计数器 "
                          "/ 基线库 sm_120 可用性", not bad and not skipped, detail,
                  dict(sub=checks)))
    rep.table("M0-0 环境核对项", ["#", "核对项", "判定", "说明"],
              [[c["id"], c.get("desc", ""), c["status"],
                str(c.get("detail", ""))[:200].replace("|", "/")] for c in checks])


def baseline_runtime_check() -> dict:
    """M0-0.i：基线库在 sm_120 上**跑通**（wheel 里有 SASS 只证明「编过」）。

    SPEC §14.3 要求这个确认在 M0 期间完成，因为 M2/M3 的性能门依赖它们；等到
    验收当天才发现某个基线跑不起来，就只能临时换替补基线，性能数据也不可比。
    """
    out, ok = {}, True
    try:
        import flash_attn
        from flash_attn import flash_attn_func
        q = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        r = flash_attn_func(q, q, q, causal=True)
        out["flash-attn"] = f"{flash_attn.__version__} 跑通 {tuple(r.shape)}"
    except Exception as e:
        ok = False
        out["flash-attn"] = f"失败：{type(e).__name__}: {str(e)[:120]}"
    try:
        import flashinfer
        q = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        kc = torch.randn(128, 4, 64, device="cuda", dtype=torch.bfloat16)
        vc = torch.randn(128, 4, 64, device="cuda", dtype=torch.bfloat16)
        r = flashinfer.single_decode_with_kv_cache(q, kc, vc)
        out["flashinfer"] = f"{flashinfer.__version__} 跑通 {tuple(r.shape)}"
    except Exception as e:
        ok = False
        out["flashinfer"] = f"失败：{type(e).__name__}: {str(e)[:120]}"
    try:
        import subprocess as _sp
        r = _sp.run(["/root/autodl-tmp/mtl-env/venv-vllm/bin/python", "-c",
                     "import vllm; print(vllm.__version__)"],
                    capture_output=True, text=True, timeout=120)
        out["vllm"] = (r.stdout.strip() or r.stderr.strip()[:120])
        if r.returncode != 0:
            ok = False
    except Exception as e:
        ok = False
        out["vllm"] = f"失败：{type(e).__name__}"
    return dict(id="M0-0.i", desc="基线库在 sm_120 上实跑（非仅编过）",
                status="pass" if ok else "fail", detail=out)


def check_correctness(rep: Report, dtypes, kernels):
    """M0-1：bf16 与 fp16 GEMM，方阵 {1024,2048,4096,8192}³（整除形状）。"""
    rows, ok_all = [], True
    for dt in dtypes:
        for S in SQUARES:
            a, b = make_inputs(S, S, S, dt)
            k = kernels[(dt, S)]
            got = k(a, b)
            ref = (a.float() @ b.float())
            same = torch.matmul(a, b)
            nr = numeric(got, ref, "gemm", also_same_dtype=same)
            ok_all &= nr.ok
            rows.append([dt, f"{S}³", f"{nr.cos:.6f}", f"{nr.max_abs:.3e}",
                         "✅" if nr.ok else f"❌ {nr.detail[:80]}"])
    rep.add(Check("M0-1", "正确性：bf16/fp16 方阵 {1024,2048,4096,8192}³",
                  ok_all, f"{len(rows)} 个用例"))
    rep.table("M0-1 数值", ["dtype", "shape", "cos_sim", "max_abs", "判定"], rows)


def check_perf(rep: Report, dtype, kernels, threshold=0.80):
    """M0-2：4096³ bf16 于主力卡 ≥ 80% cuBLAS。"""
    rows, gate = [], None
    for S in SQUARES:
        a, b = make_inputs(S, S, S, dtype)
        k = kernels[(dtype, S)]
        tm, tb, ratio = compare(lambda: k(a, b), lambda: torch.matmul(a, b))
        flop = 2.0 * S * S * S
        rows.append([f"{S}³", f"{tm.p50:.4f}", f"{tm.p90:.4f}", f"{tb.p50:.4f}",
                     f"{tflops(flop, tm.p50):.1f}", f"{tflops(flop, tb.p50):.1f}",
                     f"{ratio * 100:.1f}%"])
        if S == 4096:
            gate = ratio
    ok = gate is not None and gate >= threshold
    rep.add(Check("M0-2", f"性能：4096³ bf16 ≥ {threshold:.0%} cuBLAS", ok,
                  f"实测 {gate * 100:.1f}%" if gate else "未测"))
    rep.table("M0-2 性能（背靠背，CUDA events，P50/P90）",
              ["shape", "mini P50(ms)", "mini P90", "cuBLAS P50(ms)",
               "mini TFLOPS", "cuBLAS TFLOPS", "比值"], rows)


def check_three_arch(rep: Report, dtypes):
    """M0-3：全部模板 + 生成源码经 NVRTC 以 sm_89/90/120 各编译，零错误零警告。"""
    rows, ok_all = [], True
    for dt in dtypes:
        for arch in all_target_archs():
            func = build_gemm(4096, 4096, 4096, dt, cfg=GemmConfig(),
                              smem_limit=smem_limit(None, arch),
                              name=f"probe_{dt}_{arch}")
            src = generate(func)["source"]
            try:
                cubin = compile_nvrtc(src, arch, f"probe_{dt}_{arch}")
                rows.append([dt, arch, f"{len(cubin):,} B", "✅"])
            except Exception as e:
                ok_all = False
                rows.append([dt, arch, "—", f"❌ {str(e).splitlines()[0][:120]}"])
    rep.add(Check("M0-3", "三 arch 编译（NVRTC，sm_89/90/120，零错误零警告）",
                  ok_all, f"{len(rows)} 次编译"))
    rep.table("M0-3 三 arch 编译", ["dtype", "arch", "cubin", "判定"], rows)


def check_sanitizer(rep: Report, quick: bool):
    """M0-4：Sanitizer + 确定性（对 M0-1 集合）。"""
    script = str(ROOT / "accept" / "_m0_workload.py")
    res = {}
    for tool in ("memcheck", "racecheck"):
        res[tool] = compute_sanitizer(script, tool, ["--quick"] if quick else [])
        rep.add(Check(f"M0-4.{tool}", f"compute-sanitizer --tool {tool}",
                      res[tool]["ok"],
                      res[tool].get("reason", "") or
                      res[tool].get("tail", "")[-200:].replace("\n", " ")))
    a, b = make_inputs(2048, 2048, 2048, "bfloat16")
    k = compile_gemm(2048, 2048, 2048, "bfloat16")
    det = determinism(lambda: k(a, b), 5)
    rep.add(Check("M0-4.det", "确定性：同输入连跑 5 次逐位相同", det))


def check_cache(rep: Report):
    """M0-5：缓存闭环——新进程重跑 M0-2，命中磁盘缓存、零重编译。"""
    r = subprocess.run([sys.executable, "-c", CACHE_PROBE], capture_output=True,
                       text=True, cwd=str(ROOT))
    out = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
    ok = out[0].startswith("HIT")
    rep.add(Check("M0-5", "缓存闭环：新进程重跑，命中磁盘缓存、零重编译", ok,
                  out[0][:200]))


CACHE_PROBE = """
import sys; sys.path.insert(0, '.')
from mtl.jit import cache_stats, reset_cache_stats
from mtl.handbuilt import compile_gemm
reset_cache_stats()
compile_gemm(4096, 4096, 4096, 'bfloat16')
s = cache_stats()
print(('HIT' if s['disk_hits'] >= 1 and s['disk_misses'] == 0 else 'MISS'), s)
"""


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="按 §7 逐 config 实测取最优")
    ap.add_argument("--quick", action="store_true", help="缩小形状集（冒烟用）")
    ap.add_argument("--skip-sanitizer", action="store_true")
    args = ap.parse_args()

    global SQUARES
    if args.quick:
        SQUARES = [1024, 2048]

    rep = Report("M0")
    print(f"== M0 验收 ==  {get_arch().describe()}\n")

    check_env(rep)

    dtypes = ["bfloat16", "float16"]
    kernels = {}
    ai = get_arch()
    for dt in dtypes:
        for S in SQUARES:
            if args.tune:
                a, b = make_inputs(S, S, S, dt)
                k, cfg, _ = tune.autotune(
                    f"gemm/{dt}/{S}x{S}x{S}/tb0", configs_for(ai.arch, S), ai,
                    build=lambda c: compile_gemm(S, S, S, dt, cfg=c),
                    measure=lambda kern, c: bench(lambda: kern(a, b), 5, 20).p50)
            else:
                k = compile_gemm(S, S, S, dt)
            kernels[(dt, S)] = k

    check_correctness(rep, dtypes, kernels)
    check_perf(rep, "bfloat16", kernels)
    check_three_arch(rep, dtypes)
    if not args.skip_sanitizer:
        check_sanitizer(rep, args.quick)
    check_cache(rep)

    path = rep.write()
    print(f"\n报告：{path}.md / .json")
    print("结论：" + ("M0 全项通过" if rep.all_passed else "M0 未通过"))
    return 0 if rep.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
