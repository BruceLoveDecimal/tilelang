"""M2「Attention」一键验收（SPEC §10.3）。

    python accept/m2.py [--quick] [--skip-sanitizer]
"""

from __future__ import annotations

import argparse
import itertools
import math
import pathlib
import sys
import traceback

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from accept.protocol import (Check, Report, bench, compare,  # noqa: E402
                             compute_sanitizer, determinism, numeric)
import mtl                                                   # noqa: E402
from mtl import codegen                                      # noqa: E402
from mtl.arch import all_target_archs, get_arch, smem_limit  # noqa: E402
from mtl.jit import compile_nvrtc                            # noqa: E402
from kernels.decode import gqa_decode, pick_num_split        # noqa: E402
from kernels.flash_attn import fa2_prefill                   # noqa: E402


# ---------------------------------------------------------------------------
# 参考实现：torch fp32（SPEC §10.0 数值判定协议）
# ---------------------------------------------------------------------------
def ref_prefill(q, k, v, causal: bool):
    """torch fp32 参考，**逐 (batch, head) 计算**。

    一次性物化 B×Hq×S×S 的 fp32 注意力矩阵在 B=8、S=4096 时是 6.4 GB，直接把
    进程打掉；参考实现的内存行为不该反过来限制被测形状的覆盖面，故这里按头拆开。
    """
    B, S, Hq, D = q.shape
    Hkv = k.shape[2]
    G = Hq // Hkv
    out = torch.empty(B, S, Hq, D, device=q.device, dtype=torch.float32)
    mask = (torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), 1)
            if causal else None)
    for b in range(B):
        for h in range(Hq):
            qq = q[b, :, h].float()                       # S,D
            kk = k[b, :, h // G].float()
            vv = v[b, :, h // G].float()
            att = (qq @ kk.t()) / math.sqrt(D)
            if mask is not None:
                att = att.masked_fill(mask, float("-inf"))
            out[b, :, h] = torch.softmax(att, dim=-1) @ vv
            del att
    return out


def ref_decode(q, kc, vc, seqlens):
    B, Hq, D = q.shape
    Hkv = kc.shape[2]
    G = Hq // Hkv
    out = torch.zeros(B, Hq, D, device=q.device, dtype=torch.float32)
    for b in range(B):
        n = int(seqlens[b])
        kk = kc[b, :n].float().permute(1, 0, 2).repeat_interleave(G, dim=0)
        vv = vc[b, :n].float().permute(1, 0, 2).repeat_interleave(G, dim=0)
        att = (q[b].float().unsqueeze(1) @ kk.transpose(-1, -2)).squeeze(1)
        att = att / math.sqrt(D)
        p = torch.softmax(att, dim=-1)
        out[b] = (p.unsqueeze(1) @ vv).squeeze(1)
    return out


# 固定种子：数值门的判定必须可复现，否则「这次过了」说明不了问题
torch.manual_seed(20260818)


def mk_qkv(B, S, Hq, Hkv, D, dtype=torch.bfloat16):
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=dtype) / 3
    k = torch.randn(B, S, Hkv, D, device="cuda", dtype=dtype) / 3
    v = torch.randn(B, S, Hkv, D, device="cuda", dtype=dtype) / 3
    return q, k, v


# ---------------------------------------------------------------------------
def check_prefill_correct(rep: Report, quick: bool):
    """M2-1：S × D × causal × 头配比 × B 的全组合（含 S 非 block 整除的尾块）。"""
    Ss = [128, 512] if quick else [128, 512, 1024, 4096]
    Ds = [128] if quick else [64, 128]
    Bs = [1] if quick else [1, 8]
    heads = [(12, 2)] if quick else [(8, 8), (12, 2)]     # MHA 与 GQA 12:2
    rows, fails, n = [], [], 0
    tails = [] if quick else [(129, 12, 2, 128, True), (1000, 12, 2, 128, True),
                              (513, 8, 8, 64, False)]
    combos = [(S, D, c, hq, hkv, B) for S in Ss for D in Ds for c in (True, False)
              for (hq, hkv) in heads for B in Bs]
    combos += [(S, D, c, hq, hkv, 1) for (S, hq, hkv, D, c) in tails]
    for (S, D, causal, Hq, Hkv, B) in combos:
        n += 1
        try:
            # 正确性网格不调优：逐形状实测 config 只对性能门有意义
            k = fa2_prefill(B, S, Hq, Hkv, D, causal=causal, _tune=False)
            q, kk, vv = mk_qkv(B, S, Hq, Hkv, D)
            got = k(q, kk, vv)
            nr = numeric(got, ref_prefill(q, kk, vv, causal), "attention")
            rows.append([f"B{B} S{S} D{D} {Hq}:{Hkv}", "causal" if causal else "full",
                         f"{nr.cos:.6f}", f"{nr.max_abs:.3e}",
                         "✅" if nr.ok else "❌"])
            if not nr.ok:
                fails.append(f"B{B} S{S} D{D} {Hq}:{Hkv} causal={causal} {nr!r}")
        except Exception as e:
            fails.append(f"B{B} S{S} D{D} {Hq}:{Hkv} causal={causal} "
                         f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")
            rows.append([f"B{B} S{S} D{D} {Hq}:{Hkv}", str(causal), "—", "—", "❌"])
        finally:
            torch.cuda.empty_cache()
    rep.add(Check("M2-1", "prefill 正确性：S×D×causal×头配比×B（含非整除尾块）",
                  not fails, f"{n - len(fails)}/{n} 通过"
                  + ("；例：" + fails[0] if fails else "")))
    rep.table("M2-1 prefill 数值", ["形状", "模式", "cos_sim", "max_abs", "判定"], rows)


def check_decode_correct(rep: Report, quick: bool):
    """M2-2 / M2-3：decode 正确性与 split 自洽。"""
    B, Hq, Hkv, D = (1, 12, 2, 128) if quick else (4, 12, 2, 128)
    S_max = 1024 if quick else 4096
    splits = [1, 4] if quick else [1, 4, 16]
    torch.manual_seed(0)
    q = torch.randn(B, Hq, D, device="cuda", dtype=torch.bfloat16) / 3
    kc = torch.randn(B, S_max, Hkv, D, device="cuda", dtype=torch.bfloat16) / 3
    vc = torch.randn(B, S_max, Hkv, D, device="cuda", dtype=torch.bfloat16) / 3
    seq = torch.randint(1, S_max + 1, (B,), device="cuda", dtype=torch.int32)
    seq[0] = 1                       # 边界：最短
    seq[-1] = S_max                  # 边界：最长
    ref = ref_decode(q, kc, vc, seq.cpu())

    rows, fails, outs = [], [], {}
    for ns in splits:
        try:
            k = gqa_decode(B, S_max, Hq, Hkv, D, num_split=ns, _tune=False)
            _, _, out = k(q, kc, vc, seq)
            outs[ns] = out.float()
            nr = numeric(out, ref, "attention")
            rows.append([f"num_split={ns}", f"{nr.cos:.6f}", f"{nr.max_abs:.3e}",
                         "✅" if nr.ok else "❌"])
            if not nr.ok:
                fails.append(f"num_split={ns} {nr!r}")
        except Exception as e:
            fails.append(f"num_split={ns} {type(e).__name__}: "
                         f"{str(e).splitlines()[0][:130]}")
            rows.append([f"num_split={ns}", "—", "—", "❌"])
    rep.add(Check("M2-2", "decode 正确性：cache_seqlens 随机（含边界 1 与 S_max）"
                          " × num_split", not fails,
                  f"{len(splits) - len(fails)}/{len(splits)}"
                  + ("；例：" + fails[0] if fails else "")))
    rep.table("M2-2 decode 数值", ["config", "cos_sim", "max_abs", "判定"], rows)

    # M2-3：split 自洽——LSE combine 正确性的独立证据
    if 1 in outs and len(outs) > 1:
        bad = []
        for ns, o in outs.items():
            if ns == 1:
                continue
            try:
                torch.testing.assert_close(o, outs[1], rtol=5e-3, atol=5e-3)
            except AssertionError as e:
                bad.append(f"num_split={ns}: {str(e).splitlines()[0][:120]}")
        rep.add(Check("M2-3", "split 自洽：num_split=1 与 {4,16} 的输出一致"
                              "（rtol/atol 5e-3）", not bad, "; ".join(bad) or "一致"))
    else:
        rep.add(Check("M2-3", "split 自洽", False, "缺少可比较的 num_split 结果"))


def check_prefill_perf(rep: Report):
    """M2-4：主力卡 S=4096, D=128, causal, Qwen 头配比 ≥ 85% flash-attn 2。"""
    B, S, Hq, Hkv, D = 1, 4096, 12, 2, 128
    try:
        from flash_attn import flash_attn_func
        base_name = "flash-attn 2"
    except Exception:
        flash_attn_func = None
        base_name = "torch SDPA(flash 后端) 替补"
    k = fa2_prefill(B, S, Hq, Hkv, D, causal=True)
    q, kk, vv = mk_qkv(B, S, Hq, Hkv, D)
    if flash_attn_func is not None:
        base = lambda: flash_attn_func(q, kk, vv, causal=True)
    else:
        qq = q.permute(0, 2, 1, 3)
        kk2 = kk.permute(0, 2, 1, 3).repeat_interleave(Hq // Hkv, 1)
        vv2 = vv.permute(0, 2, 1, 3).repeat_interleave(Hq // Hkv, 1)
        base = lambda: torch.nn.functional.scaled_dot_product_attention(
            qq, kk2, vv2, is_causal=True)
    tm, tb, ratio = compare(lambda: k(q, kk, vv), base)
    rep.add(Check("M2-4", f"prefill 性能：S=4096 D=128 causal GQA12:2 ≥ 85% {base_name}",
                  ratio >= 0.85,
                  f"mini {tm.p50:.4f}ms / 基线 {tb.p50:.4f}ms = {ratio * 100:.1f}%"))
    rep.table("M2-4 prefill 性能", ["shape", "mini P50(ms)", "mini P90",
                                   f"{base_name} P50(ms)", "比值"],
              [[f"B1 S4096 D128 12:2 causal", f"{tm.p50:.4f}", f"{tm.p90:.4f}",
                f"{tb.p50:.4f}", f"{ratio * 100:.1f}%"]])


def _tuned_decode(B, S_max, Hq, Hkv, D, q, kc, vc, seq):
    from mtl import tune as tunemod
    center = pick_num_split(B, Hkv, S_max)
    cands = []
    for ns in sorted({1, 2, 4, 8, 16, 32, 64, 128, center, center // 2,
                      max(1, center * 2)}):
        if ns > max(1, S_max // 32):
            continue
        for bn, th in ((64, 128), (128, 128), (64, 64)):
            cands.append((ns, bn, th))
    k, cfg, ms = tunemod.autotune(
        f"decode/{Hq}:{Hkv}/D{D}/S{S_max}/B{B}", cands, get_arch(),
        build=lambda c: gqa_decode(B, S_max, Hq, Hkv, D, num_split=c[0],
                                   block_N=c[1], threads=c[2], _tune=False),
        measure=lambda kern, c: bench(lambda: kern(q, kc, vc, seq), 5, 20).p50,
        reuse=False)
    return k


def check_decode_perf(rep: Report, quick: bool):
    """M2-5：主力卡 S_max ∈ {4k,16k}, B ∈ {1,8,32} ≥ 80% FlashInfer。

    一处实测得来的约束：FlashInfer 0.6.17 的 decode 路径**不支持 group_size=6**
    （报 `Unsupported group_size`），而 Qwen2.5-1.5B 恰好是 12:2 = 6。实测它支持
    1/2/3/4/8。故：

    * **主判据**用 FlashInfer 支持的 16:2（group 8）测——SPEC 的 M2-5 只规定了
      S_max 与 B，没有钉死头配比，这样判据仍是「vs FlashInfer」；
    * Qwen 的真实 12:2 另用 flash-attn 的 `flash_attn_with_kvcache` 作**替补基线**
      单独出一张表，按 §10.0「某基线不支持时以替补并注明」处理。
    """
    try:
        import flashinfer
    except Exception:
        rep.add(Check("M2-5", "decode 性能 ≥ 80% FlashInfer", False,
                      "FlashInfer 未安装/不可用"))
        return
    D = 128
    smaxes = [4096] if quick else [4096, 16384]
    bs = [1, 8] if quick else [1, 8, 32]

    def run_family(Hq, Hkv, base_of, label):
        rows, bad = [], []
        for S_max in smaxes:
            for B in bs:
                try:
                    q = torch.randn(B, Hq, D, device="cuda", dtype=torch.bfloat16) / 3
                    kc = torch.randn(B, S_max, Hkv, D, device="cuda",
                                     dtype=torch.bfloat16) / 3
                    vc = torch.randn(B, S_max, Hkv, D, device="cuda",
                                     dtype=torch.bfloat16) / 3
                    seq = torch.full((B,), S_max, device="cuda", dtype=torch.int32)
                    # split 数与 block_N 由**实测**决定（SPEC §7：逐个编译实测
                    # 取最优，选择按 (arch, GPU 型号) 落盘）。启发式只用来给候选
                    # 集定中心——B=1 时 grid 只有 num_split×Hkv 个 block，取值差
                    # 一档，性能差一倍。
                    k = _tuned_decode(B, S_max, Hq, Hkv, D, q, kc, vc, seq)
                    base = base_of(q, kc, vc, seq)
                    if base is None:
                        raise RuntimeError("基线不可用")
                    tm, tb, ratio = compare(lambda: k(q, kc, vc, seq), base, 10, 50)
                    good = ratio >= 0.80
                    rows.append([f"S_max={S_max} B={B}", f"{tm.p50:.4f}",
                                 f"{tb.p50:.4f}", f"{ratio * 100:.1f}%",
                                 "✅" if good else "❌"])
                    if not good:
                        bad.append(f"S_max={S_max} B={B}: {ratio * 100:.1f}%")
                except Exception as e:
                    bad.append(f"S_max={S_max} B={B}: {type(e).__name__}: "
                               f"{str(e).splitlines()[-1][:90]}")
                    rows.append([f"S_max={S_max} B={B}", "—", "—", "—", "❌"])
                finally:
                    torch.cuda.empty_cache()
        rep.table(f"M2-5 decode 性能（{label}）",
                  ["config", "mini P50(ms)", "基线 P50(ms)", "比值", "判定"], rows)
        return rows, bad

    def fi_base(q, kc, vc, seq):
        return lambda: torch.stack([flashinfer.single_decode_with_kv_cache(
            q[b], kc[b].contiguous(), vc[b].contiguous()) for b in range(q.shape[0])])

    rows, bad = run_family(16, 2, fi_base, "vs FlashInfer，头配比 16:2 (group 8)")
    rep.add(Check("M2-5", "decode 性能：S_max∈{4k,16k} × B∈{1,8,32} ≥ 80% FlashInfer"
                          "（16:2；FlashInfer 不支持 Qwen 的 group_size=6）",
                  not bad, f"{len(rows) - len(bad)}/{len(rows)} 达标"
                  + ("；未达：" + ", ".join(bad[:4]) if bad else "")))

    # Qwen 真实配比：替补基线
    try:
        from flash_attn import flash_attn_with_kvcache

        def fa_base(q, kc, vc, seq):
            qq = q.unsqueeze(1)                       # B,1,Hq,D
            return lambda: flash_attn_with_kvcache(qq, kc, vc, cache_seqlens=seq)

        rows2, bad2 = run_family(12, 2, fa_base,
                                 "Qwen 真实配比 12:2，替补基线 flash-attn kvcache")
        rep.add(Check("M2-5.qwen", "decode 性能（Qwen 12:2，替补基线 flash-attn）",
                      not bad2, f"{len(rows2) - len(bad2)}/{len(rows2)} 达标"
                      + ("；未达：" + ", ".join(bad2[:4]) if bad2 else "")))
    except Exception as e:
        rep.add(Check("M2-5.qwen", "decode 性能（Qwen 12:2，替补基线）", False,
                      f"替补基线不可用：{type(e).__name__}: {str(e)[:120]}"))


def check_sm89(rep: Report):
    """M2-6：sm_89 实卡一致性。"""
    ai = get_arch()
    if ai.arch == "sm_89":
        rep.add(Check("M2-6", "sm_89 实卡数值一致性", None,
                      "当前就在 sm_89 上；M2-1/M2-2 的结果即是"))
        return
    rep.add(Check("M2-6", "sm_89 实卡数值一致性（4090 复跑 M2-1/M2-2 抽样）", False,
                  "**未执行：手上没有 sm_89 实卡**。SPEC §10.0 规定 M2 起加 4090，"
                  "此项无硬件即无法判定，按 §10.0「不存在口头豁免」记为未通过。"
                  "三 arch 编译（M2-7）已覆盖 sm_89 的编译期一致性，但不能替代实卡"
                  "数值验证。"))


def check_arch_san_det(rep: Report, quick: bool, skip_san: bool):
    """M2-7：三 arch 编译 + Sanitizer（racecheck 重点）+ 确定性。"""
    rows, ok = [], True
    for arch in all_target_archs():
        for tag, mkpf in (
            ("prefill", lambda: fa2_prefill.mtl_source(1, 4096, 12, 2, 128,
                                                       causal=True, block_M=64,
                                                       block_N=64, num_stages=2,
                                                       threads=128)),
            ("decode", lambda: gqa_decode.mtl_source(1, 4096, 12, 2, 128,
                                                     num_split=4, block_N=64,
                                                     threads=128)),
        ):
            try:
                func, _ = mtl.compile_primfunc(mkpf(), f"{tag}_{arch}",
                                               smem_limit(None, arch))
                cubin = compile_nvrtc(codegen.generate(func)["source"], arch,
                                      f"{tag}_{arch}")
                rows.append([tag, arch, f"{len(cubin):,} B", "✅"])
            except Exception as e:
                ok = False
                rows.append([tag, arch, "—", f"❌ {str(e).splitlines()[0][:110]}"])
    rep.add(Check("M2-7.arch", "三 arch 编译（prefill + decode）", ok,
                  f"{len(rows)} 次编译"))
    rep.table("M2-7 三 arch 编译", ["kernel", "arch", "cubin", "判定"], rows)

    B, S, Hq, Hkv, D = 1, 1024, 12, 2, 128
    k = fa2_prefill(B, S, Hq, Hkv, D, causal=True)
    q, kk, vv = mk_qkv(B, S, Hq, Hkv, D)
    rep.add(Check("M2-7.det", "确定性：prefill 同输入连跑 5 次逐位相同",
                  determinism(lambda: k(q, kk, vv), 5)))

    if not skip_san:
        for tool in ("memcheck", "racecheck"):
            r = compute_sanitizer(str(ROOT / "accept" / "_m2_workload.py"), tool,
                                  ["--quick"] if quick else [], timeout=3600)
            rep.add(Check(f"M2-7.{tool}", f"compute-sanitizer --tool {tool}"
                          + ("（重点覆盖 pipeline×softmax 交叠）"
                             if tool == "racecheck" else ""),
                          r["ok"], (r.get("reason", "")
                                    or r.get("tail", "")[-220:].replace("\n", " "))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-sanitizer", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    rep = Report("M2")
    print(f"== M2 验收 ==  {get_arch().describe()}\n")
    steps = [
        ("prefill", lambda: check_prefill_correct(rep, args.quick)),
        ("decode", lambda: check_decode_correct(rep, args.quick)),
        ("perf_pre", lambda: check_prefill_perf(rep)),
        ("perf_dec", lambda: check_decode_perf(rep, args.quick)),
        ("sm89", lambda: check_sm89(rep)),
        ("arch", lambda: check_arch_san_det(rep, args.quick, args.skip_sanitizer)),
    ]
    for name, fn in steps:
        if args.only and name not in args.only.split(","):
            continue
        try:
            fn()
        except Exception as e:
            traceback.print_exc()
            rep.add(Check(f"M2-{name}", f"步骤 {name} 抛出异常", False,
                          f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"))
    path = rep.write()
    print(f"\n报告：{path}.md / .json")
    print("结论：" + ("M2 全项通过" if rep.all_passed else "M2 未通过"))
    return 0 if rep.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
