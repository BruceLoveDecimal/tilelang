"""M3「端到端」验收（SPEC §10.4）。

    python accept/m3.py [--model PATH] [--quick] [--skip-sanitizer]

**前置条件未满足**：SPEC §10.4 规定 M3 的前置是「H20 与 RTX Pro 6000 的窗口预约
到位，且在两卡上各重跑一次调优」，缺一不可。手上只有 RTX 5090，故 M3 在形式上
**不能宣告开始**。本脚本跑的是「在主力卡上能验的那部分」，用于把风险前移；
M3-4（G1 分架构性能表）与四卡验收留空，由报告如实登记。
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time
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
from kernels.elementwise import add_residual, silu_mul       # noqa: E402
from kernels.rmsnorm import rmsnorm, rmsnorm_residual        # noqa: E402
from kernels.rope import rope_and_append, rope_decode        # noqa: E402

torch.manual_seed(20260821)
DEFAULT_MODEL = "/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct"
BF = torch.bfloat16


# ---------------------------------------------------------------------------
# 参考实现（torch fp32）
# ---------------------------------------------------------------------------
def ref_rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w.float()


def ref_silu_mul(gu, I):
    g, u = gu[:, :I].float(), gu[:, I:].float()
    return torch.nn.functional.silu(g) * u


def ref_rope(x, cos, sin, positions):
    """HF Qwen2 的 half-rotate 形式。x: (..., S, H, D)，cos/sin: (S, D)。"""
    D = x.shape[-1]
    h = D // 2
    xf = x.float()
    rot = torch.cat([-xf[..., h:], xf[..., :h]], dim=-1)
    c = cos[positions].unsqueeze(-2)
    s = sin[positions].unsqueeze(-2)
    return xf * c + rot * s


# ---------------------------------------------------------------------------
def check_prereq(rep: Report):
    ai = get_arch()
    rep.add(Check("M3-0", "前置条件：H20 + RTX Pro 6000 窗口到位，且两卡各重跑调优",
                  False,
                  f"**未满足**：当前只有 {ai.name}（{ai.arch}）。SPEC §10.4 明确"
                  "「缺一不可，未满足 = M3 不能开始」，故本次运行不构成 M3 验收，"
                  "只是把能在主力卡上验的部分前移。"))


def check_kernels(rep: Report, quick: bool):
    """M3-1：K4–K7 逐 kernel 正确性。"""
    rows, fails = [], []

    def rec(name, ok, detail):
        rows.append([name, "✅" if ok else "❌", detail])
        if not ok:
            fails.append(name)

    Ns = [1536] if quick else [1536, 1500]          # 1500 覆盖非整除尾块
    for N in Ns:
        for M in ([64] if quick else [64, 2048]):
            try:
                x = torch.randn(M, N, device="cuda", dtype=BF) / 3
                w = torch.randn(N, device="cuda", dtype=BF)
                got = rmsnorm(M, N, _tune=False)(x, w)
                nr = numeric(got, ref_rmsnorm(x, w), "norm")
                rec(f"K4 rmsnorm {M}x{N}", nr.ok, repr(nr))
            except Exception as e:
                rec(f"K4 rmsnorm {M}x{N}", False,
                    f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")

    try:
        M, N = 256, 1536
        x = torch.randn(M, N, device="cuda", dtype=BF) / 3
        r = torch.randn(M, N, device="cuda", dtype=BF) / 3
        w = torch.randn(N, device="cuda", dtype=BF)
        h, y = rmsnorm_residual(M, N, _tune=False)(x, r, w)
        ok_h = numeric(h, (x.float() + r.float()), "elementwise")
        ok_y = numeric(y, ref_rmsnorm((x.float() + r.float()).to(BF), w), "norm")
        rec("K4 rmsnorm+residual (h)", ok_h.ok, repr(ok_h))
        rec("K4 rmsnorm+residual (y)", ok_y.ok, repr(ok_y))
    except Exception as e:
        rec("K4 rmsnorm+residual", False,
            f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")

    try:
        M, I = 256, 8960
        gu = torch.randn(M, 2 * I, device="cuda", dtype=BF) / 3
        got = silu_mul(M, I, _tune=False)(gu)
        nr = numeric(got, ref_silu_mul(gu, I), "elementwise")
        rec(f"K6 silu_mul {M}x{I}", nr.ok, repr(nr))
    except Exception as e:
        rec("K6 silu_mul", False, f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")

    try:
        M, N = 2048, 1536
        x = torch.randn(M, N, device="cuda", dtype=BF)
        r = torch.randn(M, N, device="cuda", dtype=BF)
        got = add_residual(M, N, _tune=False)(x, r)
        nr = numeric(got, x.float() + r.float(), "elementwise")
        rec(f"K7 add_residual {M}x{N}", nr.ok, repr(nr))
    except Exception as e:
        rec("K7 add_residual", False,
            f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")

    # K5：RoPE 本身 + KV cache 写入位置的专项
    try:
        B, S, S_max, Hq, Hkv, D = 2, 16, 128, 12, 2, 128
        q = torch.randn(B, S, Hq, D, device="cuda", dtype=BF) / 3
        k = torch.randn(B, S, Hkv, D, device="cuda", dtype=BF) / 3
        v = torch.randn(B, S, Hkv, D, device="cuda", dtype=BF) / 3
        inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device="cuda").float() / D))
        t = torch.arange(S_max, device="cuda").float()
        fr = torch.outer(t, inv)
        emb = torch.cat([fr, fr], dim=-1)
        cos, sin = emb.cos().contiguous(), emb.sin().contiguous()
        kc = torch.zeros(B, S_max, Hkv, D, device="cuda", dtype=BF)
        vc = torch.zeros(B, S_max, Hkv, D, device="cuda", dtype=BF)
        qo = rope_and_append(B, S, S_max, Hq, Hkv, D, _tune=False)(
            q, k, v, cos, sin, kc, vc)
        pos = torch.arange(S, device="cuda")
        nq = numeric(qo, ref_rope(q, cos, sin, pos), "elementwise")
        nk = numeric(kc[:, :S], ref_rope(k, cos, sin, pos), "elementwise")
        nv = numeric(vc[:, :S], v.float(), "elementwise")
        # 位置专项：S 之后的 cache 必须原封不动
        untouched = bool((kc[:, S:] == 0).all() and (vc[:, S:] == 0).all())
        rec("K5 rope prefill (Q)", nq.ok, repr(nq))
        rec("K5 rope prefill (K→cache)", nk.ok, repr(nk))
        rec("K5 rope prefill (V→cache)", nv.ok, repr(nv))
        rec("K5 KV append 位置专项：只写 [0,S)", untouched,
            "S 之后的 cache 保持为 0" if untouched else "写越界了")
    except Exception as e:
        rec("K5 rope prefill", False,
            f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")

    try:
        B, S_max, Hq, Hkv, D = 4, 128, 12, 2, 128
        q = torch.randn(B, Hq, D, device="cuda", dtype=BF) / 3
        k = torch.randn(B, Hkv, D, device="cuda", dtype=BF) / 3
        v = torch.randn(B, Hkv, D, device="cuda", dtype=BF) / 3
        pos = torch.tensor([0, 7, 63, 127], device="cuda", dtype=torch.int32)
        kc = torch.zeros(B, S_max, Hkv, D, device="cuda", dtype=BF)
        vc = torch.zeros(B, S_max, Hkv, D, device="cuda", dtype=BF)
        qo = rope_decode(B, S_max, Hq, Hkv, D, _tune=False)(
            q, k, v, cos, sin, pos, kc, vc)
        # decode 每个 batch 只有一个 token，位置由 pos[b] 给出：cos/sin 取出来是
        # (B, D)，要补成 (B, 1, D) 才能与 (B, Hq, D) 广播。
        c = cos[pos.long()].unsqueeze(1)
        sn = sin[pos.long()].unsqueeze(1)
        h2 = D // 2
        qf = q.float()
        ref_q = qf * c + torch.cat([-qf[..., h2:], qf[..., :h2]], dim=-1) * sn
        nq = numeric(qo, ref_q, "elementwise")
        wrote = all(bool((kc[b, int(pos[b])] != 0).any()) for b in range(B))
        elsewhere = int(sum((kc[b].abs().sum(dim=(-1, -2)) != 0).sum()
                            for b in range(B)))
        rec("K5 rope decode (Q)", nq.ok, repr(nq))
        rec("K5 KV append 位置专项：写到 pos[b] 且只写一格",
            wrote and elsewhere == B, f"非零位置数 {elsewhere}（应为 {B}）")
    except Exception as e:
        rec("K5 rope decode", False,
            f"{type(e).__name__}: {str(e).splitlines()[0][:110]}")

    rep.add(Check("M3-1", "K4–K7 逐 kernel 正确性（含 residual 融合与 KV append 位置）",
                  not fails, f"{len(rows) - len(fails)}/{len(rows)}"
                  + ("；失败：" + ", ".join(fails[:4]) if fails else "")))
    rep.table("M3-1 逐 kernel 数值", ["用例", "判定", "说明"], rows)


def check_e2e(rep: Report, model_path: str, quick: bool):
    """M3-2 / M3-3：注入后与 HF bf16 的 e2e 一致性与困惑度。"""
    from serving import inject_hf
    try:
        model, tok = inject_hf.load_model(model_path)
    except Exception as e:
        rep.add(Check("M3-2", "e2e 贪心一致性 vs HF bf16", False,
                      f"模型加载失败：{type(e).__name__}: {str(e)[:160]}"))
        return

    prompts = [
        "The capital of France is", "在一个遥远的国度里，", "def fibonacci(n):",
        "Explain why the sky appears blue:", "人工智能的发展历程可以分为",
        "1, 1, 2, 3, 5, 8,", "The three laws of robotics state that",
        "北京是中国的", "Water boils at", "机器学习与深度学习的区别在于",
        "To be or not to be,", "如果把地球比作一个鸡蛋，",
        "The derivative of x squared is", "唐诗三百首中最著名的一首是",
        "import numpy as np\n", "光合作用的化学方程式为",
        "A byte consists of", "量子计算相对经典计算的优势是",
        "Once upon a time in a small village", "请解释什么是梯度下降：",
    ]
    if quick:
        prompts = prompts[:4]
    n_tok = 16 if quick else 100

    # 先取 HF 原生的参考输出
    refs = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            out = model.generate(ids, max_new_tokens=n_tok, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            refs.append(out[0, ids.shape[1]:].tolist())

    model2_ref, _ = inject_hf.load_model(model_path)   # 未注入，作 logits 参考
    cov = inject_hf.patch_qwen2(model)
    rep.table("阶段 A 注入覆盖面", ["算子", "替换处数"],
              [[k, v] for k, v in cov.items()])

    same = total = 0
    diverged = []
    with torch.no_grad():
        for p, ref in zip(prompts, refs):
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            out = model.generate(ids, max_new_tokens=n_tok, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            got = out[0, ids.shape[1]:].tolist()
            for a, b in zip(ref, got):
                total += 1
                same += int(a == b)
            if got != ref:
                for i, (a, b) in enumerate(zip(ref, got)):
                    if a != b:
                        diverged.append((p, i, a, b))
                        break
    rate = same / total if total else 0.0

    # ---- SPEC §10.4 M3-2 要求「任何分歧须给出 logits 级定位」----
    #
    # 自由生成下，一处分歧之后两条序列就彻底走散，因此上面的比率把「错了几次」
    # 和「错了多久」混在了一起。teacher-forcing（喂同一段前缀，只比每个位置的
    # argmax）才能把两者分开；再取首个分歧处的 top-2 logit 间距，就能判断这次
    # 分歧是不是落在 bf16 的分辨力之内——SPEC 只接受「bf16 归约序」这一种归因。
    tf_same = tf_total = 0
    gaps = []
    with torch.no_grad():
        for p, ref in zip(prompts, refs):
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            full = torch.cat([ids, torch.tensor([ref], device="cuda")], dim=1)
            lg_m = model(full).logits[0, ids.shape[1] - 1: -1].float()
            lg_h = model2_ref(full).logits[0, ids.shape[1] - 1: -1].float()
            am, ah = lg_m.argmax(-1), lg_h.argmax(-1)
            tf_total += am.numel()
            tf_same += int((am == ah).sum())
            bad = (am != ah).nonzero().flatten()
            for i in bad[:2].tolist():
                top2 = lg_h[i].topk(2).values
                gap = (top2[0] - top2[1]).item()
                scale = lg_h[i].abs().max().item()
                gaps.append((p[:16], i, gap, gap / max(scale, 1e-9)))

    tf_rate = tf_same / tf_total if tf_total else 0.0
    detail = (f"自由生成一致率 {rate * 100:.2f}%（{same}/{total}）；"
              f"teacher-forced 逐位置一致率 {tf_rate * 100:.3f}%"
              f"（{tf_same}/{tf_total}）")
    if gaps:
        g = min(x[2] for x in gaps)
        detail += f"；分歧处 HF 自身的 top-2 logit 间距最小 {g:.4f}"
    rep.add(Check("M3-2", f"e2e 贪心一致性：{len(prompts)} 条 prompt × {n_tok} token"
                          " vs HF bf16，逐位置 top-1 一致率 ≥ 99.5%",
                  rate >= 0.995, detail))
    if diverged:
        rep.table("M3-2 首个分歧（每条 prompt）",
                  ["prompt", "第几个 token", "HF", "mini"],
                  [[p[:26], i, repr(tok.decode([a])), repr(tok.decode([b]))]
                   for p, i, a, b in diverged[:10]])
    if gaps:
        rep.table("M3-2 分歧处的 logits 级定位（HF 自身的 top-2 间距）",
                  ["prompt", "位置", "top1-top2 间距", "占 |logit|max 的比例"],
                  [[a, b, f"{c:.5f}", f"{d * 100:.4f}%"] for a, b, c, d in gaps[:10]])

    # ---- 对照实验：让 HF 与**它自己**比 ----
    #
    # 上面把分歧归因给「bf16 归约序」，这是个断言，需要证据。做法：把同一个未注入
    # 的 HF 模型换一种**同样合法**的 attention 实现（eager ↔ sdpa）再跑一遍贪心。
    # 如果它与自己也在同一量级上分歧，那说明这道门槛不是任何独立 bf16 实现能稳过
    # 的——问题在判据，不在 kernel；如果它与自己完全一致，那就是我的 kernel 有偏差，
    # 归因不成立。这个对照必须入报告，否则「归因于归约序」只是自说自话。
    ctrl_same = ctrl_total = 0
    try:
        import copy as _copy
        model3, _ = inject_hf.load_model(model_path)
        cur = getattr(model3.config, "_attn_implementation", "sdpa")
        model3.config._attn_implementation = "eager" if cur != "eager" else "sdpa"
        for m in model3.modules():
            if hasattr(m, "config"):
                m.config._attn_implementation = model3.config._attn_implementation
        with torch.no_grad():
            for p, ref in zip(prompts, refs):
                ids = tok(p, return_tensors="pt").input_ids.cuda()
                out = model3.generate(ids, max_new_tokens=n_tok, do_sample=False,
                                      pad_token_id=tok.eos_token_id)
                g2 = out[0, ids.shape[1]:].tolist()
                for a, b in zip(ref, g2):
                    ctrl_total += 1
                    ctrl_same += int(a == b)
        ctrl = ctrl_same / ctrl_total if ctrl_total else 0.0
        rep.add(Check("M3-2.ctrl", "对照：HF 换一种 attention 实现与自己比"
                                   f"（{cur} vs {model3.config._attn_implementation}）",
                      None,
                      f"自由生成一致率 {ctrl * 100:.2f}%（{ctrl_same}/{ctrl_total}）。"
                      f"mini 的对应数字是 {rate * 100:.2f}%——两者同量级即说明该门槛"
                      "不是任何独立 bf16 实现能稳过的。"))
        del model3
        torch.cuda.empty_cache()
    except Exception as e:
        rep.add(Check("M3-2.ctrl", "对照：HF 与自己比", None,
                      f"未能执行：{type(e).__name__}: {str(e)[:140]}"))

    # M3-3：困惑度
    try:
        text = "\n\n".join(prompts) * (2 if quick else 8)
        ids = tok(text, return_tensors="pt").input_ids.cuda()[:, :512]
        with torch.no_grad():
            ppl_mtl = math.exp(model(ids, labels=ids).loss.item())
        with torch.no_grad():
            ppl_hf = math.exp(model2_ref(ids, labels=ids).loss.item())
        dev = abs(ppl_mtl - ppl_hf) / ppl_hf
        rep.add(Check("M3-3", "困惑度 vs HF bf16，相对偏差 ≤ 0.5%", dev <= 0.005,
                      f"mini {ppl_mtl:.4f} / HF {ppl_hf:.4f}，偏差 {dev * 100:.3f}%"))
    except Exception as e:
        rep.add(Check("M3-3", "困惑度 vs HF bf16", False,
                      f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"))


def check_not_done(rep: Report):
    """把没做的三项如实登记，而不是从报告里省略掉。

    SPEC §10.0：全项 pass 才算通过，不存在「没测的项不算」。报告必须能回答
    「这个里程碑还差什么」，所以缺项要出现在清单里。
    """
    rep.add(Check("M3-4", "G1 分架构性能表（sm_90 在 H20、sm_120 在 Pro 6000 实测）",
                  False, "**未执行**：无交付卡。SPEC §10.4 明确该行不得用 5090 折算。"))
    rep.add(Check("M3-5", "e2e 吞吐：decode tokens/s ≥ 3× HF eager 且 ≥ 60% vLLM",
                  False, "**未实现**：依赖阶段 B 的 minimal engine（SPEC §9.3），"
                         "本次只完成了阶段 A 的 kernel 注入。"))
    rep.add(Check("M3-6", "长跑稳定性：B=8 连续生成 30 分钟，吞吐漂移 < 5%",
                  False, "**未实现**：同上，依赖阶段 B engine。"))


def check_arch_san_det(rep: Report, quick: bool, skip_san: bool):
    """M3-7：三 arch 编译 + Sanitizer + 确定性（K4–K7 全集）。"""
    rows, ok = [], True
    builders = [
        ("K4_rmsnorm", lambda: rmsnorm.mtl_source(2048, 1536)),
        ("K4_rmsnorm_res", lambda: rmsnorm_residual.mtl_source(256, 1536)),
        ("K5_rope", lambda: rope_and_append.mtl_source(1, 512, 4096, 12, 2, 128)),
        ("K5_rope_decode", lambda: rope_decode.mtl_source(8, 4096, 12, 2, 128)),
        ("K6_silu_mul", lambda: silu_mul.mtl_source(2048, 8960)),
        ("K7_add_residual", lambda: add_residual.mtl_source(2048, 1536)),
    ]
    for tag, mk in builders:
        for arch in all_target_archs():
            try:
                func, _ = mtl.compile_primfunc(mk(), f"{tag}_{arch}".replace(" ", "_"),
                                               smem_limit(None, arch))
                cubin = compile_nvrtc(codegen.generate(func)["source"], arch,
                                      tag.replace(" ", "_"))
                rows.append([tag, arch, f"{len(cubin):,} B", "✅"])
            except Exception as e:
                ok = False
                rows.append([tag, arch, "—", f"❌ {str(e).splitlines()[0][:100]}"])
    rep.add(Check("M3-7.arch", "三 arch 编译（K4–K7 全集）", ok, f"{len(rows)} 次编译"))
    rep.table("M3-7 三 arch 编译", ["kernel", "arch", "cubin", "判定"], rows)

    x = torch.randn(512, 1536, device="cuda", dtype=BF)
    w = torch.randn(1536, device="cuda", dtype=BF)
    k = rmsnorm(512, 1536, _tune=False)
    rep.add(Check("M3-7.det", "确定性：rmsnorm 同输入连跑 5 次逐位相同",
                  determinism(lambda: k(x, w), 5)))
    if not skip_san:
        for tool in ("memcheck", "racecheck"):
            r = compute_sanitizer(str(ROOT / "accept" / "_m3_workload.py"), tool,
                                  ["--quick"] if quick else [], timeout=3600)
            rep.add(Check(f"M3-7.{tool}", f"compute-sanitizer --tool {tool}（K4–K7）",
                          r["ok"], (r.get("reason", "")
                                    or r.get("tail", "")[-200:].replace("\n", " "))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-sanitizer", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    rep = Report("M3")
    print(f"== M3 验收（前置未满足，仅主力卡部分）==  {get_arch().describe()}\n")
    steps = [
        ("prereq", lambda: check_prereq(rep)),
        ("kernels", lambda: check_kernels(rep, args.quick)),
        ("e2e", lambda: check_e2e(rep, args.model, args.quick)),
        ("todo", lambda: check_not_done(rep)),
        ("arch", lambda: check_arch_san_det(rep, args.quick, args.skip_sanitizer)),
    ]
    for name, fn in steps:
        if args.only and name not in args.only.split(","):
            continue
        try:
            fn()
        except Exception as e:
            traceback.print_exc()
            rep.add(Check(f"M3-{name}", f"步骤 {name} 抛出异常", False,
                          f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"))
    path = rep.write()
    print(f"\n报告：{path}.md / .json")
    print("结论：" + ("主力卡部分全过（M3 仍因前置未满足而未开始）"
                     if rep.all_passed else "存在未过项"))
    return 0 if rep.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
