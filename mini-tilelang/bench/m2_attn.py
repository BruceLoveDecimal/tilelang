"""M2 演示物（SPEC §10.3）：prefill / decode vs 基线的形状×性能表。"""
from __future__ import annotations
import argparse, pathlib, sys
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from accept.protocol import compare                 # noqa: E402
from mtl.arch import get_arch                       # noqa: E402
from kernels.flash_attn import fa2_prefill          # noqa: E402
from kernels.decode import gqa_decode, pick_num_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", type=int, default=12)
    ap.add_argument("--hkv", type=int, default=2)
    ap.add_argument("--dim", type=int, default=128)
    args = ap.parse_args()
    print(f"设备：{get_arch().describe()}\n")

    try:
        from flash_attn import flash_attn_func
        bname = "flash-attn2"
    except Exception:
        flash_attn_func, bname = None, "SDPA-flash"
    print(f"== prefill (causal, GQA {args.hq}:{args.hkv}, D={args.dim}) vs {bname} ==")
    print(f"{'B':>3} {'S':>6} | {'mini P50':>10} | {'base P50':>10} | {'比值':>7}")
    for B, S in [(1, 1024), (1, 4096), (4, 2048), (1, 8192)]:
        k = fa2_prefill(B, S, args.hq, args.hkv, args.dim, causal=True)
        q = torch.randn(B, S, args.hq, args.dim, device="cuda", dtype=torch.bfloat16)/3
        kk = torch.randn(B, S, args.hkv, args.dim, device="cuda", dtype=torch.bfloat16)/3
        vv = torch.randn(B, S, args.hkv, args.dim, device="cuda", dtype=torch.bfloat16)/3
        if flash_attn_func is not None:
            base = lambda: flash_attn_func(q, kk, vv, causal=True)
        else:
            G = args.hq // args.hkv
            qq = q.permute(0, 2, 1, 3)
            k2 = kk.permute(0, 2, 1, 3).repeat_interleave(G, 1)
            v2 = vv.permute(0, 2, 1, 3).repeat_interleave(G, 1)
            base = lambda: torch.nn.functional.scaled_dot_product_attention(
                qq, k2, v2, is_causal=True)
        tm, tb, r = compare(lambda: k(q, kk, vv), base, 10, 50)
        print(f"{B:>3} {S:>6} | {tm.p50:9.4f}ms | {tb.p50:9.4f}ms | {r*100:6.1f}%")

    try:
        import flashinfer
    except Exception:
        print("\nFlashInfer 不可用，跳过 decode 对比")
        return
    print(f"\n== decode (split-KV) vs FlashInfer ==")
    print(f"{'B':>3} {'S_max':>7} {'split':>6} | {'mini P50':>10} | {'base P50':>10} | {'比值':>7}")
    for B, S_max in [(1, 4096), (8, 4096), (32, 4096), (1, 16384), (8, 16384)]:
        ns = pick_num_split(B, args.hkv, S_max)
        k = gqa_decode(B, S_max, args.hq, args.hkv, args.dim, num_split=ns)
        q = torch.randn(B, args.hq, args.dim, device="cuda", dtype=torch.bfloat16)/3
        kc = torch.randn(B, S_max, args.hkv, args.dim, device="cuda", dtype=torch.bfloat16)/3
        vc = torch.randn(B, S_max, args.hkv, args.dim, device="cuda", dtype=torch.bfloat16)/3
        seq = torch.full((B,), S_max, device="cuda", dtype=torch.int32)
        base = lambda: torch.stack([flashinfer.single_decode_with_kv_cache(
            q[b], kc[b].contiguous(), vc[b].contiguous()) for b in range(B)])
        tm, tb, r = compare(lambda: k(q, kc, vc, seq), base, 10, 50)
        print(f"{B:>3} {S_max:>7} {ns:>6} | {tm.p50:9.4f}ms | {tb.p50:9.4f}ms | {r*100:6.1f}%")


if __name__ == "__main__":
    main()
