"""M2-7 的 sanitizer 被测载荷：prefill 与 decode 的代表形状。"""
import pathlib, sys
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.flash_attn import fa2_prefill  # noqa: E402
from kernels.decode import gqa_decode       # noqa: E402

quick = "--quick" in sys.argv
# 同 _m1_workload：sanitizer 下形状要小、用完即放
pre = [(1, 128, 12, 2, 128, True)] if quick else [
    (1, 128, 12, 2, 128, True), (1, 129, 12, 2, 128, True),
    (2, 256, 8, 8, 64, False)]
for (B, S, Hq, Hkv, D, causal) in pre:
    k = fa2_prefill(B, S, Hq, Hkv, D, causal=causal, _tune=False)
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=torch.bfloat16) / 3
    kk = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16) / 3
    vv = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16) / 3
    o = k(q, kk, vv)
    torch.cuda.synchronize()
    assert torch.isfinite(o.float()).all()
    del q, kk, vv, o
    torch.cuda.empty_cache()

dec = [(1, 256, 4)] if quick else [(1, 256, 4), (2, 512, 1), (2, 512, 16)]
for (B, S_max, ns) in dec:
    k = gqa_decode(B, S_max, 12, 2, 128, num_split=ns, _tune=False)
    q = torch.randn(B, 12, 128, device="cuda", dtype=torch.bfloat16) / 3
    kc = torch.randn(B, S_max, 2, 128, device="cuda", dtype=torch.bfloat16) / 3
    vc = torch.randn(B, S_max, 2, 128, device="cuda", dtype=torch.bfloat16) / 3
    seq = torch.randint(1, S_max + 1, (B,), device="cuda", dtype=torch.int32)
    _, _, o = k(q, kc, vc, seq)
    torch.cuda.synchronize()
    assert torch.isfinite(o.float()).all()
    del q, kc, vc, o
    torch.cuda.empty_cache()
print("m2 workload ok")
