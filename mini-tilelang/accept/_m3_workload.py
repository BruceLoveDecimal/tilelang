"""M3-7 的 sanitizer 被测载荷：K4–K7 的小形状代表。"""
import pathlib, sys
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.elementwise import add_residual, silu_mul   # noqa: E402
from kernels.rmsnorm import rmsnorm, rmsnorm_residual    # noqa: E402
from kernels.rope import rope_and_append, rope_decode    # noqa: E402

BF = torch.bfloat16
quick = "--quick" in sys.argv
Ns = [256] if quick else [256, 250]      # 250 覆盖非整除尾块

for N in Ns:
    x = torch.randn(64, N, device="cuda", dtype=BF)
    w = torch.randn(N, device="cuda", dtype=BF)
    rmsnorm(64, N, _tune=False)(x, w)
    torch.cuda.synchronize()
    del x, w
    torch.cuda.empty_cache()

x = torch.randn(64, 256, device="cuda", dtype=BF)
r = torch.randn(64, 256, device="cuda", dtype=BF)
w = torch.randn(256, device="cuda", dtype=BF)
rmsnorm_residual(64, 256, _tune=False)(x, r, w)
add_residual(64, 256, _tune=False)(x, r)
torch.cuda.synchronize()
del x, r, w
torch.cuda.empty_cache()

gu = torch.randn(64, 512, device="cuda", dtype=BF)
silu_mul(64, 256, _tune=False)(gu)
torch.cuda.synchronize()
del gu
torch.cuda.empty_cache()

B, S, S_max, Hq, Hkv, D = 2, 8, 64, 12, 2, 128
q = torch.randn(B, S, Hq, D, device="cuda", dtype=BF)
k = torch.randn(B, S, Hkv, D, device="cuda", dtype=BF)
v = torch.randn(B, S, Hkv, D, device="cuda", dtype=BF)
cos = torch.randn(S_max, D, device="cuda")
sin = torch.randn(S_max, D, device="cuda")
kc = torch.zeros(B, S_max, Hkv, D, device="cuda", dtype=BF)
vc = torch.zeros(B, S_max, Hkv, D, device="cuda", dtype=BF)
rope_and_append(B, S, S_max, Hq, Hkv, D, _tune=False)(q, k, v, cos, sin, kc, vc)
torch.cuda.synchronize()

qd = torch.randn(B, Hq, D, device="cuda", dtype=BF)
kd = torch.randn(B, Hkv, D, device="cuda", dtype=BF)
vd = torch.randn(B, Hkv, D, device="cuda", dtype=BF)
pos = torch.tensor([0, S_max - 1], device="cuda", dtype=torch.int32)
rope_decode(B, S_max, Hq, Hkv, D, _tune=False)(qd, kd, vd, cos, sin, pos, kc, vc)
torch.cuda.synchronize()
print("m3 workload ok")
