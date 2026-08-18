"""M1-9 的 sanitizer 被测载荷：DSL GEMM 的代表形状（含非整除尾块）。"""
import pathlib, sys
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.gemm import matmul  # noqa: E402

quick = "--quick" in sys.argv
# 形状刻意取小：memcheck/racecheck 会给每次访存插桩，显存与时间都放大一个量级，
# 用大形状只会撞 OOM（曾因此假失败）。竞态与越界跟形状大小无关——覆盖到尾块就够。
cases = [(256, 256, 256, 2), (257, 256, 273, 2)] if quick else [
    (256, 256, 256, 1), (256, 256, 256, 2), (257, 256, 273, 3),
    (512, 512, 512, 4), (255, 511, 256, 2), (128, 128, 65, 2)]
for (M, N, K, st) in cases:
    for dt in ("bfloat16", "float16"):
        for tb in (False, True):
            # 显式给小 tile：_tune=False 会退回函数默认的 128x128x64，
            # 那在 num_stages=4 时 smem 就超限了（Pass 6 会正确报错，但这里
            # 要测的是 sanitizer 而不是 smem 校验）。
            kern = matmul(M, N, K, block_M=64, block_N=64, block_K=32,
                          num_stages=st, threads=128, dtype=dt,
                          trans_B=tb, epilogue='direct', _tune=False)
            a = torch.randn(M, K, device="cuda", dtype=getattr(torch, dt)) / 8
            b = torch.randn((N, K) if tb else (K, N), device="cuda",
                            dtype=getattr(torch, dt)) / 8
            c = kern(a, b)
            torch.cuda.synchronize()
            assert torch.isfinite(c.float()).all(), (M, N, K, dt, tb)
            del a, b, c
            torch.cuda.empty_cache()
print("m1 workload ok")
