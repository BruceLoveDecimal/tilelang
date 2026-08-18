"""M1-7 的 ncu 被测载荷：只跑一次 4096³ GEMM 主循环。"""
import pathlib, sys
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.gemm import matmul  # noqa: E402

S = 4096
k = matmul(S, S, S, dtype="bfloat16")
a = torch.randn(S, S, device="cuda", dtype=torch.bfloat16) / 8
b = torch.randn(S, S, device="cuda", dtype=torch.bfloat16) / 8
k(a, b)
torch.cuda.synchronize()
