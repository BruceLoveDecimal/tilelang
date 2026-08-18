"""compute-sanitizer 的被测载荷：跑一遍 M0-1 的代表形状。

单独成文件是因为 sanitizer 要以子进程方式起 python，而 memcheck/racecheck 的
开销极大（10–100×），不能把整个验收脚本塞进去。
"""

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtl.handbuilt import compile_gemm  # noqa: E402


def main():
    quick = "--quick" in sys.argv
    shapes = [512, 1024] if quick else [512, 1024, 2048]
    for dt in ("bfloat16", "float16"):
        for S in shapes:
            td = getattr(torch, dt)
            a = torch.randn(S, S, device="cuda", dtype=td)
            b = torch.randn(S, S, device="cuda", dtype=td)
            k = compile_gemm(S, S, S, dt)
            c = k(a, b)
            torch.cuda.synchronize()
            assert torch.isfinite(c.float()).all(), (dt, S)
    print("workload ok")


if __name__ == "__main__":
    main()
