"""M0 演示物（SPEC §10.1）：mini vs cuBLAS 的形状×性能表。

    python bench/m0_gemm.py [--dtype bfloat16] [--tune]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from accept.protocol import bench, compare, tflops            # noqa: E402
from mtl import tune                                          # noqa: E402
from mtl.arch import get_arch                                 # noqa: E402
from mtl.handbuilt import GemmConfig, compile_gemm, configs_for  # noqa: E402

SHAPES = [1024, 2048, 4096, 8192]


def make_inputs(M, N, K, dtype, trans_B=False):
    td = getattr(torch, dtype.replace("bfloat16", "bfloat16"))
    a = torch.randn(M, K, device="cuda", dtype=td) / (K ** 0.25)
    b = torch.randn((N, K) if trans_B else (K, N), device="cuda", dtype=td) / (K ** 0.25)
    return a, b


def pick_kernel(M, N, K, dtype, do_tune: bool, trans_B=False, verbose=True):
    ai = get_arch()
    a, b = make_inputs(M, N, K, dtype, trans_B)
    if not do_tune:
        return compile_gemm(M, N, K, dtype, trans_B=trans_B), GemmConfig()
    key = f"gemm/{dtype}/{M}x{N}x{K}/tb{int(trans_B)}"
    k, cfg, ms = tune.autotune(
        key, configs_for(ai.arch, M), ai,
        build=lambda c: compile_gemm(M, N, K, dtype, cfg=c, trans_B=trans_B),
        measure=lambda kern, c: bench(lambda: kern(a, b), 5, 20).p50,
        verbose=verbose)
    return k, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--shapes", type=int, nargs="*", default=SHAPES)
    args = ap.parse_args()

    ai = get_arch()
    print(f"设备：{ai.describe()}\n")
    print(f"{'shape':>16} | {'mini P50':>10} | {'cuBLAS P50':>11} | "
          f"{'mini TFLOPS':>11} | {'比值':>7} | config")
    print("-" * 96)
    for S in args.shapes:
        M = N = K = S
        a, b = make_inputs(M, N, K, args.dtype)
        k, cfg = pick_kernel(M, N, K, args.dtype, args.tune, verbose=False)
        tm, tb, ratio = compare(lambda: k(a, b), lambda: torch.matmul(a, b))
        flop = 2.0 * M * N * K
        print(f"{M}x{N}x{K:>6} | {tm.p50:9.4f}ms | {tb.p50:10.4f}ms | "
              f"{tflops(flop, tm.p50):11.1f} | {ratio * 100:6.1f}% | "
              f"{cfg.block_M}x{cfg.block_N}x{cfg.block_K} s{cfg.num_stages} "
              f"w{cfg.warps_m}x{cfg.warps_n} {cfg.epilogue}")


if __name__ == "__main__":
    main()
