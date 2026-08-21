"""纯 CPU 侧：K4–K7 的编译管线测试。"""
from __future__ import annotations
import pathlib, sys, traceback
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mtl                     # noqa: E402
from mtl import codegen        # noqa: E402
from tests.test_attn_cpu import load_unjitted  # noqa: E402
SMEM = 101376


def rep(name, pf):
    f, th = mtl.compile_primfunc(pf, name, SMEM)
    g = codegen.generate(f)
    L = g["source"].splitlines()
    return (sum(k["smem"] for k in g["kernels"]), th, len(L),
            sum("warp_allreduce" in x for x in L), sum("tl::exp2" in x for x in L))


def main():
    rms = load_unjitted("kernels/rmsnorm.py")
    rope = load_unjitted("kernels/rope.py")
    ew = load_unjitted("kernels/elementwise.py")
    cases = [
        ("K4 rmsnorm 2048x1536", lambda: rms["rmsnorm"](2048, 1536)),
        ("K4 rmsnorm bk=1536", lambda: rms["rmsnorm"](2048, 1536, block_K=1536)),
        ("K4 rmsnorm 尾块 N=1500", lambda: rms["rmsnorm"](64, 1500)),
        ("K4 rmsnorm+residual", lambda: rms["rmsnorm_residual"](2048, 1536)),
        ("K5 rope prefill", lambda: rope["rope_and_append"](1, 512, 4096, 12, 2, 128)),
        ("K5 rope decode", lambda: rope["rope_decode"](8, 4096, 12, 2, 128)),
        ("K6 silu_mul", lambda: ew["silu_mul"](2048, 8960)),
        ("K7 add_residual", lambda: ew["add_residual"](2048, 1536)),
    ]
    ok = True
    for name, f in cases:
        try:
            smem, th, ln, shfl, e2 = rep(name, f())
            print(f"PASS  {name:26s} smem={smem:>6} th={th:>4} lines={ln:>5} "
                  f"shfl={shfl:>2} exp2={e2:>2}")
        except Exception as e:
            ok = False
            print(f"FAIL  {name:26s} {type(e).__name__}: {str(e).splitlines()[0][:150]}")
            if "-v" in sys.argv:
                traceback.print_exc(limit=6)
    print("\n全部通过" if ok else "\n存在失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
