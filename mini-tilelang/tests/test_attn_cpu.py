"""纯 CPU 侧：attention kernel 的编译管线测试（不需要 GPU）。"""

from __future__ import annotations

import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mtl                    # noqa: E402
from mtl import codegen       # noqa: E402

SMEM = 101376


def load_unjitted(path: str):
    """去掉 @mtl.jit 装饰器后加载，拿到直接返回 prim_func 的构造器。"""
    # 逐行置空而非删行：inspect.getsource 按行号回读原文件，行号必须对齐。
    src = pathlib.Path(path).read_text()
    out, depth = [], 0
    for line in src.splitlines():
        if depth == 0 and line.startswith("@mtl.jit("):
            depth = line.count("(") - line.count(")")
            out.append("")
            continue
        if depth > 0:
            depth += line.count("(") - line.count(")")
            out.append("")
            continue
        out.append(line)
    ns: dict = {"__file__": str(pathlib.Path(path).resolve()), "__name__": "_unjitted"}
    exec(compile("\n".join(out), path, "exec"), ns)
    return ns


def report(name, pf):
    func, th = mtl.compile_primfunc(pf, name, SMEM)
    g = codegen.generate(func)
    L = g["source"].splitlines()
    return dict(smem=sum(k["smem"] for k in g["kernels"]), threads=th, lines=len(L),
                kernels=len(g["kernels"]),
                mma=sum("mma_m16n8k16" in x for x in L),
                ldsm=sum("ldmatrix" in x for x in L),
                shfl=sum("warp_allreduce" in x for x in L),
                exp2=sum("tl::exp2" in x for x in L),
                pack=sum("tl::pack2" in x for x in L),
                src=g["source"])


def main():
    ok = True
    fa = load_unjitted("kernels/flash_attn.py")
    cases = []
    for causal in (True, False):
        for (bm, bn, st, th) in [(64, 64, 2, 128), (128, 64, 2, 256),
                                 (64, 128, 2, 128), (64, 64, 3, 128)]:
            cases.append((f"fa2_c{int(causal)}_{bm}x{bn}s{st}t{th}",
                          lambda c=causal, bm=bm, bn=bn, st=st, th=th:
                          fa["fa2_prefill"](1, 4096, 12, 2, 128, causal=c,
                                            block_M=bm, block_N=bn,
                                            num_stages=st, threads=th)))
    cases.append(("fa2_mha_d64", lambda: fa["fa2_prefill"](
        8, 1024, 8, 8, 64, causal=True, block_M=64, block_N=64,
        num_stages=2, threads=128)))

    dec_path = ROOT / "kernels" / "decode.py"
    if dec_path.exists():
        dec = load_unjitted(str(dec_path))
        for ns in (1, 4, 16):
            cases.append((f"decode_split{ns}", lambda ns=ns: dec["gqa_decode"](
                1, 4096, 12, 2, 128, num_split=ns, block_N=64, threads=128)))

    for name, f in cases:
        try:
            s = report(name, f())
            print(f"PASS  {name:26s} smem={s['smem']:>6} th={s['threads']:>4} "
                  f"kern={s['kernels']} lines={s['lines']:>5} mma={s['mma']:>3} "
                  f"ldsm={s['ldsm']:>3} shfl={s['shfl']:>3} exp2={s['exp2']:>3} "
                  f"pack={s['pack']:>3}")
            if name == "fa2_c1_64x64s2t128":
                (ROOT / "reports" / "_fa2_sample.cu").write_text(s["src"])
        except Exception as e:
            ok = False
            print(f"FAIL  {name:26s} {type(e).__name__}: {str(e).splitlines()[0][:180]}")
            if "-v" in sys.argv:
                traceback.print_exc(limit=6)
    print("\n全部通过" if ok else "\n存在失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
