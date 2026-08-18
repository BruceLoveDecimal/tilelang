"""纯 CPU 侧的编译管线测试：DSL → 8 pass → CUDA 源码。

不需要 GPU。用来在开机之前把 parser / layout / pipeline / lower / bind 的结构性
错误全部挤掉——上卡的时间很贵，留给真正只有硬件能回答的问题（数值与性能）。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mtl                     # noqa: E402
import mtl.lang as T           # noqa: E402
from mtl import codegen        # noqa: E402

SMEM = 101376


def gemm_dsl(M=4096, N=4096, K=4096, bm=128, bn=128, bk=64, st=3, th=256,
             trans_B=False, epi="smem", dtype="bfloat16"):
    B_shape = (N, K) if trans_B else (K, N)
    B_tile = (bn, bk) if trans_B else (bk, bn)

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.Tensor(B_shape, dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=th) as (bx, by):
            A_s = T.alloc_shared((bm, bk), dtype)
            B_s = T.alloc_shared(B_tile, dtype)
            C_f = T.alloc_fragment((bm, bn), "float32")
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(K, bk), num_stages=st):
                T.copy(A[by * bm, k * bk], A_s)
                if trans_B:
                    T.copy(B[bx * bn, k * bk], B_s)
                else:
                    T.copy(B[k * bk, bx * bn], B_s)
                T.gemm(A_s, B_s, C_f, transpose_B=trans_B)
            if epi == "smem":
                C_s = T.alloc_shared((bm, bn), dtype)
                T.copy(C_f, C_s)
                T.copy(C_s, C[by * bm, bx * bn])
            else:
                T.copy(C_f, C[by * bm, bx * bn])

    return main


def elementwise_dsl(M=4096, N=4096, bm=128, bn=128, th=256):
    @T.prim_func
    def main(X: T.Tensor((M, N), "float32"), Y: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=th) as (bx, by):
            X_s = T.alloc_shared((bm, bn), "float32")
            T.copy(X[by * bm, bx * bn], X_s)
            for i, j in T.Parallel(bm, bn):
                X_s[i, j] = X_s[i, j] * 2.0
            T.copy(X_s, Y[by * bm, bx * bn])

    return main


def stats(name, pf):
    func, th = mtl.compile_primfunc(pf, name, SMEM)
    g = codegen.generate(func)
    L = g["source"].splitlines()
    return dict(name=name, smem=g["kernels"][0]["smem"], threads=th, lines=len(L),
                mma=sum("mma_m16n8k16" in x for x in L),
                ldsm=sum("ldmatrix" in x for x in L),
                cp=sum("cp_async<" in x for x in L),
                sync=sum("__syncthreads" in x for x in L),
                src=g["source"])


def main():
    rows, ok = [], True
    cases = []
    for tb in (False, True):
        for epi in ("smem", "direct"):
            cases.append((f"gemm_tb{int(tb)}_{epi}",
                          lambda tb=tb, epi=epi: gemm_dsl(trans_B=tb, epi=epi)))
    for (bm, bn, bk, st, th) in [(128, 128, 32, 4, 256), (128, 256, 32, 3, 256),
                                 (64, 128, 64, 3, 128), (16, 128, 64, 3, 64),
                                 (128, 128, 64, 1, 256)]:
        cases.append((f"gemm_{bm}x{bn}x{bk}_s{st}_t{th}",
                      lambda bm=bm, bn=bn, bk=bk, st=st, th=th:
                      gemm_dsl(bm=bm, bn=bn, bk=bk, st=st, th=th,
                               epi="direct" if bm < 64 else "smem")))
    cases.append(("gemm_fp16", lambda: gemm_dsl(dtype="float16")))
    cases.append(("gemm_1024", lambda: gemm_dsl(M=1024, N=1536, K=2048)))
    cases.append(("elementwise", elementwise_dsl))

    for name, f in cases:
        try:
            s = stats(name, f())
            assert s["mma"] > 0 or name == "elementwise", "没有生成 mma"
            assert s["cp"] > 0, "没有生成 cp.async"
            rows.append(s)
            print(f"PASS  {name:26s} smem={s['smem']:>6} th={s['threads']:>4} "
                  f"lines={s['lines']:>5} mma={s['mma']:>4} ldsm={s['ldsm']:>3} "
                  f"cp={s['cp']:>3} sync={s['sync']}")
        except Exception as e:
            ok = False
            print(f"FAIL  {name:26s} {type(e).__name__}: {str(e).splitlines()[0][:150]}")

    # 与 M0 手构 IR 的一致性：同 config 下两条路径应生成结构等价的代码
    from mtl.handbuilt import GemmConfig, build_gemm
    hb = build_gemm(4096, 4096, 4096, "bfloat16",
                    cfg=GemmConfig(128, 128, 64, 3, 4, 2, "smem"), smem_limit=SMEM)
    hs = codegen.generate(hb)
    dl = stats("dsl_ref", gemm_dsl())
    hl = hs["source"].splitlines()
    same = (sum("mma_m16n8k16" in x for x in hl) == dl["mma"]
            and sum("cp_async<" in x for x in hl) == dl["cp"]
            and hs["kernels"][0]["smem"] == dl["smem"])
    print(f"{'PASS' if same else 'FAIL'}  M0 手构 IR 与 M1 DSL 同 config 结构一致："
          f"mma {sum('mma_m16n8k16' in x for x in hl)}/{dl['mma']} "
          f"cp {sum('cp_async<' in x for x in hl)}/{dl['cp']} "
          f"smem {hs['kernels'][0]['smem']}/{dl['smem']}")
    ok &= same
    print("\n全部通过" if ok else "\n存在失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
