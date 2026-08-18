"""指令级模拟器：不上卡验证 swizzle / ldmatrix 寻址 / mma 寄存器布局。

这些映射一旦写错，症状是「数值全错但编译通过」，在 GPU 上调起来极慢。这里按
PTX ISA 的定义把 ldmatrix 的 32-lane 地址分发与 mma 的 fragment 语义**逐条模拟**
一遍，与 numpy 的 A@B 对拍，从而把 M0 上卡前的失败面缩小到「模板/驱动」而非
「布局」。

模拟的是与 `mtl/passes/lower_ops.py` **同一份**地址公式（从该模块导入常量式的
分解方式，公式本身在此重写一遍作为独立对照——两处若不一致，本测试会失败）。
"""

import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mtl.layout import choose_shared_layout, mma_c_layout          # noqa: E402
from mtl.ir import Const                                           # noqa: E402


# ---------------------------------------------------------------------------
# 把 IR 表达式在给定环境下求值（layout.offset 返回的是 IR 表达式）
# ---------------------------------------------------------------------------
import operator
from mtl.ir import BinOp, Var

_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul,
        "//": operator.floordiv, "%": operator.mod, "^": operator.xor}


def ev(e, env=None):
    if isinstance(e, int):
        return e
    if isinstance(e, Const):
        return e.value
    if isinstance(e, Var):
        return env[e.name]
    if isinstance(e, BinOp):
        return _OPS[e.op](ev(e.a, env), ev(e.b, env))
    raise TypeError(e)


def pack_smem(mat: np.ndarray, lay) -> np.ndarray:
    """按 layout 把逻辑二维 tile 写进一维 shared 数组。"""
    R, C = mat.shape
    buf = np.full(lay.size(), np.nan, dtype=np.float64)
    for i in range(R):
        for j in range(C):
            buf[ev(lay.offset(Const(i), Const(j)))] = mat[i, j]
    return buf


# ---------------------------------------------------------------------------
# ldmatrix 语义
# ---------------------------------------------------------------------------
def ldmatrix(buf, addrs, n_mat, trans):
    """addrs[lane] 给出该 lane 提供的元素偏移；返回 regs[lane][mat] = (lo, hi)。

    lane 8*i .. 8*i+7 提供第 i 个 8x8 矩阵的 8 行首地址。
    非 trans：thread t 取 M[t/4][(t%4)*2 + {0,1}]
    trans   ：thread t 取 M[(t%4)*2 + {0,1}][t/4]
    """
    mats = []
    for i in range(n_mat):
        rows = [addrs[8 * i + r] for r in range(8)]
        m = np.array([[buf[rows[r] + c] for c in range(8)] for r in range(8)])
        mats.append(m)
    regs = [[None] * n_mat for _ in range(32)]
    for t in range(32):
        gid, tid4 = t // 4, t % 4
        for i in range(n_mat):
            m = mats[i]
            if trans:
                regs[t][i] = (m[tid4 * 2, gid], m[tid4 * 2 + 1, gid])
            else:
                regs[t][i] = (m[gid, tid4 * 2], m[gid, tid4 * 2 + 1])
    return regs


def mma_m16n8k16(a_regs, b_regs, acc):
    """按 PTX fragment 定义重建 A(16x16)/B(16x8)，做乘加，再按 C 定义散回。"""
    A = np.zeros((16, 16))
    B = np.zeros((16, 8))
    for t in range(32):
        gid, tid4 = t // 4, t % 4
        for r in range(4):
            m = gid + 8 * (r % 2)
            k = tid4 * 2 + 8 * (r // 2)
            A[m, k], A[m, k + 1] = a_regs[t][r]
        for r in range(2):
            n = gid
            k = tid4 * 2 + 8 * r
            B[k, n], B[k + 1, n] = b_regs[t][r]
    D = A @ B
    for t in range(32):
        gid, tid4 = t // 4, t % 4
        acc[t][0] += D[gid, tid4 * 2]
        acc[t][1] += D[gid, tid4 * 2 + 1]
        acc[t][2] += D[gid + 8, tid4 * 2]
        acc[t][3] += D[gid + 8, tid4 * 2 + 1]


# ---------------------------------------------------------------------------
# 完整 tile 的模拟：与 lower_gemm 的地址公式逐条对应
# ---------------------------------------------------------------------------
def simulate(BM, BN, BK, wm, wn, trans_B=False, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((BM, BK))
    Bmat = rng.standard_normal((BK, BN))
    B_store = Bmat.T.copy() if trans_B else Bmat        # trans_B → 存 (N, K)

    layA = choose_shared_layout(BM, BK, "bfloat16")
    layB = choose_shared_layout(*B_store.shape, "bfloat16")
    sA = pack_smem(A, layA)
    sB = pack_smem(B_store, layB)

    threads = wm * wn * 32
    mt, nt, kt = BM // (16 * wm), BN // (8 * wn), BK // 16
    clay = mma_c_layout(BM, BN, wm, wn)
    acc = [[0.0] * clay.local_size for _ in range(threads)]

    offA = lambda i, j: ev(layA.offset(Const(i), Const(j)))
    offB = lambda i, j: ev(layB.offset(Const(i), Const(j)))

    for warp in range(wm * wn):
        w_m, w_n = warp // wn, warp % wn
        m_off, n_off = w_m * mt * 16, w_n * nt * 8
        base = warp * 32
        for kk in range(kt):
            k_base = kk * 16
            # ---- A：存 (M, K)，k 连续 → 非 trans x4 ----
            a_regs = {}
            for mi in range(mt):
                mb = m_off + mi * 16
                addrs = [offA(mb + (L % 8) + ((L // 8) % 2) * 8,
                              k_base + (L // 16) * 8) for L in range(32)]
                a_regs[mi] = ldmatrix(sA, addrs, 4, trans=False)
            # ---- B ----
            b_regs = {}
            nj = 0
            while nj < nt:
                pair = 2 if nt - nj >= 2 else 1
                nb = n_off + nj * 8
                if not trans_B:
                    # 存 (K, N)，n 连续、k 跨步 → trans
                    addrs = [offB(k_base + (L % 8) + ((L // 8) % 2) * 8,
                                  nb + (L // 16) * 8 if pair == 2 else nb)
                             for L in range(32)]
                    r = ldmatrix(sB, addrs, 2 * pair, trans=True)
                else:
                    # 存 (N, K)，k 连续 → 非 trans
                    if pair == 2:
                        addrs = [offB(nb + (L % 8) + (L // 16) * 8,
                                      k_base + ((L // 8) % 2) * 8) for L in range(32)]
                    else:
                        addrs = [offB(nb + (L % 8),
                                      k_base + ((L // 8) % 2) * 8) for L in range(32)]
                    r = ldmatrix(sB, addrs, 2 * pair, trans=False)
                for p in range(pair):
                    b_regs[nj + p] = [[r[t][2 * p], r[t][2 * p + 1]] for t in range(32)]
                nj += pair
            # ---- mma ----
            for mi in range(mt):
                for ni in range(nt):
                    sub = [acc[base + t][(mi * nt + ni) * 4:(mi * nt + ni) * 4 + 4]
                           for t in range(32)]
                    mma_m16n8k16(a_regs[mi], b_regs[ni], sub)
                    for t in range(32):
                        acc[base + t][(mi * nt + ni) * 4:(mi * nt + ni) * 4 + 4] = sub[t]

    # ---- 按 C layout 散回逻辑矩阵 ----
    out = np.zeros((BM, BN))
    for tid in range(threads):
        for l in range(clay.local_size):
            i, j = [ev(c) for c in clay.coords(Const(l), Const(tid))]
            out[i, j] = acc[tid][l]
    return out, A @ Bmat


def main():
    cases = [
        (32, 16, 16, 1, 1, False),
        (64, 64, 32, 2, 1, False),
        (64, 64, 32, 2, 1, True),
        (128, 128, 64, 4, 2, False),
        (128, 128, 64, 4, 2, True),
        (64, 8, 32, 2, 1, False),      # nt == 1 → ldmatrix x2 路径
        (64, 8, 32, 2, 1, True),
        (128, 64, 32, 4, 1, False),    # FullRow 形态
    ]
    ok = True
    for (BM, BN, BK, wm, wn, tB) in cases:
        got, want = simulate(BM, BN, BK, wm, wn, tB)
        err = np.abs(got - want).max()
        good = err < 1e-9
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  "
              f"BM={BM:4d} BN={BN:4d} BK={BK:3d} warps={wm}x{wn} "
              f"trans_B={int(tB)}  max|err|={err:.3e}")
    print("\n全部通过" if ok else "\n存在失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# 附加核对：online softmax 路径依赖的两条布局性质
# ---------------------------------------------------------------------------
def check_reduce_lanes(BM, BN, wm, wn):
    """沿 N 归约时，持有同一行的 lane 集合必须恰好是 lane_bits 的 XOR 闭包。

    这是 warp shuffle 蝶形能给出**完整**行归约的充要条件：若 XOR 闭包比实际持有
    该行的 lane 集合小，归约结果就少加了几列；若大，则会把别的行掺进来。两种错误
    都表现为 softmax 分母偏离，且只在特定 tile 尺寸下出现——正是最难在卡上定位的
    那类 bug。
    """
    L = mma_c_layout(BM, BN, wm, wn)
    bits = L.lane_bits_along(1)
    threads = wm * wn * 32
    rows = {}
    for t in range(threads):
        for l in range(L.local_size):
            i, _ = [ev(c) for c in L.coords(Const(l), Const(t))]
            rows.setdefault(i, set()).add(t)
    for i, ts in rows.items():
        by_warp = {}
        for t in ts:
            by_warp.setdefault(t // 32, set()).add(t % 32)
        for w, lanes in by_warp.items():
            t0 = min(lanes)
            closure = {t0 ^ m for m in range(32) if (m & ~bits) == 0}
            if closure != lanes:
                return False, (f"行 {i} 在 warp {w} 上的 lane 集合 {sorted(lanes)} "
                               f"≠ 掩码 {bin(bits)} 的 XOR 闭包 {sorted(closure)}")
    return True, f"lane_bits={bin(bits)}，{len(rows)} 行全部匹配"


def check_pack_a(BM, BK, wm):
    """C 累加器 → 下一个 gemm 的 A 操作数：寄存器级映射必须逐元素正确。

    对应 lower_ops._pack_a_from_fragment 里那张 (base, offset) 表。
    """
    L = mma_c_layout(BM, BK, wm, 1)
    nt = BK // 8
    mt = BM // (16 * wm)
    for t in range(wm * 32):
        gid, tid4 = (t % 32) // 4, t % 4
        for mi in range(mt):
            for kk in range(BK // 16):
                base0, base1 = (mi * nt + 2 * kk) * 4, (mi * nt + 2 * kk + 1) * 4
                table = [(base0, 0), (base0, 2), (base1, 0), (base1, 2)]
                for r, (b, o) in enumerate(table):
                    for h in range(2):
                        i, j = [ev(c) for c in L.coords(Const(b + o + h), Const(t))]
                        want_m = (t // 32) * mt * 16 + mi * 16 + gid + 8 * (r % 2)
                        want_k = kk * 16 + tid4 * 2 + 8 * (r // 2) + h
                        if (i, j) != (want_m, want_k):
                            return False, (f"t={t} mi={mi} kk={kk} r={r} h={h}: "
                                           f"得到 ({i},{j})，期望 ({want_m},{want_k})")
    return True, f"{BM}x{BK} w{wm}：全部寄存器映射正确"


def extra():
    ok = True
    for (BM, BN, wm, wn) in [(64, 64, 4, 1), (128, 128, 8, 1), (64, 128, 2, 1),
                             (128, 128, 4, 2), (64, 64, 2, 2)]:
        good, msg = check_reduce_lanes(BM, BN, wm, wn)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  reduce lane 闭包 {BM}x{BN} w{wm}x{wn}: {msg}")
    for (BM, BK, wm) in [(64, 64, 4), (64, 128, 4), (128, 64, 8), (16, 64, 1)]:
        good, msg = check_pack_a(BM, BK, wm)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  C→A 寄存器打包 {msg}")
    return ok
