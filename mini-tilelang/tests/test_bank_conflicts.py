"""静态 bank conflict 分析：不需要 GPU，也不需要 ncu。

动机：M1-7 要的是「shared 访问的 conflict 占比 < 1%」。ncu 是**测量**手段，但 bank
conflict 本身是**地址的确定性函数**——而这些地址是编译器自己生成的，形式已知。
于是可以把每条 shared 访问的 32 条 lane 地址逐一算出来，直接判定冲突，得到的是
**穷举**结果而不是采样结果。

硬件模型（Ampere 及以后，shared memory 32 banks × 4 B）：
* 每 lane 16 B 的访问（`ldmatrix` / `cp.async` / `LDS.128`）按 **4 个 phase、每
  phase 8 条 lane** 处理；一个 phase 恰好覆盖 128 B。
* 该 phase 无冲突 ⟺ 这 8 条 lane 的 16 B 块落在 8 个不同的 bank 组上，即
  `(byte_addr // 16) % 8` 两两不等（地址完全相同则是广播，不算冲突）。
* `ldmatrix` 的地址由每 8 条 lane 供给一个 8×8 矩阵，分组与上式一致。

局限（必须说明，否则这个结果会被高估）：本分析只覆盖 **shared memory 的 bank
冲突**，不覆盖 ncu 还能给的其它东西（L2 命中、warp stall 归因、发射槽占用）。
它是 M1-7 判据的替代**证据**，不是 ncu 的替代**工具**。
"""

from __future__ import annotations

import pathlib
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mtl.ir import BinOp, Const, Var                      # noqa: E402
from mtl.layout import choose_shared_layout               # noqa: E402

import operator                                           # noqa: E402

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


# ---------------------------------------------------------------------------
def phase_conflicts(byte_addrs: List[int]) -> Tuple[int, int]:
    """给一条指令的 lane 地址表，返回 (冲突次数, 访问次数)。

    按 8 条 lane 一个 phase 切分；phase 内统计每个 bank 组被几个**不同**地址命中，
    多出来的那些就是冲突（同地址是广播，不计）。
    """
    conflicts, accesses = 0, 0
    for p in range(0, len(byte_addrs), 8):
        grp = byte_addrs[p:p + 8]
        if not grp:
            continue
        accesses += 1
        buckets: Dict[int, set] = {}
        for a in grp:
            buckets.setdefault((a // 16) % 8, set()).add(a)
        way = max(len(v) for v in buckets.values())
        conflicts += way - 1          # n-way 冲突 = 多花 n-1 个额外周期
    return conflicts, accesses


def analyze_gemm(BM: int, BN: int, BK: int, wm: int, wn: int, dtype="bfloat16",
                 trans_B=False, force_linear=False):
    """枚举 GEMM 主循环里每一条 shared 访问的 lane 地址并判定冲突。

    覆盖两类：`ldmatrix`（A/B 操作数的 S→寄存器，是 shared 读的绝对大头）与
    `cp.async`（G→S 的写）。地址公式与 `mtl/passes/lower_ops.py` 里的一致。
    """
    eb = 2
    b_rows, b_cols = (BN, BK) if trans_B else (BK, BN)
    if force_linear:
        # 反向对照：强制成不 swizzle 的行主序。若分析器此时仍报 0 冲突，说明它
        # 根本没在测东西——上面那一栏的「全 0」只有在这一栏爆表时才有意义。
        from mtl.layout import PaddedLayout
        layA, layB = PaddedLayout(BM, BK, 0), PaddedLayout(b_rows, b_cols, 0)
    else:
        layA = choose_shared_layout(BM, BK, dtype)
        layB = choose_shared_layout(b_rows, b_cols, dtype)
    offA = lambda i, j: ev(layA.offset(Const(i), Const(j))) * eb
    offB = lambda i, j: ev(layB.offset(Const(i), Const(j))) * eb

    mt, nt, kt = BM // (16 * wm), BN // (8 * wn), BK // 16
    threads = wm * wn * 32
    conflicts = accesses = 0

    for warp in range(wm * wn):
        w_m, w_n = warp // wn, warp % wn
        m_off, n_off = w_m * mt * 16, w_n * nt * 8
        for kk in range(kt):
            kb = kk * 16
            # ---- A：ldmatrix.x4（非 trans）----
            for mi in range(mt):
                mb = m_off + mi * 16
                addrs = [offA(mb + (L % 8) + ((L // 8) % 2) * 8, kb + (L // 16) * 8)
                         for L in range(32)]
                c, a = phase_conflicts(addrs)
                conflicts += c
                accesses += a
            # ---- B：非 trans_B 走 x4.trans；trans_B 走 x4 ----
            nj = 0
            while nj < nt:
                pair = 2 if nt - nj >= 2 else 1
                nb = n_off + nj * 8
                if not trans_B:
                    addrs = [offB(kb + (L % 8) + ((L // 8) % 2) * 8,
                                  nb + (L // 16) * 8 if pair == 2 else nb)
                             for L in range(32)]
                else:
                    if pair == 2:
                        addrs = [offB(nb + (L % 8) + (L // 16) * 8,
                                      kb + ((L // 8) % 2) * 8) for L in range(32)]
                    else:
                        addrs = [offB(nb + (L % 8), kb + ((L // 8) % 2) * 8)
                                 for L in range(32)]
                c, a = phase_conflicts(addrs[:8 * 2 * pair])
                conflicts += c
                accesses += a
                nj += pair

    # ---- cp.async 的 shared 写 ----
    for (rows, cols, off) in ((BM, BK, offA), (b_rows, b_cols, offB)):
        vec = 16 // eb
        cpr = cols // vec
        total = rows * cpr
        for base in range(0, total, threads):
            for w0 in range(0, min(threads, total - base), 32):
                addrs = []
                for L in range(32):
                    cid = base + w0 + L
                    if cid >= total:
                        break
                    addrs.append(off(cid // cpr, (cid % cpr) * vec))
                c, a = phase_conflicts(addrs)
                conflicts += c
                accesses += a
    return conflicts, accesses


def main():
    cases = [
        ("M1 主力 config", 128, 128, 32, 4, 2, False),
        ("M1 主力 config, transpose_B", 128, 128, 32, 4, 2, True),
        (" block_K=64", 128, 128, 64, 4, 2, False),
        (" 128x256x32", 128, 256, 32, 4, 2, False),
        (" 64x128x64 / 4 warp", 64, 128, 64, 2, 2, False),
        (" FA-2 形态 64x64, FullRow", 64, 64, 64, 4, 1, False),
        (" FA-2 的 QK^T（B 存 N×K）", 64, 64, 128, 4, 1, True),
        (" decode 形态 64x64", 64, 64, 64, 4, 1, True),
    ]
    print(f"{'config':34s} {'冲突':>8} {'访问':>10} {'占比':>9}  判定")
    print("-" * 74)
    ok = True
    for (name, BM, BN, BK, wm, wn, tB) in cases:
        c, a = analyze_gemm(BM, BN, BK, wm, wn, trans_B=tB)
        ratio = c / a if a else 0.0
        good = ratio < 0.01
        ok &= good
        print(f"{name:34s} {c:>8} {a:>10} {ratio * 100:>8.4f}%  "
              f"{'✅' if good else '❌'}")
    print("\n—— 反向对照：同样的分析器，跑在强制线性布局上（应当大量冲突）——")
    detects = True
    for (name, BM, BN, BK, wm, wn, tB) in cases[:4]:
        c, a = analyze_gemm(BM, BN, BK, wm, wn, trans_B=tB, force_linear=True)
        ratio = c / a if a else 0.0
        hit = ratio > 0.5
        detects &= hit
        print(f"{name:34s} {c:>8} {a:>10} {ratio * 100:>8.4f}%  "
              f"{'✅ 检出' if hit else '❌ 未检出'}")

    print("\n判据：SPEC M1-7 要求 conflict 占访问数 < 1%")
    if not detects:
        print("**分析器失效**：反向对照没能检出冲突，上面的 0% 不可信")
        return 1
    print("全部通过（穷举而非采样；反向对照证明分析器确实在测冲突）"
          if ok else "存在超标 config")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
