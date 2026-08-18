// mini-tilelang :: ldsm.cuh
//
// SPEC §2.2 共同指令子集之一：ldmatrix.sync.aligned.m8n8.x1/x2/x4（含 .trans）。
// sm_75 引入。精简自基线 src/tl_templates/cuda/ldsm.h（195 行）。
//
// 语义：32 条 lane 各提供一个 shared 地址，每 8 条 lane 供一个 8x8 的 16-bit
// 矩阵的 8 行首地址；x1/x2/x4 分别取 1/2/4 个矩阵，落到 1/2/4 个目标寄存器。
//   非 .trans：thread t 得到 M[t/4][(t%4)*2] 与 M[t/4][(t%4)*2+1]
//   .trans   ：thread t 得到 M[(t%4)*2][t/4] 与 M[(t%4)*2+1][t/4]
// 前者用于「k 连续」的操作数，后者用于「k 跨步」的操作数——两者合起来正好覆盖
// A/B × transpose 的四种组合，这也是 mini 不需要在 shared 里做转置的原因。
#pragma once

#include "common.cuh"

namespace tl {

__device__ __forceinline__ void ldmatrix_x4(tl_u32 *d, tl_u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(tl_u32 *d, tl_u32 addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(tl_u32 *d, tl_u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2_trans(tl_u32 *d, tl_u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x1(tl_u32 *d, tl_u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
               : "=r"(d[0])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x1_trans(tl_u32 *d, tl_u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n"
               : "=r"(d[0])
               : "r"(addr));
}

} // namespace tl
