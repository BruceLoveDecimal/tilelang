// mini-tilelang :: mma.cuh
//
// SPEC §2.2 共同指令子集之一：mma.sync.aligned.m16n8k16（bf16/fp16 → fp32）。
// sm_80 引入，sm_89/90/120 原生可用，无 arch 分支。
//
// 寄存器布局（PTX ISA "Matrix Fragments for mma.m16n8k16"）：
//   lane = laneid, gid = lane >> 2, tid4 = lane & 3
//   A(16x16, row): a[0]=(m=gid,   k=tid4*2)   a[1]=(m=gid+8, k=tid4*2)
//                  a[2]=(m=gid,   k=tid4*2+8) a[3]=(m=gid+8, k=tid4*2+8)
//                  每个寄存器打包 k 与 k+1 两个 16-bit 元素
//   B(16x8, col):  b[0]=(n=gid, k=tid4*2)     b[1]=(n=gid, k=tid4*2+8)
//   C(16x8, f32):  c[0..1]=(m=gid,   n=tid4*2+{0,1})
//                  c[2..3]=(m=gid+8, n=tid4*2+{0,1})
#pragma once

#include "common.cuh"

namespace tl {

__device__ __forceinline__ void mma_m16n8k16_f16(float *c, const tl_u32 *a,
                                                 const tl_u32 *b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float *c, const tl_u32 *a,
                                                  const tl_u32 *b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

} // namespace tl
