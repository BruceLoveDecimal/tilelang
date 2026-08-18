// mini-tilelang :: copy.cuh
//
// SPEC §2.2 共同指令子集之一：cp.async.ca/cg.shared.global + commit/wait_group。
// 精简自基线 src/tl_templates/cuda/copy.h（284 行）。
//
// 谓词版用 cp.async 的 src-size 操作数实现「越界补 0」（SPEC §3.2 T.copy 语义）：
//   cp.async.cg.shared.global [dst], [src], cp-size, src-size;
// 当 src-size < cp-size 时硬件把剩余字节填 0——这正好覆盖行越界（src-size=0）
// 与最内维尾块（src-size = 剩余字节数）两种情形，无需额外分支。
#pragma once

#include "common.cuh"

namespace tl {

// 16B 用 .cg（绕过 L1，只在 L2 缓存）；4/8B 只能用 .ca。
template <int Bytes>
__device__ __forceinline__ void cp_async(tl_u32 dst, const void *src);

template <>
__device__ __forceinline__ void cp_async<16>(tl_u32 dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
template <>
__device__ __forceinline__ void cp_async<8>(tl_u32 dst, const void *src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
template <>
__device__ __forceinline__ void cp_async<4>(tl_u32 dst, const void *src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}

// avail：src 侧实际可读字节数（0 表示整段越界 → 全 0 填充）。
template <int Bytes>
__device__ __forceinline__ void cp_async_pred(tl_u32 dst, const void *src,
                                              int avail);

template <>
__device__ __forceinline__ void cp_async_pred<16>(tl_u32 dst, const void *src,
                                                  int avail) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),
               "l"(src), "r"(avail));
}
template <>
__device__ __forceinline__ void cp_async_pred<8>(tl_u32 dst, const void *src,
                                                 int avail) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst),
               "l"(src), "r"(avail));
}
template <>
__device__ __forceinline__ void cp_async_pred<4>(tl_u32 dst, const void *src,
                                                 int avail) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst),
               "l"(src), "r"(avail));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// 等到「未完成的 commit group 数 ≤ N」。
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::);
}

} // namespace tl
