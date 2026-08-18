// mini-tilelang :: reduce.cuh
//
// SPEC §3.2：T.reduce_max / T.reduce_sum 的跨线程部分由 warp shuffle 完成。
//
// 归约轴在 fragment 布局里对应 lane 号的某几个 bit（见 mma.cuh 的 C 布局：
// 行由 gid=lane>>2 决定、列由 tid4=lane&3 决定），因此这里以「参与蝶形的 lane
// bit 掩码」为模板参数，而不是笼统的 width——沿列归约传 0b00011，沿行归约传
// 0b11100。掩码在编译期展开，无运行时分支。
#pragma once

#include "common.cuh"

namespace tl {

struct SumOp {
  __device__ __forceinline__ static float apply(float a, float b) { return a + b; }
};
struct MaxOp {
  __device__ __forceinline__ static float apply(float a, float b) {
    return a > b ? a : b;
  }
};

template <typename Op, int LaneBits>
__device__ __forceinline__ float warp_allreduce(float x) {
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    if (LaneBits & (1 << b)) {
      x = Op::apply(x, __shfl_xor_sync(0xffffffff, x, 1 << b));
    }
  }
  return x;
}

// 归约轴跨 warp 时的第二级：每个 warp 的代表 lane 写 scratch，再由全体读回。
// slots = 归约轴上的 warp 数，groups = 非归约轴上的 warp 数。
template <typename Op>
__device__ __forceinline__ float block_allreduce(float x, float *scratch,
                                                 int group, int slot, int slots) {
  scratch[group * slots + slot] = x;
  __syncthreads();
  float r = scratch[group * slots];
#pragma unroll 1
  for (int i = 1; i < slots; ++i) r = Op::apply(r, scratch[group * slots + i]);
  __syncthreads();
  return r;
}

} // namespace tl
