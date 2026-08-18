// mini-tilelang :: common.cuh
//
// SPEC §6: 架构无关。本文件（及同目录其余 header）不得出现 `#if __CUDA_ARCH__`
// 分支或任何 arch 专属指令——全部符号在 sm_89/sm_90/sm_120 上以相同 PTX 编译。
//
// SPEC §6 include 白名单：仅 <cuda_fp16.h> / <cuda_bf16.h>。定宽整型不得经
// <cstdint> 取得（NVRTC 不带 C++ 标准库头，三 arch 一律 catastrophic error），
// 故在此自定义别名。
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef unsigned char tl_u8;
typedef unsigned short tl_u16;
typedef unsigned int tl_u32;
typedef unsigned long long tl_u64;
typedef int tl_i32;

namespace tl {

using fp16_t = __half;
using bf16_t = __nv_bfloat16;

// ---------------------------------------------------------------------------
// generic <-> shared 地址转换。ldmatrix / cp.async 的目标操作数是 shared 窗口内
// 的 32-bit 地址，而不是 generic 指针。
// ---------------------------------------------------------------------------
__device__ __forceinline__ tl_u32 smem_addr(const void *p) {
  return static_cast<tl_u32>(__cvta_generic_to_shared(p));
}

// ---------------------------------------------------------------------------
// 标量内建。softmax 走 exp2/log2 路径（SPEC §3.2），与 TileLang/flash-attn 一致。
// ---------------------------------------------------------------------------
__device__ __forceinline__ float exp2(float x) {
  float r;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float log2(float x) {
  float r;
  asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rsqrt(float x) {
  float r;
  asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float fmax(float a, float b) { return a > b ? a : b; }
__device__ __forceinline__ float fmin(float a, float b) { return a < b ? a : b; }
__device__ __forceinline__ float fabs(float a) { return a < 0.f ? -a : a; }

// ---------------------------------------------------------------------------
// dtype 转换。codegen 的 Cast 节点直接落到这两族符号上。
// ---------------------------------------------------------------------------
__device__ __forceinline__ float cvt_f32(float x) { return x; }
__device__ __forceinline__ float cvt_f32(fp16_t x) { return __half2float(x); }
__device__ __forceinline__ float cvt_f32(bf16_t x) { return __bfloat162float(x); }
__device__ __forceinline__ float cvt_f32(int x) { return static_cast<float>(x); }

template <typename T> __device__ __forceinline__ T cvt(float x);
template <> __device__ __forceinline__ float cvt<float>(float x) { return x; }
template <> __device__ __forceinline__ fp16_t cvt<fp16_t>(float x) {
  return __float2half(x);
}
template <> __device__ __forceinline__ bf16_t cvt<bf16_t>(float x) {
  return __float2bfloat16(x);
}

// 两个 fp32 打包成一个 32-bit 寄存器（两个半精度）。fragment→shared/global 的
// 4 字节向量化写出用。
__device__ __forceinline__ tl_u32 pack2(fp16_t a, fp16_t b) {
  tl_u32 r;
  asm volatile("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(__half_as_ushort(a)), "h"(__half_as_ushort(b)));
  return r;
}
__device__ __forceinline__ tl_u32 pack2(bf16_t a, bf16_t b) {
  tl_u32 r;
  asm volatile("mov.b32 %0, {%1, %2};"
               : "=r"(r)
               : "h"(__bfloat16_as_ushort(a)), "h"(__bfloat16_as_ushort(b)));
  return r;
}

// ---------------------------------------------------------------------------
// 向量化访存：16B / 8B / 4B 的裸搬运。Pass 5 的 128-bit 合并落到 vec16。
// ---------------------------------------------------------------------------
struct __align__(16) vec16 { tl_u32 x, y, z, w; };
struct __align__(8) vec8 { tl_u32 x, y; };

__device__ __forceinline__ float infinity_f32() {
  return __int_as_float(0x7f800000);
}

// ---------------------------------------------------------------------------
// Swizzle 地址。SPEC §5 Pass 2 的 128B→64B→32B→Padded 决策树在编译器侧完成，
// 这里只提供 XOR 本身（模式作为模板参数传入，故仍无 arch 分支）。
//
// mode: 每个 128B/64B/32B panel 内的 16B chunk 数（8/4/2）；0 表示不 swizzle。
// row  : 行号；col_vec: 行内第几个 16B chunk。
// 返回 swizzle 后的 chunk 下标（同 panel 内的置换）。
// ---------------------------------------------------------------------------
template <int Chunks> __device__ __forceinline__ int swizzle_chunk(int row, int c) {
  // Chunks==8 : c ^ (row%8)        —— 128B（full bank）
  // Chunks==4 : c ^ ((row%8)/2)    —— 64B （half bank）
  // Chunks==2 : c ^ ((row%8)/4)    —— 32B （quarter bank）
  return c ^ ((row & 7) / (8 / Chunks));
}

} // namespace tl
