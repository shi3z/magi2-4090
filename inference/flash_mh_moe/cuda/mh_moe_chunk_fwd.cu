// Multi-head MoE forward over a contiguous range of decoded (bf16) experts, for sm_80+.
//
// Same computation as _mh_moe_chunk_fwd_kernel (Triton):
//   for every routed (token, expert) pair:  y[token, head] += prob * W_down . swiglu7(W_gate . x, W_up . x)
//
// What is different is where the operands live.  One CTA handles one tile of TILE_T = 128
// routed tokens of one expert with 8 warps, 16 token rows per warp:
//   * the 128 x 256 activation tile is gathered into shared memory once;
//   * the hidden dimension is walked in slices of 16 units.  The W_gate / W_up rows of a
//     slice (2 x 16 x 256) and the W_down columns (256 x 16) are staged in shared memory
//     with cp.async, each while the other half of the slice is being computed;
//   * gate / up accumulators (16 x 16 per warp) become the A operand of the down GEMM
//     directly in registers, as FlashAttention does with its probabilities;
//   * the 16 x 256 output accumulator of a warp stays in registers for the whole tile.
// A tile reads the expert's 1.9 MB of weights once, so 128 rows per tile halves the weight
// traffic per token compared with the 64-row Triton kernel.
//
// Weights are in natural NVFP4 order: W_gate, W_up [E, d_expert, d_head]; W_down [E, d_head, d_expert].
#include <cuda_runtime.h>
#include <cstdint>

#define D_HEAD 256
#define D_EXPERT 1280
#define TILE_T 128
#define SLICE 16
#define NWARPS 8
#define NTHREADS (NWARPS * 32)
#ifndef OUT_BATCH
#define OUT_BATCH 4  // output words read ahead of their compare-and-swap
#endif

// Shared-memory rows are padded by 8 elements so that the 8 rows of an ldmatrix
// transaction fall into different banks.
#define X_LD (D_HEAD + 8)        // elements per row of the activation tile
#define WUP_LD (D_HEAD + 8)      // per row of a W_gate / W_up slice  [SLICE][D_HEAD]
#define WDN_LD (SLICE + 8)       // per row of a W_down slice         [D_HEAD][SLICE]
#define SMEM_X (TILE_T * X_LD)
#define SMEM_WUP (SLICE * WUP_LD)
#define SMEM_WDN (D_HEAD * WDN_LD)
#define SMEM_ELEMS (SMEM_X + 2 * SMEM_WUP + SMEM_WDN)
#define SMEM_BYTES (SMEM_ELEMS * 2)

static __device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void cp_async16(void *smem, const void *global) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(smem)), "l"(global) : "memory");
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
static __device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

static __device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr(p)));
}
// c[16x8] += a[16x16] * b[16x8], bf16 operands, fp32 accumulation
static __device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// fp32 -> bf16, round to nearest even (finite values)
static __device__ __forceinline__ uint32_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return u >> 16;
}
static __device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
static __device__ __forceinline__ uint32_t pack2(float lo, float hi) { return f2bf(lo) | (f2bf(hi) << 16); }

// swiglu7(gate, up) = min(gate, 7) * sigmoid(1.702 * min(gate, 7)) * (clamp(up, -7, 7) + 1)
// SWIGLU_FAST (default) uses CUDA's fast exp and divide, each within a few fp32 ulp; the
// result is rounded to bf16 (8 significant bits) right after.  It is a fifth of the kernel's
// time with the exact libm versions.  Build with -DSWIGLU_FAST=0 for those.
#ifndef SWIGLU_FAST
#define SWIGLU_FAST 1
#endif
static __device__ __forceinline__ float swiglu7(float gate, float up) {
  const float g = fminf(gate, 7.0f);
  const float u = fmaxf(fminf(up, 7.0f), -7.0f);
#if SWIGLU_FAST
  const float sig = __fdividef(1.0f, 1.0f + __expf(-(1.702f * g)));
#else
  const float sig = 1.0f / (1.0f + expf(-(1.702f * g)));
#endif
  return (g * sig) * (u + 1.0f);
}

// y (two adjacent bf16) += v (two adjacent bf16); each element is rounded to bf16 first, as
// Triton's atomic_add on a bf16 tensor does.  `old` is the word as read by the caller, so that
// several reads can be in flight before the first compare-and-swap.
static __device__ __forceinline__ void atomic_add_bf16x2(uint32_t *p, uint32_t old, float v0, float v1) {
  const float a0 = bf2f(f2bf(v0)), a1 = bf2f(f2bf(v1));
  uint32_t assumed;
  do {
    assumed = old;
    const uint32_t upd = pack2(bf2f(assumed & 0xFFFFu) + a0, bf2f(assumed >> 16) + a1);
    old = atomicCAS(p, assumed, upd);
  } while (old != assumed);
}

__global__ void __launch_bounds__(NTHREADS)
mh_moe_chunk_fwd_kernel(const uint16_t *__restrict__ x, const uint16_t *__restrict__ wg, const uint16_t *__restrict__ wu,
                        const uint16_t *__restrict__ wd, uint16_t *__restrict__ y, const int32_t *__restrict__ gather_ids,
                        const float *__restrict__ probs, const int64_t *__restrict__ expert_offsets,
                        const int32_t *__restrict__ cu_tiles, int64_t stride_x_s, int64_t stride_x_h, int64_t stride_y_s,
                        int64_t stride_y_h, int32_t expert_base, int32_t log2_experts_per_head, int32_t num_experts,
                        int32_t deterministic) {
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t *const xs = smem;
  uint16_t *const wgs = xs + SMEM_X;
  uint16_t *const wus = wgs + SMEM_WUP;
  uint16_t *const wds = wus + SMEM_WUP;

  const int tile_id = blockIdx.x;
  if (tile_id >= cu_tiles[num_experts]) return;

  // expert of this tile: last e with cu_tiles[e] <= tile_id
  int lo = 0, hi = num_experts;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cu_tiles[mid] <= tile_id) lo = mid; else hi = mid - 1;
  }
  const int e = lo;
  const int head = (e + expert_base) >> log2_experts_per_head;
  const int64_t tok0 = expert_offsets[e] + int64_t(tile_id - cu_tiles[e]) * TILE_T;
  const int n = static_cast<int>(min(int64_t(TILE_T), expert_offsets[e + 1] - tok0));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint16_t *wg_e = wg + int64_t(e) * D_EXPERT * D_HEAD;
  const uint16_t *wu_e = wu + int64_t(e) * D_EXPERT * D_HEAD;
  const uint16_t *wd_e = wd + int64_t(e) * D_HEAD * D_EXPERT;

  // ── activation tile -> shared memory (rows beyond n are zero) ──
  for (int i = tid; i < TILE_T * (D_HEAD / 8); i += NTHREADS) {
    const int r = i / (D_HEAD / 8), c = i % (D_HEAD / 8);
    uint16_t *dst = xs + r * X_LD + c * 8;
    if (r < n) {
      const int64_t g = gather_ids[tok0 + r];
      cp_async16(dst, x + g * stride_x_s + head * stride_x_h + c * 8);
    } else {
      *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
    }
  }
  // first W_gate / W_up slice
  for (int i = tid; i < SLICE * (D_HEAD / 8); i += NTHREADS) {
    const int r = i / (D_HEAD / 8), c = i % (D_HEAD / 8);
    cp_async16(wgs + r * WUP_LD + c * 8, wg_e + int64_t(r) * D_HEAD + c * 8);
    cp_async16(wus + r * WUP_LD + c * 8, wu_e + int64_t(r) * D_HEAD + c * 8);
  }
  cp_async_commit();

  const bool active = warp * 16 < n;  // warps whose 16 rows are all padding do no arithmetic
  // ldmatrix address pattern: 4 matrices of 8 rows; lane supplies row (lane & 7) of matrix (lane >> 3)
  const int lm = lane >> 3, lr = lane & 7;
  const uint16_t *x_ld = xs + (warp * 16 + lr + 8 * (lm & 1)) * X_LD + 8 * (lm >> 1);   // A: rows x k
  const int wup_off = (lr + 8 * (lm >> 1)) * WUP_LD + 8 * (lm & 1);                     // B: n rows, k cols
  const uint16_t *wdn_ld = wds + (lr + 8 * (lm >> 1)) * WDN_LD + 8 * (lm & 1);          // B: n rows, k cols

  float yacc[D_HEAD / 8][4];
#pragma unroll
  for (int t = 0; t < D_HEAD / 8; ++t) { yacc[t][0] = 0.f; yacc[t][1] = 0.f; yacc[t][2] = 0.f; yacc[t][3] = 0.f; }

  for (int de0 = 0; de0 < D_EXPERT; de0 += SLICE) {
    cp_async_wait_all();
    __syncthreads();  // W_gate / W_up slice (and, first time, x) is in place; W_down buffer is free
    for (int i = tid; i < D_HEAD * (SLICE / 8); i += NTHREADS) {
      const int r = i / (SLICE / 8), c = i % (SLICE / 8);
      cp_async16(wds + r * WDN_LD + c * 8, wd_e + int64_t(r) * D_EXPERT + de0 + c * 8);
    }
    cp_async_commit();

    float g[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (active) {
#pragma unroll
      for (int k = 0; k < D_HEAD; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, x_ld + k);
        ldmatrix_x4(b0, b1, b2, b3, wgs + wup_off + k);
        mma_bf16(g[0], a0, a1, a2, a3, b0, b1);
        mma_bf16(g[1], a0, a1, a2, a3, b2, b3);
        ldmatrix_x4(b0, b1, b2, b3, wus + wup_off + k);
        mma_bf16(u[0], a0, a1, a2, a3, b0, b1);
        mma_bf16(u[1], a0, a1, a2, a3, b2, b3);
      }
    }

    cp_async_wait_all();
    __syncthreads();  // W_down slice is in place; W_gate / W_up buffers are free
    if (de0 + SLICE < D_EXPERT) {
      for (int i = tid; i < SLICE * (D_HEAD / 8); i += NTHREADS) {
        const int r = i / (D_HEAD / 8), c = i % (D_HEAD / 8);
        cp_async16(wgs + r * WUP_LD + c * 8, wg_e + int64_t(de0 + SLICE + r) * D_HEAD + c * 8);
        cp_async16(wus + r * WUP_LD + c * 8, wu_e + int64_t(de0 + SLICE + r) * D_HEAD + c * 8);
      }
      cp_async_commit();
    }

    if (active) {
      // hidden[16 x 16] as an A operand: accumulator (row, 2t / 2t+1) pairs are exactly the A register layout
      const uint32_t h0 = pack2(swiglu7(g[0][0], u[0][0]), swiglu7(g[0][1], u[0][1]));
      const uint32_t h1 = pack2(swiglu7(g[0][2], u[0][2]), swiglu7(g[0][3], u[0][3]));
      const uint32_t h2 = pack2(swiglu7(g[1][0], u[1][0]), swiglu7(g[1][1], u[1][1]));
      const uint32_t h3 = pack2(swiglu7(g[1][2], u[1][2]), swiglu7(g[1][3], u[1][3]));
#pragma unroll
      for (int p = 0; p < D_HEAD / 16; ++p) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, wdn_ld + p * 16 * WDN_LD);
        mma_bf16(yacc[2 * p], h0, h1, h2, h3, b0, b1);
        mma_bf16(yacc[2 * p + 1], h0, h1, h2, h3, b2, b3);
      }
    }
  }
  cp_async_wait_all();
  if (!active) return;

  // ── prob-weighted output: accumulator holds (row, col), (row, col + 1), (row + 8, col), (row + 8, col + 1) ──
  const int grp = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = warp * 16 + grp + 8 * half;
    if (r >= n) continue;
    const int64_t tok = tok0 + r;
    const float p = probs[tok];
    uint16_t *row = deterministic ? y + tok * stride_y_s
                                  : y + int64_t(gather_ids[tok]) * stride_y_s + head * stride_y_h;
    uint32_t *const base = reinterpret_cast<uint32_t *>(row + t2);
    if (deterministic) {
#pragma unroll
      for (int t = 0; t < D_HEAD / 8; ++t) base[t * 4] = pack2(yacc[t][2 * half] * p, yacc[t][2 * half + 1] * p);
    } else {
#pragma unroll
      for (int t0 = 0; t0 < D_HEAD / 8; t0 += OUT_BATCH) {
        uint32_t old[OUT_BATCH];
#pragma unroll
        for (int j = 0; j < OUT_BATCH; ++j) old[j] = base[(t0 + j) * 4];
#pragma unroll
        for (int j = 0; j < OUT_BATCH; ++j)
          atomic_add_bf16x2(base + (t0 + j) * 4, old[j], yacc[t0 + j][2 * half] * p, yacc[t0 + j][2 * half + 1] * p);
      }
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════════════════════════
//  Same kernel reading NVFP4 directly: no decoded bf16 copy of the weights exists.
//
//  A weight slice is decoded straight into the shared-memory staging buffers:
//    packed  U8 [E, out, in/2]  two E2M1 codes per byte, element 2i in the high nibble
//    scales  E4M3, one per 16 weights along `in`, tiled (see nvfp4_gpu.py)
//    value = (E2M1(code) * block_scale) * expert_scale, rounded to bf16
//  The packed words and scales of the next slice are read into registers before the MMA
//  phase and decoded after it, so the memory latency hides behind the arithmetic.  Weight
//  traffic is a quarter of the bf16 kernel's, and the separate decode pass disappears.
//
//  Decoding 8 weights that share a block scale: |E2M1| is 0, 0.5, 1, 1.5, 2, 3, 4 or 6, i.e.
//  {1, 1.5} * 2^k.  (m * s) is exact, so (m * s) * s2 = 2^k * ((1 or 1.5) * s) * s2, and
//  rounding to bf16 commutes with the power of two.  Two bf16 products per block, then an
//  exponent adjustment per weight -- bit-identical to the reference order of operations
//  (outside the subnormal range, which these weights do not reach).
// ═══════════════════════════════════════════════════════════════════════════════════════════

static __device__ __forceinline__ float e4m3_to_f32(uint32_t byte) {
  const uint32_t exp = (byte >> 3) & 15u, man = byte & 7u;
  const float mag = exp == 0 ? float(man) * 0.001953125f : __uint_as_float(((exp + 120u) << 23) | (man << 20));
  return __uint_as_float(__float_as_uint(mag) | ((byte & 128u) << 24));
}
static __device__ __forceinline__ uint32_t e2m1_bf16(uint32_t code, uint32_t b1, uint32_t b15) {
  const uint32_t m = code & 7u;
  const uint32_t base = (m & 1u) && m > 1u ? b15 : b1;
  uint32_t v = (base + (((m >> 1) - 1u) << 7)) & 0xFFFFu;
  if (m == 0u || (base & 0x7FFFu) == 0u) v = base & 0x8000u;
  return v ^ ((code & 8u) << 12);
}
// One packed byte -> two bf16 (element 2i from the high nibble in the low half), both lanes of a
// 32-bit word at once.  m1: |b1|, replicated in both halves; d: |b15| - |b1|; sgn: sign of b1 in
// both halves.  Requires b1 to be a normal number (callers check).
static __device__ __forceinline__ uint32_t e2m1_bf16x2(uint32_t byte, uint32_t m1x2, uint32_t d, uint32_t sgn) {
  const uint32_t c = (byte >> 4) | ((byte & 15u) << 16);
  const uint32_t m = c & 0x00070007u;
  const uint32_t ge2 = ((m + 0x00060006u) >> 3) & 0x00010001u;  // 1 where the code is not 0 or 0.5
  const uint32_t nz = ((m + 0x00070007u) >> 3) & 0x00010001u;   // 1 where the code is not 0
  // {1, 1.5} * 2^k: start from b1 or b15, then add k = (m >> 1) - 1 to the exponent field
  const uint32_t mag = m1x2 + (m & ge2) * d + ((m & 0x00060006u) << 6) - 0x00800080u;
  return (mag & (nz * 0x7FFFu)) | (sgn ^ ((c & 0x00080008u) << 12));
}
// 4 packed bytes (8 weights of one scale block) -> 8 bf16 in shared memory
static __device__ __forceinline__ void decode8(uint16_t *dst, uint32_t w, uint32_t scale_byte, float s2) {
  const float sc = e4m3_to_f32(scale_byte);
  const uint32_t b1 = f2bf(sc * s2), b15 = f2bf((1.5f * sc) * s2);
  uint4 o;
  if ((b1 & 0x7F80u) != 0u) {  // normal: both halves of a word at once
    const uint32_t m1 = b1 & 0x7FFFu, m1x2 = m1 * 0x00010001u, d = (b15 & 0x7FFFu) - m1;
    const uint32_t sgn = (b1 & 0x8000u) * 0x00010001u;
    o.x = e2m1_bf16x2(w & 255u, m1x2, d, sgn);
    o.y = e2m1_bf16x2((w >> 8) & 255u, m1x2, d, sgn);
    o.z = e2m1_bf16x2((w >> 16) & 255u, m1x2, d, sgn);
    o.w = e2m1_bf16x2(w >> 24, m1x2, d, sgn);
  } else {  // zero or subnormal block scale: element by element
    o.x = e2m1_bf16((w >> 4) & 15u, b1, b15) | (e2m1_bf16(w & 15u, b1, b15) << 16);
    o.y = e2m1_bf16((w >> 12) & 15u, b1, b15) | (e2m1_bf16((w >> 8) & 15u, b1, b15) << 16);
    o.z = e2m1_bf16((w >> 20) & 15u, b1, b15) | (e2m1_bf16((w >> 16) & 15u, b1, b15) << 16);
    o.w = e2m1_bf16(w >> 28, b1, b15) | (e2m1_bf16((w >> 24) & 15u, b1, b15) << 16);
  }
  *reinterpret_cast<uint4 *>(dst) = o;
}
// block scale of (row, 16-column block) inside one expert's tiled scale array
static __device__ __forceinline__ int scale_off(int row, int col16, int n_cb) {
  const int tile = (row >> 7) * n_cb + (col16 >> 2);
  return ((tile * 32 + (row & 31)) * 4 + ((row >> 5) & 3)) * 4 + (col16 & 3);
}

#define UP_UNITS (SLICE * (D_HEAD / 8) / NTHREADS)   // 8-weight units per thread and matrix: 2
#define DN_UNITS (D_HEAD * (SLICE / 8) / NTHREADS)   // 2
#define UP_NCB (D_HEAD / 64)                         // scale tiles along `in` of W_gate / W_up
#define DN_NCB (D_EXPERT / 64)

__global__ void __launch_bounds__(NTHREADS)
mh_moe_nvfp4_fwd_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ pg, const uint8_t *__restrict__ pu,
                        const uint8_t *__restrict__ pd, const uint8_t *__restrict__ sg, const uint8_t *__restrict__ su,
                        const uint8_t *__restrict__ sd, const float *__restrict__ s2g, const float *__restrict__ s2u,
                        const float *__restrict__ s2d, uint16_t *__restrict__ y, const int32_t *__restrict__ gather_ids,
                        const float *__restrict__ probs, const int64_t *__restrict__ expert_offsets,
                        const int32_t *__restrict__ cu_tiles, int64_t stride_x_s, int64_t stride_x_h, int64_t stride_y_s,
                        int64_t stride_y_h, int32_t expert_base, int32_t log2_experts_per_head, int32_t num_experts,
                        int32_t deterministic) {
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t *const xs = smem;
  uint16_t *const wgs = xs + SMEM_X;
  uint16_t *const wus = wgs + SMEM_WUP;
  uint16_t *const wds = wus + SMEM_WUP;

  const int tile_id = blockIdx.x;
  if (tile_id >= cu_tiles[num_experts]) return;
  int lo = 0, hi = num_experts;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cu_tiles[mid] <= tile_id) lo = mid; else hi = mid - 1;
  }
  const int e = lo, eg = e + expert_base;  // local (offsets, tiles) and global (weights) expert index
  const int head = eg >> log2_experts_per_head;
  const int64_t tok0 = expert_offsets[e] + int64_t(tile_id - cu_tiles[e]) * TILE_T;
  const int n = static_cast<int>(min(int64_t(TILE_T), expert_offsets[e + 1] - tok0));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint8_t *pg_e = pg + int64_t(eg) * D_EXPERT * (D_HEAD / 2);
  const uint8_t *pu_e = pu + int64_t(eg) * D_EXPERT * (D_HEAD / 2);
  const uint8_t *pd_e = pd + int64_t(eg) * D_HEAD * (D_EXPERT / 2);
  const uint8_t *sg_e = sg + int64_t(eg) * (D_EXPERT * D_HEAD / 16);
  const uint8_t *su_e = su + int64_t(eg) * (D_EXPERT * D_HEAD / 16);
  const uint8_t *sd_e = sd + int64_t(eg) * (D_EXPERT * D_HEAD / 16);
  const float s2g_e = s2g[eg], s2u_e = s2u[eg], s2d_e = s2d[eg];

  for (int i = tid; i < TILE_T * (D_HEAD / 8); i += NTHREADS) {
    const int r = i / (D_HEAD / 8), c = i % (D_HEAD / 8);
    uint16_t *dst = xs + r * X_LD + c * 8;
    if (r < n) {
      const int64_t g = gather_ids[tok0 + r];
      cp_async16(dst, x + g * stride_x_s + head * stride_x_h + c * 8);
    } else {
      *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_async_commit();

  // this thread's units of a W_gate / W_up slice: (row, unit) with 32 units of 8 weights per row
  uint32_t wgw[UP_UNITS], wuw[UP_UNITS], wgsb[UP_UNITS], wusb[UP_UNITS], wdw[DN_UNITS], wdsb[DN_UNITS];
#define LOAD_UP(de0)                                                                                   \
  for (int j = 0; j < UP_UNITS; ++j) {                                                                 \
    const int i = tid + j * NTHREADS, r = (de0) + i / (D_HEAD / 8), c = i % (D_HEAD / 8);              \
    wgw[j] = *reinterpret_cast<const uint32_t *>(pg_e + int64_t(r) * (D_HEAD / 2) + c * 4);            \
    wuw[j] = *reinterpret_cast<const uint32_t *>(pu_e + int64_t(r) * (D_HEAD / 2) + c * 4);            \
    const int so = scale_off(r, c >> 1, UP_NCB);                                                       \
    wgsb[j] = sg_e[so];                                                                                \
    wusb[j] = su_e[so];                                                                                \
  }
#define DECODE_UP()                                                                                    \
  for (int j = 0; j < UP_UNITS; ++j) {                                                                 \
    const int i = tid + j * NTHREADS, r = i / (D_HEAD / 8), c = i % (D_HEAD / 8);                      \
    decode8(wgs + r * WUP_LD + c * 8, wgw[j], wgsb[j], s2g_e);                                         \
    decode8(wus + r * WUP_LD + c * 8, wuw[j], wusb[j], s2u_e);                                         \
  }
#pragma unroll
  LOAD_UP(0)
#pragma unroll
  DECODE_UP()

  const bool active = warp * 16 < n;
  const int lm = lane >> 3, lr = lane & 7;
  const uint16_t *x_ld = xs + (warp * 16 + lr + 8 * (lm & 1)) * X_LD + 8 * (lm >> 1);
  const int wup_off = (lr + 8 * (lm >> 1)) * WUP_LD + 8 * (lm & 1);
  const uint16_t *wdn_ld = wds + (lr + 8 * (lm >> 1)) * WDN_LD + 8 * (lm & 1);

  float yacc[D_HEAD / 8][4];
#pragma unroll
  for (int t = 0; t < D_HEAD / 8; ++t) { yacc[t][0] = 0.f; yacc[t][1] = 0.f; yacc[t][2] = 0.f; yacc[t][3] = 0.f; }
  cp_async_wait_all();

  for (int de0 = 0; de0 < D_EXPERT; de0 += SLICE) {
    __syncthreads();  // W_gate / W_up slice (and x) in place; W_down buffer free
#pragma unroll
    for (int j = 0; j < DN_UNITS; ++j) {
      const int i = tid + j * NTHREADS, r = i / (SLICE / 8), c = i % (SLICE / 8);
      wdw[j] = *reinterpret_cast<const uint32_t *>(pd_e + int64_t(r) * (D_EXPERT / 2) + de0 / 2 + c * 4);
      wdsb[j] = sd_e[scale_off(r, de0 / 16, DN_NCB)];
    }

    float g[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (active) {
#pragma unroll
      for (int k = 0; k < D_HEAD; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, x_ld + k);
        ldmatrix_x4(b0, b1, b2, b3, wgs + wup_off + k);
        mma_bf16(g[0], a0, a1, a2, a3, b0, b1);
        mma_bf16(g[1], a0, a1, a2, a3, b2, b3);
        ldmatrix_x4(b0, b1, b2, b3, wus + wup_off + k);
        mma_bf16(u[0], a0, a1, a2, a3, b0, b1);
        mma_bf16(u[1], a0, a1, a2, a3, b2, b3);
      }
    }
#pragma unroll
    for (int j = 0; j < DN_UNITS; ++j) {
      const int i = tid + j * NTHREADS, r = i / (SLICE / 8), c = i % (SLICE / 8);
      decode8(wds + r * WDN_LD + c * 8, wdw[j], wdsb[j], s2d_e);
    }

    __syncthreads();  // W_down slice in place; W_gate / W_up buffers free
    const bool more = de0 + SLICE < D_EXPERT;
    if (more) {
#pragma unroll
      LOAD_UP(de0 + SLICE)
    }
    if (active) {
      const uint32_t h0 = pack2(swiglu7(g[0][0], u[0][0]), swiglu7(g[0][1], u[0][1]));
      const uint32_t h1 = pack2(swiglu7(g[0][2], u[0][2]), swiglu7(g[0][3], u[0][3]));
      const uint32_t h2 = pack2(swiglu7(g[1][0], u[1][0]), swiglu7(g[1][1], u[1][1]));
      const uint32_t h3 = pack2(swiglu7(g[1][2], u[1][2]), swiglu7(g[1][3], u[1][3]));
#pragma unroll
      for (int p = 0; p < D_HEAD / 16; ++p) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, wdn_ld + p * 16 * WDN_LD);
        mma_bf16(yacc[2 * p], h0, h1, h2, h3, b0, b1);
        mma_bf16(yacc[2 * p + 1], h0, h1, h2, h3, b2, b3);
      }
    }
    if (more) {
#pragma unroll
      DECODE_UP()
    }
  }
  if (!active) return;

  const int grp = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = warp * 16 + grp + 8 * half;
    if (r >= n) continue;
    const int64_t tok = tok0 + r;
    const float p = probs[tok];
    uint16_t *row = deterministic ? y + tok * stride_y_s
                                  : y + int64_t(gather_ids[tok]) * stride_y_s + head * stride_y_h;
    uint32_t *const base = reinterpret_cast<uint32_t *>(row + t2);
    if (deterministic) {
#pragma unroll
      for (int t = 0; t < D_HEAD / 8; ++t) base[t * 4] = pack2(yacc[t][2 * half] * p, yacc[t][2 * half + 1] * p);
    } else {
#pragma unroll
      for (int t0 = 0; t0 < D_HEAD / 8; t0 += OUT_BATCH) {
        uint32_t old[OUT_BATCH];
#pragma unroll
        for (int j = 0; j < OUT_BATCH; ++j) old[j] = base[(t0 + j) * 4];
#pragma unroll
        for (int j = 0; j < OUT_BATCH; ++j)
          atomic_add_bf16x2(base + (t0 + j) * 4, old[j], yacc[t0 + j][2 * half] * p, yacc[t0 + j][2 * half + 1] * p);
      }
    }
  }
}


extern "C" {
// Returns 0 on success, otherwise the cudaError_t of the failing call.
int mh_moe_chunk_fwd_launch(const void *x, const void *wg, const void *wu, const void *wd, void *y, const void *gather_ids,
                            const void *probs, const void *expert_offsets, const void *cu_tiles, int64_t stride_x_s,
                            int64_t stride_x_h, int64_t stride_y_s, int64_t stride_y_h, int32_t expert_base,
                            int32_t log2_experts_per_head, int32_t num_experts, int32_t deterministic, int32_t grid,
                            void *stream) {
  static bool configured = false;
  if (!configured) {
    cudaError_t err = cudaFuncSetAttribute(mh_moe_chunk_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (err != cudaSuccess) return static_cast<int>(err);
    configured = true;
  }
  mh_moe_chunk_fwd_kernel<<<grid, NTHREADS, SMEM_BYTES, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t *>(x), static_cast<const uint16_t *>(wg), static_cast<const uint16_t *>(wu),
      static_cast<const uint16_t *>(wd), static_cast<uint16_t *>(y), static_cast<const int32_t *>(gather_ids),
      static_cast<const float *>(probs), static_cast<const int64_t *>(expert_offsets),
      static_cast<const int32_t *>(cu_tiles), stride_x_s, stride_x_h, stride_y_s, stride_y_h, expert_base,
      log2_experts_per_head, num_experts, deterministic);
  return static_cast<int>(cudaGetLastError());
}
// NVFP4 variant: pg/pu/pd packed bytes, sg/su/sd block scales, s2* per-expert scales, all for the
// whole layer; expert_offsets and cu_tiles start at expert `expert_base`.
int mh_moe_nvfp4_fwd_launch(const void *x, const void *pg, const void *pu, const void *pd, const void *sg, const void *su,
                            const void *sd, const void *s2g, const void *s2u, const void *s2d, void *y,
                            const void *gather_ids, const void *probs, const void *expert_offsets, const void *cu_tiles,
                            int64_t stride_x_s, int64_t stride_x_h, int64_t stride_y_s, int64_t stride_y_h,
                            int32_t expert_base, int32_t log2_experts_per_head, int32_t num_experts,
                            int32_t deterministic, int32_t grid, void *stream) {
  static bool configured = false;
  if (!configured) {
    cudaError_t err = cudaFuncSetAttribute(mh_moe_nvfp4_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (err != cudaSuccess) return static_cast<int>(err);
    configured = true;
  }
  mh_moe_nvfp4_fwd_kernel<<<grid, NTHREADS, SMEM_BYTES, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t *>(x), static_cast<const uint8_t *>(pg), static_cast<const uint8_t *>(pu),
      static_cast<const uint8_t *>(pd), static_cast<const uint8_t *>(sg), static_cast<const uint8_t *>(su),
      static_cast<const uint8_t *>(sd), static_cast<const float *>(s2g), static_cast<const float *>(s2u),
      static_cast<const float *>(s2d), static_cast<uint16_t *>(y), static_cast<const int32_t *>(gather_ids),
      static_cast<const float *>(probs), static_cast<const int64_t *>(expert_offsets),
      static_cast<const int32_t *>(cu_tiles), stride_x_s, stride_x_h, stride_y_s, stride_y_h, expert_base,
      log2_experts_per_head, num_experts, deterministic);
  return static_cast<int>(cudaGetLastError());
}
int mh_moe_chunk_fwd_tile() { return TILE_T; }
int mh_moe_chunk_fwd_dims(int which) { return which == 0 ? D_HEAD : D_EXPERT; }
}
