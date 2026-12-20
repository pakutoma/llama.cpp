#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "mmq-mma-sm70.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdlib>

static constexpr int SM70_MMA_Q4K_WARPS = 8;

template <int N_PAD>
static __global__ void pack_x_and_zero_y_sm70_kernel(
        const float * __restrict__ X,
        uint4 * __restrict__ X_pack,
        float * __restrict__ Y,
        const int K,
        const int N,
        const int M,
        const int64_t stride_x,
        const int64_t stride_y,
        const int nz_tiles,
        const bool zero_y) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int k8  = K >> 3;
    const int slice_u4 = k8 * N_PAD;
    const int total_x  = nz_tiles * slice_u4;

    if (tid < total_x) {
        const int nz  = tid / slice_u4;
        const int rem = tid - nz * slice_u4;
        const int kv  = rem / N_PAD;
        const int nl  = rem - kv * N_PAD;
        const int n   = nz * N_PAD + nl;

        uint4 val;
        if (n < N) {
            const float4 * src = reinterpret_cast<const float4 *>(X + (int64_t) n * stride_x + (int64_t) kv * 8);
            const float4 v0 = src[0];
            const float4 v1 = src[1];
            const half2 h0 = __floats2half2_rn(v0.x, v0.y);
            const half2 h1 = __floats2half2_rn(v0.z, v0.w);
            const half2 h2 = __floats2half2_rn(v1.x, v1.y);
            const half2 h3 = __floats2half2_rn(v1.z, v1.w);
            val = make_uint4(
                *reinterpret_cast<const uint32_t *>(&h0),
                *reinterpret_cast<const uint32_t *>(&h1),
                *reinterpret_cast<const uint32_t *>(&h2),
                *reinterpret_cast<const uint32_t *>(&h3));
        } else {
            val = make_uint4(0, 0, 0, 0);
        }

        const int nt   = nl >> 3;
        const int s    = nl & 7;
        const int sw_s = s ^ ((kv & 2) << 1);
        X_pack[(size_t) nz * slice_u4 + (size_t) kv * N_PAD + nt * 8 + sw_s] = val;
    }

    if (zero_y) {
        const int stride = gridDim.x * blockDim.x;
        const int64_t total_y = (int64_t) N * M;
        if (stride_y == M && (((uintptr_t) Y) & 15) == 0) {
            const int64_t y4 = total_y >> 2;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 * Y4 = reinterpret_cast<float4 *>(Y);
            for (int64_t i = tid; i < y4; i += stride) {
                Y4[i] = z;
            }
            const int64_t rem_start = y4 << 2;
            for (int64_t i = rem_start + tid; i < total_y; i += stride) {
                Y[i] = 0.0f;
            }
        } else {
            for (int64_t i = tid; i < total_y; i += stride) {
                const int64_t n = i / M;
                const int64_t m = i - n * M;
                Y[n * stride_y + m] = 0.0f;
            }
        }
    }
}

static __device__ __forceinline__ void mma_m8n8k4_sm70(
        float c[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
#else
    GGML_UNUSED_VARS(c, a0, a1, b0, b1);
    __trap();
#endif
}

static __device__ __forceinline__ void dequant_4nibbles_sm70(
        const uint32_t q4_masked,
        const half2 d_sc2,
        const half2 neg_dmin2,
        const half2 c1024,
        uint32_t & a0,
        uint32_t & a1) {
    const uint32_t r0 = __byte_perm(q4_masked, 0x6400, 0x5150);
    const uint32_t r1 = __byte_perm(q4_masked, 0x6400, 0x5352);
    half2 h0 = __hsub2(*reinterpret_cast<const half2 *>(&r0), c1024);
    half2 h1 = __hsub2(*reinterpret_cast<const half2 *>(&r1), c1024);
    h0 = __hfma2(h0, d_sc2, neg_dmin2);
    h1 = __hfma2(h1, d_sc2, neg_dmin2);
    a0 = *reinterpret_cast<const uint32_t *>(&h0);
    a1 = *reinterpret_cast<const uint32_t *>(&h1);
}

template <int N_TILES, int WARPS_PER_CTA, int MIN_CTAS, bool USE_SPLIT_K>
static __global__ void __launch_bounds__(WARPS_PER_CTA * 32, MIN_CTAS)
q4k_mma_sm70_kernel(
        const char * __restrict__ W_bytes,
        const uint4 * __restrict__ X_pack,
        float * __restrict__ Y,
        const int M,
        const int K,
        const int N,
        const int64_t stride_w_bytes,
        const int64_t stride_y,
        const int split_k) {
    constexpr int N_PAD       = N_TILES * 8;
    constexpr int TOTAL_X_U4  = 32 * N_PAD;
    constexpr int CTA_THREADS = WARPS_PER_CTA * 32;
    constexpr int X_PER_T     = TOTAL_X_U4 / CTA_THREADS;

    __shared__ uint4 sX[2][TOTAL_X_U4];

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int s        = (lane & 3) + ((lane >> 4) << 2);
    const int lane_qp0 = lane & ~12;

    const int row_base = (blockIdx.x * WARPS_PER_CTA + warp_id) * 8;
    const int row      = row_base + s;
    const int nb       = K >> 8;
    const int nz       = blockIdx.z;
    const int n_base   = nz * N_PAD;

    int ib_start = 0;
    int ib_end   = nb;
    if constexpr (USE_SPLIT_K) {
        const int base = nb / split_k;
        const int rem  = nb - base * split_k;
        const int by   = blockIdx.y;
        ib_start = by * base + (by < rem ? by : rem);
        ib_end   = ib_start + base + (by < rem ? 1 : 0);
        if (ib_start >= ib_end) {
            return;
        }
    }

    const block_q4_K * W_row = reinterpret_cast<const block_q4_K *>(
        W_bytes + ((row < M) ? (int64_t) row * stride_w_bytes : 0));
    const uint4 * X_pack_slice = X_pack + (size_t) nz * (size_t) (K >> 3) * N_PAD;

    const int base_kv0       = ((qp >> 1) << 3) + ((qp & 1) << 1);
    const int half_sel_shift = (qp >> 1) << 4;
    const int swizzle_s      = s ^ ((qp & 1) << 2);

    float acc[N_TILES][8];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            acc[nt][i] = 0.0f;
        }
    }

    const half2 c1024 = __float2half2_rn(1024.0f);

    // Prologue: load first sX tile
    {
        const uint4 * Xp_blk = X_pack_slice + (size_t) (ib_start << 5) * N_PAD;
        #pragma unroll
        for (int k = 0; k < X_PER_T; k++) {
            sX[0][tid + k * CTA_THREADS] = __ldg(Xp_blk + tid + k * CTA_THREADS);
        }
    }
    __syncthreads();

    int buf = 0;
    for (int ib = ib_start; ib < ib_end; ib++) {
        uint4 x_next[X_PER_T];
        if (ib + 1 < ib_end) {
            const uint4 * Xp_next = X_pack_slice + (size_t) ((ib + 1) << 5) * N_PAD;
            #pragma unroll
            for (int k = 0; k < X_PER_T; k++) {
                x_next[k] = __ldg(Xp_next + tid + k * CTA_THREADS);
            }
        }

        const block_q4_K * blk = W_row + ib;
        const uint32_t * hdr   = reinterpret_cast<const uint32_t *>(blk);
        const uint32_t h_word  = __ldg(hdr + qp);
        const uint32_t dm_bits = __shfl_sync(0xffffffff, h_word, lane_qp0);
        const uint32_t sc0     = __shfl_sync(0xffffffff, h_word, lane_qp0 + 4);
        const uint32_t sc1     = __shfl_sync(0xffffffff, h_word, lane_qp0 + 8);
        const uint32_t sc2     = __shfl_sync(0xffffffff, h_word, lane_qp0 + 12);

        const uint4 * qs_ptr = reinterpret_cast<const uint4 *>(blk->qs);
        const uint4 q_first  = __ldg(qs_ptr + qp);
        const uint4 q_second = __ldg(qs_ptr + 4 + qp);

        const half2 dm     = *reinterpret_cast<const half2 *>(&dm_bits);
        const half2 d2     = __half2half2(dm.x);
        const half2 neg_m2 = __half2half2(__hneg(dm.y));

        const uint32_t scale_03 = sc0 & 0x3F3F3F3F;
        const uint32_t min_03   = sc1 & 0x3F3F3F3F;
        const uint32_t scale_47 = (sc2 & 0x0F0F0F0F) | ((sc0 >> 2) & 0x30303030);
        const uint32_t min_47   = ((sc2 >> 4) & 0x0F0F0F0F) | ((sc1 >> 2) & 0x30303030);

        uint32_t tmp;
        tmp = __byte_perm(scale_03 >> half_sel_shift, 0x6400, 0x5150);
        const half2 d_ab  = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&tmp), c1024), d2);
        tmp = __byte_perm(min_03   >> half_sel_shift, 0x6400, 0x5150);
        const half2 nm_ab = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&tmp), c1024), neg_m2);

        tmp = __byte_perm(scale_47 >> half_sel_shift, 0x6400, 0x5150);
        const half2 d_cd  = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&tmp), c1024), d2);
        tmp = __byte_perm(min_47   >> half_sel_shift, 0x6400, 0x5150);
        const half2 nm_cd = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&tmp), c1024), neg_m2);

        const half2 d_a = __half2half2(d_ab.x), nm_a = __half2half2(nm_ab.x);
        const half2 d_b = __half2half2(d_ab.y), nm_b = __half2half2(nm_ab.y);
        const half2 d_c = __half2half2(d_cd.x), nm_c = __half2half2(nm_cd.x);
        const half2 d_d = __half2half2(d_cd.y), nm_d = __half2half2(nm_cd.y);

        const uint4 * sX_cur = sX[buf];

        #define SM70_PROC16(Q, IS_HI, KV_LOC, D2, NM2) do { \
            uint32_t a0, a1; \
            uint4 bx0[N_TILES], bx1[N_TILES]; \
            _Pragma("unroll") \
            for (int nt = 0; nt < N_TILES; nt++) { \
                bx0[nt] = sX_cur[((KV_LOC) + 0) * N_PAD + nt * 8 + swizzle_s]; \
                bx1[nt] = sX_cur[((KV_LOC) + 1) * N_PAD + nt * 8 + swizzle_s]; \
            } \
            dequant_4nibbles_sm70((IS_HI ? ((Q).x >> 4) : (Q).x) & 0x0F0F0F0F, D2, NM2, c1024, a0, a1); \
            _Pragma("unroll") for (int nt = 0; nt < N_TILES; nt++) mma_m8n8k4_sm70(acc[nt], a0, a1, bx0[nt].x, bx0[nt].y); \
            dequant_4nibbles_sm70((IS_HI ? ((Q).y >> 4) : (Q).y) & 0x0F0F0F0F, D2, NM2, c1024, a0, a1); \
            _Pragma("unroll") for (int nt = 0; nt < N_TILES; nt++) mma_m8n8k4_sm70(acc[nt], a0, a1, bx0[nt].z, bx0[nt].w); \
            dequant_4nibbles_sm70((IS_HI ? ((Q).z >> 4) : (Q).z) & 0x0F0F0F0F, D2, NM2, c1024, a0, a1); \
            _Pragma("unroll") for (int nt = 0; nt < N_TILES; nt++) mma_m8n8k4_sm70(acc[nt], a0, a1, bx1[nt].x, bx1[nt].y); \
            dequant_4nibbles_sm70((IS_HI ? ((Q).w >> 4) : (Q).w) & 0x0F0F0F0F, D2, NM2, c1024, a0, a1); \
            _Pragma("unroll") for (int nt = 0; nt < N_TILES; nt++) mma_m8n8k4_sm70(acc[nt], a0, a1, bx1[nt].z, bx1[nt].w); \
        } while (0)

        SM70_PROC16(q_first,  0, base_kv0,      d_a, nm_a);
        SM70_PROC16(q_first,  1, base_kv0 + 4,  d_b, nm_b);
        SM70_PROC16(q_second, 0, base_kv0 + 16, d_c, nm_c);
        SM70_PROC16(q_second, 1, base_kv0 + 20, d_d, nm_d);
        #undef SM70_PROC16

        if (ib + 1 < ib_end) {
            uint4 * sX_nxt = sX[buf ^ 1];
            #pragma unroll
            for (int k = 0; k < X_PER_T; k++) {
                sX_nxt[tid + k * CTA_THREADS] = x_next[k];
            }
            __syncthreads();
            buf ^= 1;
        }
    }

    // Reduce across the 4 quadpairs in the warp
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float v = acc[nt][i];
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            acc[nt][i] = v;
        }
    }

    if (qp == 0) {
        const int m_lo = row_base + (s & 5);
        const int m_hi = m_lo + 2;
        const int n_s  = (s & 2);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt++) {
            const int n0 = n_base + nt * 8 + n_s;
            const int n1 = n0 + 1;
            const int n4 = n0 + 4;
            const int n5 = n0 + 5;
            auto store = [&](const int m, const int n, const float v) {
                if (m < M && n < N) {
                    if constexpr (USE_SPLIT_K) {
                        atomicAdd(&Y[(int64_t) n * stride_y + m], v);
                    } else {
                        Y[(int64_t) n * stride_y + m] = v;
                    }
                }
            };
            store(m_lo, n0, acc[nt][0]);
            store(m_lo, n1, acc[nt][1]);
            store(m_lo, n4, acc[nt][4]);
            store(m_lo, n5, acc[nt][5]);
            store(m_hi, n0, acc[nt][2]);
            store(m_hi, n1, acc[nt][3]);
            store(m_hi, n4, acc[nt][6]);
            store(m_hi, n5, acc[nt][7]);
        }
    }
}

bool ggml_cuda_should_use_mmq_mma_sm70(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        const int cc) {
    static const bool disabled = []() {
        const char * env = getenv("GGML_CUDA_DISABLE_SM70_MMA_Q4K");
        return env != nullptr && std::atoi(env) != 0;
    }();
    if (disabled || cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_prec prec_src1 = ggml_prec_get_src(dst, 1);
    if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] < QK_K || src0->ne[0] % QK_K != 0 || src0->ne[1] <= 0) {
        return false;
    }
    const int64_t ne11 = src1->ne[1];
    if (ne11 < 3 || ne11 > 128) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q4_K) || src0->nb[1] % 16 != 0) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 16) || !ggml_cuda_is_aligned(src1, 16)) {
        return false;
    }
    return true;
}

template <int N_TILES, int MIN_CTAS>
static void launch_mmq_mma_sm70(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    constexpr int N_PAD        = N_TILES * 8;
    constexpr int ROWS_PER_CTA = SM70_MMA_Q4K_WARPS * 8;

    const int K  = (int) src0->ne[0];
    const int M  = (int) src0->ne[1];
    const int N  = (int) src1->ne[1];
    const int nb = K / QK_K;

    const int64_t stride_w_bytes = (int64_t) src0->nb[1];
    const int64_t stride_x       = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t stride_y       = (int64_t) (dst->nb[1]  / sizeof(float));

    const int gx       = (M + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const int nz_tiles = (N + N_PAD - 1) / N_PAD;
    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;

    const int base_ctas   = gx * nz_tiles;
    const int target_ctas = nsm * 4;
    int split_k = 1;
    if (base_ctas < nsm * 3 && nb >= 6) {
        split_k = std::max(1, (target_ctas + base_ctas / 2) / base_ctas);
        split_k = std::min(split_k, std::min(16, nb / 3));
    }

    const size_t x_pack_u4 = (size_t) nz_tiles * (size_t) (K >> 3) * N_PAD;
    ggml_cuda_pool_alloc<uint4> x_pack_buf(ctx.pool(), x_pack_u4);

    cudaStream_t stream = ctx.stream();
    const bool zero_y = (split_k > 1);
    const int pack_x_blocks = (int) ((x_pack_u4 + 255) / 256);
    const int zero_y_blocks = zero_y ? std::min(160, (int) (((int64_t) N * M + 1023) / 1024)) : 0;
    const int pack_blocks   = std::max(1, std::max(pack_x_blocks, zero_y_blocks));

    pack_x_and_zero_y_sm70_kernel<N_PAD><<<pack_blocks, 256, 0, stream>>>(
        (const float *) src1->data,
        x_pack_buf.get(),
        (float *) dst->data,
        K, N, M,
        stride_x, stride_y,
        nz_tiles, zero_y);

    const dim3 grid(gx, split_k, nz_tiles);
    const dim3 block(SM70_MMA_Q4K_WARPS * 32);

    if (split_k > 1) {
        q4k_mma_sm70_kernel<N_TILES, SM70_MMA_Q4K_WARPS, MIN_CTAS, true><<<grid, block, 0, stream>>>(
            (const char *) src0->data,
            x_pack_buf.get(),
            (float *) dst->data,
            M, K, N,
            stride_w_bytes, stride_y,
            split_k);
    } else {
        q4k_mma_sm70_kernel<N_TILES, SM70_MMA_Q4K_WARPS, MIN_CTAS, false><<<grid, block, 0, stream>>>(
            (const char *) src0->data,
            x_pack_buf.get(),
            (float *) dst->data,
            M, K, N,
            stride_w_bytes, stride_y,
            1);
    }
}

void ggml_cuda_mul_mat_q_mma_sm70(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (src1->ne[1] <= 8) {
        launch_mmq_mma_sm70<1, 4>(ctx, src0, src1, dst);
    } else {
        launch_mmq_mma_sm70<2, 3>(ctx, src0, src1, dst);
    }
}
