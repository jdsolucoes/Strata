// engine/src/inkling2/vulkan/shaders/common.glsl - Shared Vulkan 1.2 BDA types, wave-portable reductions & codecs
// Compatible with wave32 (NVIDIA/RDNA), wave64 (AMD Polaris/GCN/CDNA), and SG16 (Intel Arc). Zero shaderFloat16 dependency.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#ifndef STRATA_USE_SUBGROUP_ARITH
#define STRATA_USE_SUBGROUP_ARITH 1
#endif
#if STRATA_USE_SUBGROUP_ARITH
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#endif

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer F32x4Buf { vec4 d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32Buf { float d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32Buf { int d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buf { uint d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buf { uint64_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16Buf { uint16_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8Buf  { uint8_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8Buf  { int8_t d[]; };

// Format constants matching ink_manifest.h::WFmt
const int FMT_S1_25 = 0;
const int FMT_S1_5  = 1;
const int FMT_S2    = 2;
const int FMT_S3    = 3;
const int FMT_S4    = 4;
const int FMT_S5    = 5;
const int FMT_S6    = 6;
const int FMT_S8    = 8;
const int FMT_SF4   = 15;
const int FMT_MX8   = 16;
const int FMT_GGUF  = 20;
const int FMT_Q8ROW = 100;
const int FMT_F32   = 101;
const int FMT_BF16  = 102;
const int FMT_F16   = 103;

// Portable workgroup reductions:
//   STRATA_USE_SUBGROUP_ARITH=1: hardware subgroupAdd/Max/Min with zero-barrier wave64 single-subgroup
//     fast path, cross-subgroup subgroup reduction, paired 2-channel reduction, and ping-pong single-barrier loop reduction.
//   STRATA_USE_SUBGROUP_ARITH=0: portable Vulkan 1.2 core shared-memory binary tree fallback (works without ARITHMETIC_BIT).
#if STRATA_USE_SUBGROUP_ARITH

shared float g_wg_red[32];
shared uint  g_wg_ured[32];

float wg_sum(float v) {
    float s = subgroupAdd(v);
    uint nsg = gl_NumSubgroups;
    if (nsg == 1u) return s;
    if (subgroupElect()) g_wg_red[gl_SubgroupID] = s;
    barrier();
    float tot = 0.0;
    for (uint i = 0u; i < nsg; ++i) tot += g_wg_red[i];
    barrier();
    return tot;
}

float wg_max(float v) {
    float m = subgroupMax(v);
    uint nsg = gl_NumSubgroups;
    if (nsg == 1u) return m;
    if (subgroupElect()) g_wg_red[gl_SubgroupID] = m;
    barrier();
    float mx = g_wg_red[0];
    for (uint i = 1u; i < nsg; ++i) mx = max(mx, g_wg_red[i]);
    barrier();
    return mx;
}

uint wg_min_u32(uint v) {
    uint m = subgroupMin(v);
    uint nsg = gl_NumSubgroups;
    if (nsg == 1u) return m;
    if (subgroupElect()) g_wg_ured[gl_SubgroupID] = m;
    barrier();
    uint mn = g_wg_ured[0];
    for (uint i = 1u; i < nsg; ++i) mn = min(mn, g_wg_ured[i]);
    barrier();
    return mn;
}

// Zero-barrier 32-lane row reduction for local_size = (32, 4, 1) workgroups (works on wave32 and wave64).
float row32_sum(float v, uint lane, uint wy) {
    if (gl_SubgroupSize <= 32u) {
        return subgroupAdd(v);
    }
    bool is_odd = ((wy & 1u) != 0u);
    float d0 = subgroupAdd(is_odd ? 0.0 : v);
    float d1 = subgroupAdd(is_odd ? v : 0.0);
    return is_odd ? d1 : d0;
}

#else

#ifndef STRATA_WG_SIZE
#define STRATA_WG_SIZE 256u
#endif

shared float g_wg_red[STRATA_WG_SIZE];
shared uint  g_wg_ured[STRATA_WG_SIZE];

float wg_sum(float v) {
    uint tid = gl_LocalInvocationIndex;
    g_wg_red[tid] = v;
    barrier();
    for (uint stride = STRATA_WG_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) g_wg_red[tid] += g_wg_red[tid + stride];
        barrier();
    }
    float tot = g_wg_red[0u];
    barrier();
    return tot;
}

float wg_max(float v) {
    uint tid = gl_LocalInvocationIndex;
    g_wg_red[tid] = v;
    barrier();
    for (uint stride = STRATA_WG_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) g_wg_red[tid] = max(g_wg_red[tid], g_wg_red[tid + stride]);
        barrier();
    }
    float mx = g_wg_red[0u];
    barrier();
    return mx;
}

uint wg_min_u32(uint v) {
    uint tid = gl_LocalInvocationIndex;
    g_wg_ured[tid] = v;
    barrier();
    for (uint stride = STRATA_WG_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) g_wg_ured[tid] = min(g_wg_ured[tid], g_wg_ured[tid + stride]);
        barrier();
    }
    uint mn = g_wg_ured[0u];
    barrier();
    return mn;
}

shared float g_row32_red[8][32];

float row32_sum(float v, uint lane, uint wy) {
    g_row32_red[wy][lane] = v;
    barrier();
    for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) g_row32_red[wy][lane] += g_row32_red[wy][lane + stride];
        barrier();
    }
    float res = g_row32_red[wy][0u];
    barrier();
    return res;
}

#endif

// ---- Scalar Format Conversions (FP32 ALU only, zero shaderFloat16 required) ----

float bf16_to_f32(uint16_t b) {
    return uintBitsToFloat(uint(b) << 16u);
}

uint16_t f32_to_bf16(float f) {
    uint u = floatBitsToUint(f);
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16u);
}

float fp16_to_f32(uint16_t h) {
    return unpackHalf2x16(uint(h)).x;
}

uint16_t f32_to_fp16(float f) {
    uint u = floatBitsToUint(f);
    uint sign = (u >> 16u) & 0x8000u;
    int exp = int((u >> 23u) & 0xFFu) - 127 + 15;
    uint mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint shift = uint(14 - exp);
        return uint16_t(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | ((uint(exp) << 10u) + ((mant + 0x1000u) >> 13u)));
}

uint16_t load_u16_unaligned(uint64_t addr) {
    U8Buf b = U8Buf(addr);
    return uint16_t(uint(b.d[0u]) | (uint(b.d[1u]) << 8u));
}

float e4m3_to_f32(uint c) {
    uint mag = c & 0x7Fu;
    uint exp = mag >> 3u;
    uint man = mag & 7u;
    float v = (exp == 0u) ? (float(man) * (1.0 / 512.0))
                          : uintBitsToFloat(((exp + 120u) << 23u) | (man << 20u));
    v = (mag == 0x7Fu) ? 0.0 : v;
    return uintBitsToFloat(floatBitsToUint(v) ^ ((c & 0x80u) << 24u));
}

uint8_t f32_to_fp8_e4m3(float x) {
    uint u = floatBitsToUint(x);
    uint sign = (u >> 24u) & 0x80u;
    float ax = abs(x);
    if (!(ax > 0.0)) return uint8_t(sign);
    if (ax >= 448.0) return uint8_t(sign | 0x7Eu);
    if (ax < 0.015625) {
        uint m = min(7u, uint(roundEven(ax * 512.0)));
        return uint8_t(sign | m);
    }
    uint ua = floatBitsToUint(ax);
    int exp = int((ua >> 23u) & 0xFFu) - 120;
    uint frac = ua & 0x7FFFFFu;
    uint man = frac >> 20u;
    uint rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && ((man & 1u) != 0u))) {
        ++man;
        if (man >= 8u) { man = 0u; ++exp; }
    }
    if (exp >= 15 && man >= 7u) return uint8_t(sign | 0x7Eu);
    if (exp <= 0) return uint8_t(sign);
    return uint8_t(sign | (uint(exp) << 3u) | man);
}

float ue8m0_to_f32(uint e) {
    if (e == 0u) return 5.877471754111438e-39;
    if (e == 255u) return 0.0;
    return uintBitsToFloat(e << 23u);
}

float e2m1_to_f32(uint n) {
    uint mag = n & 7u;
    uint exp = mag >> 1u;
    uint man = mag & 1u;
    float v = (exp == 0u) ? (float(man) * 0.5)
                          : uintBitsToFloat(((exp + 126u) << 23u) | (man << 22u));
    return uintBitsToFloat(floatBitsToUint(v) ^ ((n & 8u) << 28u));
}

vec4 e2m1_unpack4(uint w16) {
    return vec4(e2m1_to_f32(w16 & 15u),
                e2m1_to_f32((w16 >> 4u) & 15u),
                e2m1_to_f32((w16 >> 8u) & 15u),
                e2m1_to_f32((w16 >> 12u) & 15u));
}

// Exact SITU(g, u, beta=4.0, lb=25.0)
float situ_act(float g, float u) {
    float sig = 1.0 / (1.0 + exp(-g));
    float g_act = 4.0 * tanh(clamp(g * 0.25, -15.0, 15.0)) * sig;
    float u_act = 25.0 * tanh(clamp(u * 0.04, -15.0, 15.0));
    return g_act * u_act;
}

// ---- Native .strata S_K Super-Block Helpers (QK_S=256, 4 x 64 sub-groups) ----

uint sk_sb_bytes(int code) {
    if (code == FMT_S1_25) return 48u;
    if (code == FMT_S1_5)  return 58u;
    if (code == FMT_S2)    return 70u;
    if (code == FMT_S3)    return 102u;
    if (code == FMT_S4)    return 134u;
    if (code == FMT_S5)    return 166u;
    if (code == FMT_S6)    return 198u;
    if (code == FMT_S8)    return 262u;
    return 0u;
}

// Exact S1_25 4D lattice codebook matching sk_codecs.cpp (pure ALU, zero private array spill on RADV/ACO)
vec4 s125_codebook(uint cidx) {
    if (cidx < 16u) {
        return vec4(((cidx & 8u) != 0u) ? 1.0 : -1.0,
                    ((cidx & 4u) != 0u) ? 1.0 : -1.0,
                    ((cidx & 2u) != 0u) ? 1.0 : -1.0,
                    ((cidx & 1u) != 0u) ? 1.0 : -1.0);
    }
    if (cidx < 24u) {
        float s = ((cidx & 1u) == 0u) ? 2.0 : -2.0;
        uint p = (cidx - 16u) >> 1u;
        return vec4(p == 0u ? s : 0.0, p == 1u ? s : 0.0, p == 2u ? s : 0.0, p == 3u ? s : 0.0);
    }
    if (cidx == 25u) return vec4( 2.0,  2.0,  0.0,  0.0);
    if (cidx == 26u) return vec4(-2.0, -2.0,  0.0,  0.0);
    if (cidx == 27u) return vec4( 0.0,  0.0,  2.0,  2.0);
    if (cidx == 28u) return vec4( 0.0,  0.0, -2.0, -2.0);
    if (cidx == 29u) return vec4( 2.0, -2.0,  0.0,  0.0);
    if (cidx == 30u) return vec4( 0.0,  0.0,  2.0, -2.0);
    if (cidx == 31u) return vec4( 2.0,  0.0,  2.0,  0.0);
    return vec4(0.0);
}

// Wave-uniform 6-byte S_K header load: [u16 D, u8 sub0..3], returning D * (sub[s] / 255.0).
// Every S_K superblock address is guaranteed 2-byte aligned (even sb_bytes and >=256B base alignment),
// so one aligned 32-bit load + one aligned 16-bit load stays strictly inside [sb_addr, sb_addr + 6).
float sk_load_sub_scale(uint64_t sb_addr, uint sub) {
    uint d_bits;
    uint subs;
    if ((sb_addr & 2ul) == 0ul) {
        uint w0 = U32Buf(sb_addr).d[0u];
        uint h2 = uint(U16Buf(sb_addr + 4ul).d[0u]);
        d_bits = w0 & 0xFFFFu;
        subs = (w0 >> 16u) | (h2 << 16u);
    } else {
        d_bits = uint(U16Buf(sb_addr).d[0u]);
        subs = U32Buf(sb_addr + 2ul).d[0u];
    }
    float D = unpackHalf2x16(d_bits).x;
    return D * (float((subs >> (sub * 8u)) & 0xFFu) * (1.0 / 255.0));
}

// Packed 4-element S_K decoders for thread tid in [0..63] -> elements j = 4*tid + 0..3 (same sub-block tid >> 4).
// All 4 elements share one hoisted superblock/sub-block scale and coalesce contiguous loads across the wave.

vec4 sk_decode4_s2(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    uint b = uint(U8Buf(sb_addr + 6ul).d[tid]);
    vec4 q = vec4(float(b & 3u), float((b >> 2u) & 3u), float((b >> 4u) & 3u), float(b >> 6u));
    return (q - 1.5) * eff;
}

vec4 sk_decode4_s3(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    U8Buf pl = U8Buf(sb_addr + 6ul);
    uint b = uint(pl.d[tid]);
    uint hb = uint(pl.d[64u + (tid >> 1u)]);
    uint hs = (tid & 1u) * 4u;
    uint q0 = (b & 3u)         | (((hb >> (hs + 0u)) & 1u) << 2u);
    uint q1 = ((b >> 2u) & 3u) | (((hb >> (hs + 1u)) & 1u) << 2u);
    uint q2 = ((b >> 4u) & 3u) | (((hb >> (hs + 2u)) & 1u) << 2u);
    uint q3 = (b >> 6u)        | (((hb >> (hs + 3u)) & 1u) << 2u);
    return (vec4(float(q0), float(q1), float(q2), float(q3)) - 3.5) * eff;
}

vec4 sk_decode4_s4(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    uint lo16 = uint(U16Buf(sb_addr + 6ul).d[tid]);
    vec4 q = vec4(float(lo16 & 15u), float((lo16 >> 4u) & 15u),
                  float((lo16 >> 8u) & 15u), float(lo16 >> 12u));
    return (q - 7.5) * eff;
}

vec4 sk_decode4_s5(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint lo16 = uint(U16Buf(pl_addr).d[tid]);
    uint hb = uint(U8Buf(pl_addr).d[128u + (tid >> 1u)]);
    uint hs = (tid & 1u) * 4u;
    uint q0 = (lo16 & 15u)         | (((hb >> (hs + 0u)) & 1u) << 4u);
    uint q1 = ((lo16 >> 4u) & 15u) | (((hb >> (hs + 1u)) & 1u) << 4u);
    uint q2 = ((lo16 >> 8u) & 15u) | (((hb >> (hs + 2u)) & 1u) << 4u);
    uint q3 = (lo16 >> 12u)        | (((hb >> (hs + 3u)) & 1u) << 4u);
    return (vec4(float(q0), float(q1), float(q2), float(q3)) - 15.5) * eff;
}

vec4 sk_decode4_s6(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint lo16 = uint(U16Buf(pl_addr).d[tid]);
    uint hb = uint(U8Buf(pl_addr).d[128u + tid]);
    uint q0 = (lo16 & 15u)         | ((hb & 3u) << 4u);
    uint q1 = ((lo16 >> 4u) & 15u) | (((hb >> 2u) & 3u) << 4u);
    uint q2 = ((lo16 >> 8u) & 15u) | (((hb >> 4u) & 3u) << 4u);
    uint q3 = (lo16 >> 12u)        | ((hb >> 6u) << 4u);
    return (vec4(float(q0), float(q1), float(q2), float(q3)) - 31.5) * eff;
}

vec4 sk_decode4_s8(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint w32;
    if ((pl_addr & 2ul) == 0ul) {
        w32 = U32Buf(pl_addr).d[tid];
    } else {
        U16Buf p16 = U16Buf(pl_addr);
        w32 = uint(p16.d[2u * tid]) | (uint(p16.d[2u * tid + 1u]) << 16u);
    }
    int w = int(w32);
    return vec4(
        float(bitfieldExtract(w, 0, 8)),
        float(bitfieldExtract(w, 8, 8)),
        float(bitfieldExtract(w, 16, 8)),
        float(bitfieldExtract(w, 24, 8))
    ) * eff;
}

float sk_trit_val(uint v, uint rem) {
    if (v >= 243u) return 0.0;
    for (uint k = 0u; k < rem; ++k) v /= 3u;
    return float(int(v % 3u) - 1);
}

vec4 sk_decode4_s15(uint64_t sb_addr, uint tid) {
    float eff = sk_load_sub_scale(sb_addr, tid >> 4u);
    U8Buf pl = U8Buf(sb_addr + 6ul);
    uint j0 = tid << 2u;
    uint g0 = j0 / 5u;
    uint r0 = j0 - g0 * 5u;
    uint v0 = uint(pl.d[g0]);
    uint v1 = (r0 >= 2u) ? uint(pl.d[g0 + 1u]) : v0;
    float t0 = sk_trit_val(v0, r0);
    float t1 = (r0 + 1u < 5u) ? sk_trit_val(v0, r0 + 1u) : sk_trit_val(v1, r0 - 4u);
    float t2 = (r0 + 2u < 5u) ? sk_trit_val(v0, r0 + 2u) : sk_trit_val(v1, r0 - 3u);
    float t3 = (r0 + 3u < 5u) ? sk_trit_val(v0, r0 + 3u) : sk_trit_val(v1, r0 - 2u);
    return vec4(t0, t1, t2, t3) * eff;
}

vec4 sk_decode4_s125(uint64_t sb_addr, uint tid) {
    uint sub = tid >> 4u;
    float eff = sk_load_sub_scale(sb_addr, sub);
    U8Buf pl = U8Buf(sb_addr + 6ul);
    uint g = tid >> 3u;
    uint qidx = tid & 7u;
    uint gp = g * 5u;
    uint64_t bits40 = uint64_t(pl.d[gp])
                    | (uint64_t(pl.d[gp + 1u]) << 8ul)
                    | (uint64_t(pl.d[gp + 2u]) << 16ul)
                    | (uint64_t(pl.d[gp + 3u]) << 24ul)
                    | (uint64_t(pl.d[gp + 4u]) << 32ul);
    uint cidx = uint((bits40 >> uint64_t(5u * qidx)) & 31ul);
    uint fbyte = uint(pl.d[40u + (sub >> 1u)]);
    uint fnib = ((sub & 1u) == 0u) ? (fbyte & 15u) : (fbyte >> 4u);
    float sc = eff * (0.5 + float(fnib) * (1.0 / 15.0));
    return s125_codebook(cidx) * sc;
}

vec4 sk_decode4(uint64_t sb_addr, int code, uint tid) {
    if (code == FMT_S2)    return sk_decode4_s2(sb_addr, tid);
    if (code == FMT_S3)    return sk_decode4_s3(sb_addr, tid);
    if (code == FMT_S6)    return sk_decode4_s6(sb_addr, tid);
    if (code == FMT_S4)    return sk_decode4_s4(sb_addr, tid);
    if (code == FMT_S5)    return sk_decode4_s5(sb_addr, tid);
    if (code == FMT_S8)    return sk_decode4_s8(sb_addr, tid);
    if (code == FMT_S1_5)  return sk_decode4_s15(sb_addr, tid);
    if (code == FMT_S1_25) return sk_decode4_s125(sb_addr, tid);
    return vec4(0.0);
}

// Packed 8-element S_K decoders for 32-lane warp (lane in [0..31] -> elements j = 8*lane + 0..7, all in sub = lane >> 3).
// Halves superblock header loads and coalesces full 16-bit/8-bit payload words across 32 lanes.

void sk_decode8_s2(uint64_t sb_addr, uint lane, out vec4 w0, out vec4 w1) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint b16 = uint(U16Buf(sb_addr + 6ul).d[lane]);
    w0 = (vec4(float(b16 & 3u), float((b16 >> 2u) & 3u),
               float((b16 >> 4u) & 3u), float((b16 >> 6u) & 3u)) - 1.5) * eff;
    w1 = (vec4(float((b16 >> 8u) & 3u), float((b16 >> 10u) & 3u),
               float((b16 >> 12u) & 3u), float(b16 >> 14u)) - 1.5) * eff;
}

void sk_decode8_s3(uint64_t sb_addr, uint lane, out vec4 w0, out vec4 w1) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint b16 = uint(U16Buf(pl_addr).d[lane]);
    uint hb = uint(U8Buf(pl_addr + 64ul).d[lane]);
    uint q0 = (b16 & 3u)          | ((hb & 1u) << 2u);
    uint q1 = ((b16 >> 2u) & 3u)  | (((hb >> 1u) & 1u) << 2u);
    uint q2 = ((b16 >> 4u) & 3u)  | (((hb >> 2u) & 1u) << 2u);
    uint q3 = ((b16 >> 6u) & 3u)  | (((hb >> 3u) & 1u) << 2u);
    uint q4 = ((b16 >> 8u) & 3u)  | (((hb >> 4u) & 1u) << 2u);
    uint q5 = ((b16 >> 10u) & 3u) | (((hb >> 5u) & 1u) << 2u);
    uint q6 = ((b16 >> 12u) & 3u) | (((hb >> 6u) & 1u) << 2u);
    uint q7 = (b16 >> 14u)        | (((hb >> 7u) & 1u) << 2u);
    w0 = (vec4(float(q0), float(q1), float(q2), float(q3)) - 3.5) * eff;
    w1 = (vec4(float(q4), float(q5), float(q6), float(q7)) - 3.5) * eff;
}

void sk_decode8(uint64_t sb_addr, int code, uint lane, out vec4 w0, out vec4 w1) {
    if (code == FMT_S2) { sk_decode8_s2(sb_addr, lane, w0, w1); return; }
    if (code == FMT_S3) { sk_decode8_s3(sb_addr, lane, w0, w1); return; }
    w0 = sk_decode4(sb_addr, code, lane << 1u);
    w1 = sk_decode4(sb_addr, code, (lane << 1u) + 1u);
}

// Low-register half-by-half 4-element unpackers from 8-weight lane payload words (for 2-row/gate+up x-reuse).
vec4 sk_unpack4_s2_lo(uint b16, float eff) {
    return (vec4(float(b16 & 3u), float((b16 >> 2u) & 3u),
                 float((b16 >> 4u) & 3u), float((b16 >> 6u) & 3u)) - 1.5) * eff;
}
vec4 sk_unpack4_s2_hi(uint b16, float eff) {
    return (vec4(float((b16 >> 8u) & 3u), float((b16 >> 10u) & 3u),
                 float((b16 >> 12u) & 3u), float(b16 >> 14u)) - 1.5) * eff;
}
vec4 sk_unpack4_s3_lo(uint b16, uint hb, float eff) {
    return (vec4(float((b16 & 3u)          | ((hb & 1u) << 2u)),
                 float(((b16 >> 2u) & 3u)  | (((hb >> 1u) & 1u) << 2u)),
                 float(((b16 >> 4u) & 3u)  | (((hb >> 2u) & 1u) << 2u)),
                 float(((b16 >> 6u) & 3u)  | (((hb >> 3u) & 1u) << 2u))) - 3.5) * eff;
}
vec4 sk_unpack4_s3_hi(uint b16, uint hb, float eff) {
    return (vec4(float(((b16 >> 8u) & 3u)  | (((hb >> 4u) & 1u) << 2u)),
                 float(((b16 >> 10u) & 3u) | (((hb >> 5u) & 1u) << 2u)),
                 float(((b16 >> 12u) & 3u) | (((hb >> 6u) & 1u) << 2u)),
                 float((b16 >> 14u)        | (((hb >> 7u) & 1u) << 2u))) - 3.5) * eff;
}

// Fused 8-weight S2/S3 dot product: factors out -bias*xsum and *eff (1 fmul + 1 fma vs 8 fsub + 8 fmul)
// and processes 4 weights at a time to halve peak live weight registers.
float sk_dot8_s2(uint64_t sb_addr, uint lane, vec4 xv0, vec4 xv1, float xsum) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint b16 = uint(U16Buf(sb_addr + 6ul).d[lane]);
    vec4 q0 = vec4(float(b16 & 3u), float((b16 >> 2u) & 3u),
                   float((b16 >> 4u) & 3u), float((b16 >> 6u) & 3u));
    float acc = dot(q0, xv0);
    vec4 q1 = vec4(float((b16 >> 8u) & 3u), float((b16 >> 10u) & 3u),
                   float((b16 >> 12u) & 3u), float(b16 >> 14u));
    return (acc + dot(q1, xv1) - 1.5 * xsum) * eff;
}

float sk_dot8_s3(uint64_t sb_addr, uint lane, vec4 xv0, vec4 xv1, float xsum) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint b16 = uint(U16Buf(pl_addr).d[lane]);
    uint hb = uint(U8Buf(pl_addr + 64ul).d[lane]);
    vec4 q0 = vec4(float((b16 & 3u)          | ((hb & 1u) << 2u)),
                   float(((b16 >> 2u) & 3u)  | (((hb >> 1u) & 1u) << 2u)),
                   float(((b16 >> 4u) & 3u)  | (((hb >> 2u) & 1u) << 2u)),
                   float(((b16 >> 6u) & 3u)  | (((hb >> 3u) & 1u) << 2u)));
    float acc = dot(q0, xv0);
    vec4 q1 = vec4(float(((b16 >> 8u) & 3u)  | (((hb >> 4u) & 1u) << 2u)),
                   float(((b16 >> 10u) & 3u) | (((hb >> 5u) & 1u) << 2u)),
                   float(((b16 >> 12u) & 3u) | (((hb >> 6u) & 1u) << 2u)),
                   float((b16 >> 14u)        | (((hb >> 7u) & 1u) << 2u)));
    return (acc + dot(q1, xv1) - 3.5 * xsum) * eff;
}

float sk_dot8_s4(uint64_t sb_addr, uint lane, vec4 xv0, vec4 xv1, float xsum) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint w32;
    if ((pl_addr & 2ul) == 0ul) {
        w32 = U32Buf(pl_addr).d[lane];
    } else {
        U16Buf p16 = U16Buf(pl_addr);
        w32 = uint(p16.d[2u * lane]) | (uint(p16.d[2u * lane + 1u]) << 16u);
    }
    vec4 q0 = vec4(float(w32 & 15u), float((w32 >> 4u) & 15u),
                   float((w32 >> 8u) & 15u), float((w32 >> 12u) & 15u));
    float acc = dot(q0, xv0);
    vec4 q1 = vec4(float((w32 >> 16u) & 15u), float((w32 >> 20u) & 15u),
                   float((w32 >> 24u) & 15u), float(w32 >> 28u));
    return (acc + dot(q1, xv1) - 7.5 * xsum) * eff;
}

void sk_decode8_s4(uint64_t sb_addr, uint lane, out vec4 w0, out vec4 w1) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint w32;
    if ((pl_addr & 2ul) == 0ul) {
        w32 = U32Buf(pl_addr).d[lane];
    } else {
        U16Buf p16 = U16Buf(pl_addr);
        w32 = uint(p16.d[2u * lane]) | (uint(p16.d[2u * lane + 1u]) << 16u);
    }
    w0 = (vec4(float(w32 & 15u), float((w32 >> 4u) & 15u),
               float((w32 >> 8u) & 15u), float((w32 >> 12u) & 15u)) - 7.5) * eff;
    w1 = (vec4(float((w32 >> 16u) & 15u), float((w32 >> 20u) & 15u),
               float((w32 >> 24u) & 15u), float(w32 >> 28u)) - 7.5) * eff;
}

float sk_dot8_s6(uint64_t sb_addr, uint lane, vec4 xv0, vec4 xv1, float xsum) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint lo32;
    if ((pl_addr & 2ul) == 0ul) {
        lo32 = U32Buf(pl_addr).d[lane];
    } else {
        U16Buf p16 = U16Buf(pl_addr);
        lo32 = uint(p16.d[2u * lane]) | (uint(p16.d[2u * lane + 1u]) << 16u);
    }
    uint hi16 = uint(U16Buf(pl_addr + 128ul).d[lane]);
    vec4 q0 = vec4(float((lo32 & 15u)          | ((hi16 & 3u) << 4u)),
                   float(((lo32 >> 4u) & 15u)  | (((hi16 >> 2u) & 3u) << 4u)),
                   float(((lo32 >> 8u) & 15u)  | (((hi16 >> 4u) & 3u) << 4u)),
                   float(((lo32 >> 12u) & 15u) | (((hi16 >> 6u) & 3u) << 4u)));
    float acc = dot(q0, xv0);
    vec4 q1 = vec4(float(((lo32 >> 16u) & 15u) | (((hi16 >> 8u) & 3u) << 4u)),
                   float(((lo32 >> 20u) & 15u) | (((hi16 >> 10u) & 3u) << 4u)),
                   float(((lo32 >> 24u) & 15u) | (((hi16 >> 12u) & 3u) << 4u)),
                   float((lo32 >> 28u)         | ((hi16 >> 14u) << 4u)));
    return (acc + dot(q1, xv1) - 31.5 * xsum) * eff;
}

void sk_decode8_s6(uint64_t sb_addr, uint lane, out vec4 w0, out vec4 w1) {
    float eff = sk_load_sub_scale(sb_addr, lane >> 3u);
    uint64_t pl_addr = sb_addr + 6ul;
    uint lo32;
    if ((pl_addr & 2ul) == 0ul) {
        lo32 = U32Buf(pl_addr).d[lane];
    } else {
        U16Buf p16 = U16Buf(pl_addr);
        lo32 = uint(p16.d[2u * lane]) | (uint(p16.d[2u * lane + 1u]) << 16u);
    }
    uint hi16 = uint(U16Buf(pl_addr + 128ul).d[lane]);
    w0 = (vec4(float((lo32 & 15u)          | ((hi16 & 3u) << 4u)),
               float(((lo32 >> 4u) & 15u)  | (((hi16 >> 2u) & 3u) << 4u)),
               float(((lo32 >> 8u) & 15u)  | (((hi16 >> 4u) & 3u) << 4u)),
               float(((lo32 >> 12u) & 15u) | (((hi16 >> 6u) & 3u) << 4u))) - 31.5) * eff;
    w1 = (vec4(float(((lo32 >> 16u) & 15u) | (((hi16 >> 8u) & 3u) << 4u)),
               float(((lo32 >> 20u) & 15u) | (((hi16 >> 10u) & 3u) << 4u)),
               float(((lo32 >> 24u) & 15u) | (((hi16 >> 12u) & 3u) << 4u)),
               float((lo32 >> 28u)         | ((hi16 >> 14u) << 4u))) - 31.5) * eff;
}

// Decode 1 weight at element j in [0..255] from a super-block at 64-bit device address sb_addr.
float sk_decode_elem(uint64_t sb_addr, int code, uint j) {
    U8Buf sb = U8Buf(sb_addr);
    float D = fp16_to_f32(load_u16_unaligned(sb_addr));
    uint sub = j >> 6u;  // 0..3
    float eff = D * (float(uint(sb.d[2u + sub])) * (1.0 / 255.0));
    U8Buf pl = U8Buf(sb_addr + 6ul);

    if (code == FMT_S8) {
        int q = int(pl.d[j]);
        if (q >= 128) q -= 256;
        return float(q) * eff;
    } else if (code == FMT_S2) {
        uint b = uint(pl.d[j >> 2u]);
        uint q = (b >> ((j & 3u) * 2u)) & 3u;
        return (float(q) - 1.5) * eff;
    } else if (code == FMT_S3) {
        uint b = uint(pl.d[j >> 2u]);
        uint lo = (b >> ((j & 3u) * 2u)) & 3u;
        uint hi = (uint(pl.d[64u + (j >> 3u)]) >> (j & 7u)) & 1u;
        return (float(lo | (hi << 2u)) - 3.5) * eff;
    } else if (code == FMT_S4) {
        uint b = uint(pl.d[j >> 1u]);
        uint q = ((j & 1u) == 0u) ? (b & 15u) : (b >> 4u);
        return (float(q) - 7.5) * eff;
    } else if (code == FMT_S5) {
        uint b = uint(pl.d[j >> 1u]);
        uint lo = ((j & 1u) == 0u) ? (b & 15u) : (b >> 4u);
        uint hi = (uint(pl.d[128u + (j >> 3u)]) >> (j & 7u)) & 1u;
        return (float(lo | (hi << 4u)) - 15.5) * eff;
    } else if (code == FMT_S6) {
        uint b = uint(pl.d[j >> 1u]);
        uint lo = ((j & 1u) == 0u) ? (b & 15u) : (b >> 4u);
        uint hb = uint(pl.d[128u + (j >> 2u)]);
        uint hi = (hb >> ((j & 3u) * 2u)) & 3u;
        return (float(lo | (hi << 4u)) - 31.5) * eff;
    } else if (code == FMT_S1_5) {
        uint grp = j / 5u;
        uint rem = j - grp * 5u;
        uint v = uint(pl.d[grp]);
        if (v >= 243u) return 0.0;
        for (uint k = 0u; k < rem; ++k) v /= 3u;
        int t = int(v % 3u) - 1;
        return float(t) * eff;
    } else if (code == FMT_S1_25) {
        uint g = j >> 5u;            // 0..7 (32 weights = 8 quads per 5-byte group)
        uint qidx = (j >> 2u) & 7u;  // 0..7 quad within group
        uint lane4 = j & 3u;         // 0..3 within quad
        uint gp = g * 5u;
        uint64_t bits40 = uint64_t(pl.d[gp])
                        | (uint64_t(pl.d[gp + 1u]) << 8ul)
                        | (uint64_t(pl.d[gp + 2u]) << 16ul)
                        | (uint64_t(pl.d[gp + 3u]) << 24ul)
                        | (uint64_t(pl.d[gp + 4u]) << 32ul);
        uint cidx = uint((bits40 >> uint64_t(5u * qidx)) & 31ul);
        uint fbyte = uint(pl.d[40u + (sub >> 1u)]);
        uint fnib = ((sub & 1u) == 0u) ? (fbyte & 15u) : (fbyte >> 4u);
        float fine = 0.5 + float(fnib) * (1.0 / 15.0);
        vec4 cv = s125_codebook(cidx);
        float cval = (lane4 == 0u) ? cv.x : ((lane4 == 1u) ? cv.y : ((lane4 == 2u) ? cv.z : cv.w));
        return cval * eff * fine;
    }
    return 0.0;
}
