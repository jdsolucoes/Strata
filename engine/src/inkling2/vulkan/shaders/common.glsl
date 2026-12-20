// engine/src/inkling2/vulkan/shaders/common.glsl - Shared Vulkan 1.2 BDA types, wave-portable reductions & codecs
// Compatible with wave32 (NVIDIA/RDNA), wave64 (AMD Polaris/GCN/CDNA), and SG16 (Intel Arc). Zero shaderFloat16 dependency.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require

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

// Portable workgroup reductions (up to 32 subgroups per workgroup, works for SG8/16/32/64)
shared float g_wg_red[32];

float wg_sum(float v) {
    float s = subgroupAdd(v);
    if (subgroupElect()) g_wg_red[gl_SubgroupID] = s;
    barrier();
    float tot = 0.0;
    uint nsg = gl_NumSubgroups;
    for (uint i = 0u; i < nsg; ++i) tot += g_wg_red[i];
    barrier();
    return tot;
}

float wg_max(float v) {
    float m = subgroupMax(v);
    if (subgroupElect()) g_wg_red[gl_SubgroupID] = m;
    barrier();
    float mx = g_wg_red[0];
    uint nsg = gl_NumSubgroups;
    for (uint i = 1u; i < nsg; ++i) mx = max(mx, g_wg_red[i]);
    barrier();
    return mx;
}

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
    if (mag == 0x7Fu) return 0.0;
    uint exp = mag >> 3u;
    uint man = mag & 7u;
    float v = (exp == 0u) ? (float(man) * (1.0 / 512.0))
                          : uintBitsToFloat(((exp + 120u) << 23u) | (man << 20u));
    return ((c & 0x80u) != 0u) ? -v : v;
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

const float kE2M1[16] = float[16](
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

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

// Exact S1_25 4D lattice codebook matching sk_codecs.cpp
const int kS125Codebook[128] = int[128](
    -1,-1,-1,-1, -1,-1,-1, 1, -1,-1, 1,-1, -1,-1, 1, 1,
    -1, 1,-1,-1, -1, 1,-1, 1, -1, 1, 1,-1, -1, 1, 1, 1,
     1,-1,-1,-1,  1,-1,-1, 1,  1,-1, 1,-1,  1,-1, 1, 1,
     1, 1,-1,-1,  1, 1,-1, 1,  1, 1, 1,-1,  1, 1, 1, 1,
     2, 0, 0, 0, -2, 0, 0, 0,  0, 2, 0, 0,  0,-2, 0, 0,
     0, 0, 2, 0,  0, 0,-2, 0,  0, 0, 0, 2,  0, 0, 0,-2,
     0, 0, 0, 0,  2, 2, 0, 0, -2,-2, 0, 0,  0, 0, 2, 2,
     0, 0,-2,-2,  2,-2, 0, 0,  0, 0, 2,-2,  2, 0, 2, 0
);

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
        return float(kS125Codebook[cidx * 4u + lane4]) * eff * fine;
    }
    return 0.0;
}
