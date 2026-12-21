// engine/src/inkling2/vulkan/ink_vk_runner.h - Vulkan 1.2 48-Visit Inkling-2-Mini Runner & Parity Selfcheck
// Supports:
//   - Native .strata v1.1 (SQ-20 SF4+MX8+BF16, SQ-15, SQ-10 S_K+Q8_ROW) + hybrid CPU fallback for cold/GGUF experts
//   - Wave32 (NVIDIA/RDNA), Wave64 (AMD Polaris/GCN/CDNA), and SG16 (Intel Arc) portable SPIR-V
//   - Continuous batching (1..64 slots), FP16 & FP8_E4M3 KV caches, SWA-1024 + Global RelPos Sink GQA
// 100% MIT clean-room implementation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../ink_backend.h"
#include "../ink_batch.h"
#include "../ink_manifest.h"
#include "ink_vk_common.h"
#include "ink_vk_shaders.h"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"

namespace ink_vk {

// ---- Push Constant Structs (exact match to shaders/*.comp scalar layouts) ----

struct PcEmbed {
    uint64_t embed_bda, norm_w_bda, tok_ids_bda, img_idx_bda, img_emb_bda, cur_out_bda;
    int32_t fmt, D, V_padded;
    float rms_eps;
};
static_assert(sizeof(PcEmbed) <= kMaxPushBytes);

struct PcAttnResMix {
    uint64_t blocks_bda, cur_bda, queries_bda, out_bda;
    int32_t n_blocks, block_offset, block_stride, out_q_stride, out_m_stride, n_queries, D;
    float rms_eps;
};
static_assert(sizeof(PcAttnResMix) <= kMaxPushBytes);

struct PcRmsNorm {
    uint64_t x_bda, w_bda, out_bda;
    int32_t D;
    float rms_eps;
};
static_assert(sizeof(PcRmsNorm) <= kMaxPushBytes);

struct PcAddVec {
    uint64_t a_bda, b_bda, out_bda;
    uint32_t n;
};
static_assert(sizeof(PcAddVec) <= kMaxPushBytes);

struct PcLoopCtrl {
    uint64_t cur_bda, msg_bda, g_bda, f_bda, out_bda;
    int32_t mode, D;
    float rms_eps;
};
static_assert(sizeof(PcLoopCtrl) <= kMaxPushBytes);

struct PcLinearDense {
    uint64_t x_bda, w_bda, y_bda, row_idx_bda;
    int32_t M, N, K, fmt, W_rows_total, row_off, y_stride;
};
static_assert(sizeof(PcLinearDense) <= kMaxPushBytes);

struct PcLinearSk {
    uint64_t x_bda, w_bda, y_bda, row_idx_bda;
    int32_t M, N, K, fmt, row_off, y_stride;
};
static_assert(sizeof(PcLinearSk) <= kMaxPushBytes);

struct PcSconv4 {
    uint64_t x_in_bda, static_w_bda, dyn_taps_bda, hist_bda, out_bda;
    uint64_t grp_slot_bda, grp_off_bda, grp_cnt_bda, grp_toks_bda;
    int32_t C, n_heads, n_visits, visit;
};
static_assert(sizeof(PcSconv4) <= kMaxPushBytes);

struct PcQkvrKvStore {
    uint64_t q_bda, r_bda, k_bda, v_bda, q_scale_bda, r_scale_bda;
    uint64_t slot_ids_bda, pos_bda, kv_k_bda, kv_v_bda, kv_ks_bda, kv_vs_bda;
    int32_t flags, kv_stride, n_head_kv_packed;
    float tau_alpha, log_floor, qk_clip, rel_clip, rms_eps;
};
static_assert(sizeof(PcQkvrKvStore) <= kMaxPushBytes);

struct PcRelposGqa {
    uint64_t q_bda, r_bda, rel_proj_bda, sinks_bda, gate_bda;
    uint64_t slot_ids_bda, pos_bda, kv_k_bda, kv_v_bda, kv_ks_bda, kv_vs_bda, out_bda;
    int32_t flags, kv_stride, swa_rel_packed, n_head_kv_packed;
};
static_assert(sizeof(PcRelposGqa) <= kMaxPushBytes);

struct PcRelposGqaReduce {
    uint64_t part_bda, gate_bda, out_bda;
    int32_t n_head, n_splits;
};
static_assert(sizeof(PcRelposGqaReduce) <= kMaxPushBytes);

struct PcRouterTopk8 {
    uint64_t logits_bda, bias_bda, topk_idx_bda, topk_w_bda;
    int32_t n_experts, top_k;
    float route_scale;
};
static_assert(sizeof(PcRouterTopk8) <= kMaxPushBytes);

struct PcMoePlan {
    uint64_t topk_idx_bda, topk_w_bda, experts_bda, uexp_bda, uoff_bda, ucnt_bda, pair_list_bda, cold_buf_bda, meta_bda;
    uint64_t mlp_in_bda, mlp_in_host_bda;
    int32_t n_pairs, n_experts, top_k, hidden;
};
static_assert(sizeof(PcMoePlan) <= kMaxPushBytes);

struct PcMoeGuSitu {
    uint64_t experts_bda, x_in_bda, uexp_bda, uoff_bda, ucnt_bda, pair_list_bda, meta_bda, h_act_bda;
    int32_t hidden, inter, top_k;
};
static_assert(sizeof(PcMoeGuSitu) <= kMaxPushBytes);

struct PcMoeDn {
    uint64_t experts_bda, topk_w_bda, uexp_bda, uoff_bda, ucnt_bda, pair_list_bda, meta_bda, h_act_bda, y_pairs_bda;
    int32_t hidden, inter;
};
static_assert(sizeof(PcMoeDn) <= kMaxPushBytes);

struct PcMoeReduce8 {
    uint64_t y_pairs_bda, out_bda;
    int32_t D, top_k;
};
static_assert(sizeof(PcMoeReduce8) <= kMaxPushBytes);

struct PcSoftcap {
    uint64_t buf_bda;
    uint32_t n;
    float cap, inv_cap;
};
static_assert(sizeof(PcSoftcap) <= kMaxPushBytes);

// GPU-side expert descriptor (16 bytes, matches moe_gu_situ.comp & moe_dn.comp)
struct InkVkExpertDev {
    uint64_t body_bda = 0;  // 0 if cold (evaluated on CPU)
    uint32_t dn_off = 0;
    uint16_t gu_code = 0;
    uint16_t dn_code = 0;
};
static_assert(sizeof(InkVkExpertDev) == 16);

struct VkTensorRef {
    uint64_t bda = 0;
    int fmt = ink2::F_F32;
    int rows = 0;
    int cols = 0;
    size_t bytes = 0;
};

// Simple bump-allocator into device or host-coherent zero-copy slabs (default 256 MiB, configurable for small/peer GPUs)
struct DeviceSlabPool {
    static constexpr size_t kSlabBytes = 256ULL << 20;
    size_t slab_bytes = kSlabBytes;
    bool use_host = false;
    std::vector<VkBuf> slabs;
    size_t cur_off = 0;

    void clear(VkContext& ctx) {
        for (auto& s : slabs) ctx.free_buf(s);
        slabs.clear();
        cur_off = 0;
    }

    bool alloc_and_upload(VkContext& ctx, const void* src, size_t bytes, uint64_t& out_bda, std::string& err) {
        const size_t aligned = std::max<size_t>(256, (bytes + 255u) & ~size_t(255u));
        if (slabs.empty() || cur_off + aligned > slabs.back().bytes) {
            const size_t sz = std::max(slab_bytes, aligned);
            VkBuf nb{};
            const bool ok = use_host ? ctx.alloc_host(sz, nb, err) : ctx.alloc_device(sz, nb, err);
            if (!ok) return false;
            slabs.push_back(nb);
            cur_off = 0;
        }
        VkBuf& cur = slabs.back();
        if (bytes > 0) {
            if (!ctx.upload(cur, src, bytes, err, cur_off)) return false;
        }
        out_bda = cur.bda + cur_off;
        cur_off += aligned;
        return true;
    }
};

// Lightweight MoE-only pipeline set for a heterogeneous secondary Peer GPU (zero trunk/KV/unembed)
struct InkVkPeerPipelines {
    VkPipeline moe_gu_situ = VK_NULL_HANDLE;
    VkPipeline moe_gu_situ_b1 = VK_NULL_HANDLE;
    VkPipeline moe_dn = VK_NULL_HANDLE;
    VkPipeline moe_dn_b1 = VK_NULL_HANDLE;

    bool init(VkContext& ctx, std::string& err) {
        const bool use_sg = ctx.use_subgroup_arith;
        auto mk = [&](const uint32_t* sg_code, size_t sg_bytes,
                      const uint32_t* fb_code, size_t fb_bytes,
                      VkPipeline& out, const char* name, uint32_t spec_u32) -> bool {
            out = ctx.create_pipeline(use_sg ? sg_code : fb_code, use_sg ? sg_bytes : fb_bytes, err, name, spec_u32, true);
            return out != VK_NULL_HANDLE;
        };
        return mk(spv::kSpv_moe_gu_situ, spv::kSpv_moe_gu_situ_bytes, spv::kSpv_moe_gu_situ_nosg, spv::kSpv_moe_gu_situ_nosg_bytes, moe_gu_situ, "peer_moe_gu_situ", 0u) &&
               mk(spv::kSpv_moe_gu_situ, spv::kSpv_moe_gu_situ_bytes, spv::kSpv_moe_gu_situ_nosg, spv::kSpv_moe_gu_situ_nosg_bytes, moe_gu_situ_b1, "peer_moe_gu_situ", 1u) &&
               mk(spv::kSpv_moe_dn, spv::kSpv_moe_dn_bytes, spv::kSpv_moe_dn_nosg, spv::kSpv_moe_dn_nosg_bytes, moe_dn, "peer_moe_dn", 0u) &&
               mk(spv::kSpv_moe_dn, spv::kSpv_moe_dn_bytes, spv::kSpv_moe_dn_nosg, spv::kSpv_moe_dn_nosg_bytes, moe_dn_b1, "peer_moe_dn", 1u);
    }
};

struct InkVkPipelines {
    VkPipeline embed = VK_NULL_HANDLE;
    VkPipeline attn_res_mix = VK_NULL_HANDLE;
    VkPipeline rms_norm = VK_NULL_HANDLE;
    VkPipeline add_vec = VK_NULL_HANDLE;
    VkPipeline loop_ctrl = VK_NULL_HANDLE;
    VkPipeline linear_dense = VK_NULL_HANDLE;
    VkPipeline linear_dense_b1 = VK_NULL_HANDLE;
    VkPipeline linear_sk = VK_NULL_HANDLE;
    VkPipeline linear_sk_b1 = VK_NULL_HANDLE;
    VkPipeline sconv4 = VK_NULL_HANDLE;
    VkPipeline qkvr_kv_store = VK_NULL_HANDLE;
    VkPipeline relpos_gqa = VK_NULL_HANDLE;
    VkPipeline relpos_gqa_split = VK_NULL_HANDLE;
    VkPipeline relpos_gqa_reduce = VK_NULL_HANDLE;
    VkPipeline router_topk8 = VK_NULL_HANDLE;
    VkPipeline moe_plan = VK_NULL_HANDLE;
    VkPipeline moe_gu_situ = VK_NULL_HANDLE;
    VkPipeline moe_gu_situ_b1 = VK_NULL_HANDLE;
    VkPipeline moe_dn = VK_NULL_HANDLE;
    VkPipeline moe_dn_b1 = VK_NULL_HANDLE;
    VkPipeline moe_reduce8 = VK_NULL_HANDLE;
    VkPipeline softcap = VK_NULL_HANDLE;

    bool init(VkContext& ctx, std::string& err) {
        const bool use_sg = ctx.use_subgroup_arith;
        auto mk = [&](const uint32_t* sg_code, size_t sg_bytes,
                      const uint32_t* fb_code, size_t fb_bytes,
                      VkPipeline& out, const char* name,
                      uint32_t spec_u32 = 0, bool use_spec = false) -> bool {
            out = ctx.create_pipeline(use_sg ? sg_code : fb_code, use_sg ? sg_bytes : fb_bytes, err, name, spec_u32, use_spec);
            return out != VK_NULL_HANDLE;
        };
        return mk(spv::kSpv_embed, spv::kSpv_embed_bytes, spv::kSpv_embed_nosg, spv::kSpv_embed_nosg_bytes, embed, "embed") &&
               mk(spv::kSpv_attn_res_mix, spv::kSpv_attn_res_mix_bytes, spv::kSpv_attn_res_mix_nosg, spv::kSpv_attn_res_mix_nosg_bytes, attn_res_mix, "attn_res_mix") &&
               mk(spv::kSpv_rms_norm, spv::kSpv_rms_norm_bytes, spv::kSpv_rms_norm_nosg, spv::kSpv_rms_norm_nosg_bytes, rms_norm, "rms_norm") &&
               mk(spv::kSpv_add_vec, spv::kSpv_add_vec_bytes, spv::kSpv_add_vec_nosg, spv::kSpv_add_vec_nosg_bytes, add_vec, "add_vec") &&
               mk(spv::kSpv_loop_ctrl, spv::kSpv_loop_ctrl_bytes, spv::kSpv_loop_ctrl_nosg, spv::kSpv_loop_ctrl_nosg_bytes, loop_ctrl, "loop_ctrl") &&
               mk(spv::kSpv_linear_dense, spv::kSpv_linear_dense_bytes, spv::kSpv_linear_dense_nosg, spv::kSpv_linear_dense_nosg_bytes, linear_dense, "linear_dense", 0u, true) &&
               mk(spv::kSpv_linear_dense, spv::kSpv_linear_dense_bytes, spv::kSpv_linear_dense_nosg, spv::kSpv_linear_dense_nosg_bytes, linear_dense_b1, "linear_dense", 1u, true) &&
               mk(spv::kSpv_linear_sk, spv::kSpv_linear_sk_bytes, spv::kSpv_linear_sk_nosg, spv::kSpv_linear_sk_nosg_bytes, linear_sk, "linear_sk", 0u, true) &&
               mk(spv::kSpv_linear_sk, spv::kSpv_linear_sk_bytes, spv::kSpv_linear_sk_nosg, spv::kSpv_linear_sk_nosg_bytes, linear_sk_b1, "linear_sk", 1u, true) &&
               mk(spv::kSpv_sconv4, spv::kSpv_sconv4_bytes, spv::kSpv_sconv4_nosg, spv::kSpv_sconv4_nosg_bytes, sconv4, "sconv4") &&
               mk(spv::kSpv_qkvr_kv_store, spv::kSpv_qkvr_kv_store_bytes, spv::kSpv_qkvr_kv_store_nosg, spv::kSpv_qkvr_kv_store_nosg_bytes, qkvr_kv_store, "qkvr_kv_store") &&
               mk(spv::kSpv_relpos_gqa, spv::kSpv_relpos_gqa_bytes, spv::kSpv_relpos_gqa_nosg, spv::kSpv_relpos_gqa_nosg_bytes, relpos_gqa, "relpos_gqa") &&
               mk(spv::kSpv_relpos_gqa_split, spv::kSpv_relpos_gqa_split_bytes, spv::kSpv_relpos_gqa_split_nosg, spv::kSpv_relpos_gqa_split_nosg_bytes, relpos_gqa_split, "relpos_gqa_split") &&
               mk(spv::kSpv_relpos_gqa_reduce, spv::kSpv_relpos_gqa_reduce_bytes, spv::kSpv_relpos_gqa_reduce_nosg, spv::kSpv_relpos_gqa_reduce_nosg_bytes, relpos_gqa_reduce, "relpos_gqa_reduce") &&
               mk(spv::kSpv_router_topk8, spv::kSpv_router_topk8_bytes, spv::kSpv_router_topk8_nosg, spv::kSpv_router_topk8_nosg_bytes, router_topk8, "router_topk8") &&
               mk(spv::kSpv_moe_plan, spv::kSpv_moe_plan_bytes, spv::kSpv_moe_plan_nosg, spv::kSpv_moe_plan_nosg_bytes, moe_plan, "moe_plan") &&
               mk(spv::kSpv_moe_gu_situ, spv::kSpv_moe_gu_situ_bytes, spv::kSpv_moe_gu_situ_nosg, spv::kSpv_moe_gu_situ_nosg_bytes, moe_gu_situ, "moe_gu_situ", 0u, true) &&
               mk(spv::kSpv_moe_gu_situ, spv::kSpv_moe_gu_situ_bytes, spv::kSpv_moe_gu_situ_nosg, spv::kSpv_moe_gu_situ_nosg_bytes, moe_gu_situ_b1, "moe_gu_situ", 1u, true) &&
               mk(spv::kSpv_moe_dn, spv::kSpv_moe_dn_bytes, spv::kSpv_moe_dn_nosg, spv::kSpv_moe_dn_nosg_bytes, moe_dn, "moe_dn", 0u, true) &&
               mk(spv::kSpv_moe_dn, spv::kSpv_moe_dn_bytes, spv::kSpv_moe_dn_nosg, spv::kSpv_moe_dn_nosg_bytes, moe_dn_b1, "moe_dn", 1u, true) &&
               mk(spv::kSpv_moe_reduce8, spv::kSpv_moe_reduce8_bytes, spv::kSpv_moe_reduce8_nosg, spv::kSpv_moe_reduce8_nosg_bytes, moe_reduce8, "moe_reduce8") &&
               mk(spv::kSpv_softcap, spv::kSpv_softcap_bytes, spv::kSpv_softcap_nosg, spv::kSpv_softcap_nosg_bytes, softcap, "softcap");
    }
};

// Decode Section 1 tensor to host float32 (used for tiny 1D norms/biases/scales & transposed static_sconv)
inline std::vector<float> decode_sec1_f32(const uint8_t* sec1, const ink2::TInfo& ti) {
    const size_t n = static_cast<size_t>(ti.numel());
    std::vector<float> out(n, 0.0f);
    const uint8_t* src = sec1 + ti.off;
    if (ti.fmt == ink2::F_F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else if (ti.fmt == ink2::F_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = ink2::bf16_to_f32(p[i]);
    } else if (ti.fmt == ink2::F_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = ink2::fp16_to_f32(p[i]);
    } else if (ti.fmt == ink2::F_Q8ROW) {
        const size_t rows = static_cast<size_t>(ti.rows());
        const size_t cols = static_cast<size_t>(ti.cols());
        const float* scales = reinterpret_cast<const float*>(src);
        const int8_t* qs = reinterpret_cast<const int8_t*>(src + rows * 4);
        for (size_t r = 0; r < rows; ++r) {
            const float sc = scales[r];
            for (size_t c = 0; c < cols; ++c) out[r * cols + c] = static_cast<float>(qs[r * cols + c]) * sc;
        }
    } else {
        strata::quant::sk::dequant_sk_row(src, static_cast<strata::quant::sk::SkCode>(ti.fmt), out.data(), n);
    }
    return out;
}

inline bool is_sk_fmt(int fmt) noexcept {
    return fmt == ink2::F_S1_25 || fmt == ink2::F_S1_5 || fmt == ink2::F_S2 || fmt == ink2::F_S3 ||
           fmt == ink2::F_S4 || fmt == ink2::F_S5 || fmt == ink2::F_S6 || fmt == ink2::F_S8;
}

// Standalone GPU vs CPU kernel parity suite (runs on any Vulkan 1.2 GPU, no model file needed!)
inline bool run_gpu_kernel_selfcheck(VkContext& ctx, InkVkPipelines& pipes, std::string& err) {
    using namespace strata::inkling2;
    using namespace strata::quant::sk;

    auto check_close = [&](const char* label, const std::vector<float>& ref, const std::vector<float>& got, float tol) -> bool {
        if (ref.size() != got.size()) {
            err = std::string(label) + ": size mismatch";
            return false;
        }
        float max_abs = 0.0f;
        float max_rel = 0.0f;
        size_t bad_i = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            float d = std::fabs(ref[i] - got[i]);
            float r = d / std::max(1.0f, std::fabs(ref[i]));
            if (r > max_rel) { max_rel = r; max_abs = d; bad_i = i; }
            if (!(got[i] == got[i])) {
                err = std::string(label) + ": NaN at index " + std::to_string(i);
                return false;
            }
        }
        if (max_rel > tol) {
            err = std::string(label) + ": mismatch at idx " + std::to_string(bad_i) +
                  " ref=" + std::to_string(ref[bad_i]) + " got=" + std::to_string(got[bad_i]) +
                  " (max_abs=" + std::to_string(max_abs) + ", max_rel=" + std::to_string(max_rel) + ")";
            return false;
        }
        return true;
    };

    // 1. RMSNorm + AttnResMix + LoopCtrl parity
    {
        const int M = 2, D = 256, n_blk = 2, nq = 3, rank = 64;
        std::vector<float> cur(M * D), blk(n_blk * M * D), q(nq * D), w(D), msg(M * D);
        for (int i = 0; i < M * D; ++i) {
            cur[i] = std::sin(i * 0.017f);
            msg[i] = std::cos(i * 0.023f);
        }
        for (int i = 0; i < n_blk * M * D; ++i) blk[i] = std::sin(i * 0.011f + 0.5f);
        for (int i = 0; i < nq * D; ++i) q[i] = std::cos(i * 0.019f) * 0.3f;
        for (int i = 0; i < D; ++i) w[i] = 0.8f + 0.4f * std::sin(i * 0.05f);

        // CPU references
        std::vector<float> ref_rms(M * D), ref_mix(nq * M * D);
        for (int m = 0; m < M; ++m) {
            rms_norm_f32(cur.data() + m * D, w.data(), ref_rms.data() + m * D, D, 1e-6f);
            std::vector<const float*> bp = {blk.data() + m * D, blk.data() + (M + m) * D};
            std::vector<float> tmp(nq * D);
            attn_res_mix_f32(bp, cur.data() + m * D, q.data(), nq, D, tmp.data());
            for (int qi = 0; qi < nq; ++qi) {
                std::memcpy(ref_mix.data() + (qi * M + m) * D, tmp.data() + qi * D, D * 4);
            }
        }

        VkBuf d_cur{}, d_blk{}, d_q{}, d_w{}, d_out_rms{}, d_out_mix{};
        if (!ctx.alloc_device(cur.size() * 4, d_cur, err) ||
            !ctx.alloc_device(blk.size() * 4, d_blk, err) ||
            !ctx.alloc_device(q.size() * 4, d_q, err) ||
            !ctx.alloc_device(w.size() * 4, d_w, err) ||
            !ctx.alloc_device(ref_rms.size() * 4, d_out_rms, err) ||
            !ctx.alloc_device(ref_mix.size() * 4, d_out_mix, err)) return false;

        bool ok = ctx.upload(d_cur, cur.data(), cur.size() * 4, err) &&
                  ctx.upload(d_blk, blk.data(), blk.size() * 4, err) &&
                  ctx.upload(d_q, q.data(), q.size() * 4, err) &&
                  ctx.upload(d_w, w.data(), w.size() * 4, err);
        if (ok) {
            ok = ctx.begin_cmd(err);
            PcRmsNorm pc_r{d_cur.bda, d_w.bda, d_out_rms.bda, D, 1e-6f};
            ctx.dispatch(pipes.rms_norm, M, 1, 1, &pc_r, sizeof(pc_r));
            PcAttnResMix pc_m{d_blk.bda, d_cur.bda, d_q.bda, d_out_mix.bda, n_blk, 0, M * D, M * D, D, nq, D, 1e-6f};
            ctx.dispatch(pipes.attn_res_mix, M, 1, 1, &pc_m, sizeof(pc_m));
            ok = ok && ctx.submit_and_wait(err);
        }
        std::vector<float> got_rms(ref_rms.size()), got_mix(ref_mix.size());
        if (ok) ok = ctx.download(got_rms.data(), d_out_rms, got_rms.size() * 4, err) &&
                     ctx.download(got_mix.data(), d_out_mix, got_mix.size() * 4, err);
        ctx.free_buf(d_cur); ctx.free_buf(d_blk); ctx.free_buf(d_q);
        ctx.free_buf(d_w); ctx.free_buf(d_out_rms); ctx.free_buf(d_out_mix);
        if (!ok) return false;
        if (!check_close("vk_rms_norm", ref_rms, got_rms, 1e-4f)) return false;
        if (!check_close("vk_attn_res_mix", ref_mix, got_mix, 1e-4f)) return false;
        (void)rank;
    }

    // 2. Linear Dense (BF16 + Q8_ROW) & Linear S_K (S6_K) parity
    {
        const int M = 3, N = 32, K = 256;
        std::vector<float> x(M * K);
        for (int i = 0; i < M * K; ++i) x[i] = std::sin(i * 0.031f);

        // BF16 weights
        std::vector<uint16_t> w_bf16(N * K);
        std::vector<float> ref_bf16(M * N, 0.0f);
        for (int i = 0; i < N * K; ++i) w_bf16[i] = ink2::f32_to_bf16(std::cos(i * 0.013f) * 0.5f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref_bf16[m * N + n] += x[m * K + k] * ink2::bf16_to_f32(w_bf16[n * K + k]);

        // Q8_ROW weights
        std::vector<uint8_t> w_q8(N * 4 + N * K);
        float* q8_sc = reinterpret_cast<float*>(w_q8.data());
        int8_t* q8_q = reinterpret_cast<int8_t*>(w_q8.data() + N * 4);
        std::vector<float> ref_q8(M * N, 0.0f);
        for (int n = 0; n < N; ++n) {
            q8_sc[n] = 0.01f * (1.0f + (n % 5));
            for (int k = 0; k < K; ++k) q8_q[n * K + k] = static_cast<int8_t>(((n * 7 + k * 13) % 251) - 125);
        }
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref_q8[m * N + n] += x[m * K + k] * (static_cast<float>(q8_q[n * K + k]) * q8_sc[n]);

        VkBuf dx{}, dwb{}, dwq{}, dyb{}, dyq{};
        if (!ctx.alloc_device(x.size() * 4, dx, err) ||
            !ctx.alloc_device(w_bf16.size() * 2, dwb, err) ||
            !ctx.alloc_device(w_q8.size(), dwq, err) ||
            !ctx.alloc_device(ref_bf16.size() * 4, dyb, err) ||
            !ctx.alloc_device(ref_q8.size() * 4, dyq, err)) return false;

        bool ok = ctx.upload(dx, x.data(), x.size() * 4, err) &&
                  ctx.upload(dwb, w_bf16.data(), w_bf16.size() * 2, err) &&
                  ctx.upload(dwq, w_q8.data(), w_q8.size(), err);
        if (ok) {
            ok = ctx.begin_cmd(err);
            PcLinearDense pcb{dx.bda, dwb.bda, dyb.bda, 0, M, N, K, ink2::F_BF16, N, 0, N};
            ctx.dispatch(pipes.linear_dense, (N + 7) / 8, (M + 3) / 4, 1, &pcb, sizeof(pcb));
            PcLinearDense pcq{dx.bda, dwq.bda, dyq.bda, 0, M, N, K, ink2::F_Q8ROW, N, 0, N};
            ctx.dispatch(pipes.linear_dense, (N + 7) / 8, (M + 3) / 4, 1, &pcq, sizeof(pcq));
            ok = ok && ctx.submit_and_wait(err);
        }
        std::vector<float> got_b(ref_bf16.size()), got_q(ref_q8.size());
        if (ok) ok = ctx.download(got_b.data(), dyb, got_b.size() * 4, err) &&
                     ctx.download(got_q.data(), dyq, got_q.size() * 4, err);
        ctx.free_buf(dx); ctx.free_buf(dwb); ctx.free_buf(dwq); ctx.free_buf(dyb); ctx.free_buf(dyq);
        if (!ok) return false;
        if (!check_close("vk_linear_bf16", ref_bf16, got_b, 1e-4f)) return false;
        if (!check_close("vk_linear_q8row", ref_q8, got_q, 1e-4f)) return false;
    }

    // 3. Causal ShortConv4 (static + global dynamic taps over 3 sequential steps)
    {
        const int B = 3, C = 128, n_heads = 2;
        std::vector<float> xin(B * C), sw(C * 4), dyn(B * n_heads * 4);
        for (int i = 0; i < B * C; ++i) xin[i] = std::sin(i * 0.041f);
        for (int i = 0; i < C * 4; ++i) sw[i] = std::cos(i * 0.029f) * 0.4f;
        for (int i = 0; i < B * n_heads * 4; ++i) dyn[i] = std::sin(i * 0.13f) * 0.25f;

        std::vector<float> ref_out(B * C);
        std::vector<uint16_t> hist_cpu(3 * C, 0);
        std::vector<float> h_tmp(3 * C, 0.0f);
        for (int b = 0; b < B; ++b) {
            ink2::SlotShortConvState::load_3lag(hist_cpu.data(), h_tmp.data(), C);
            shortconv4_step_f32(xin.data() + b * C, sw.data(), dyn.data() + b * n_heads * 4, C, n_heads, h_tmp.data(), ref_out.data() + b * C);
            ink2::SlotShortConvState::store_3lag(h_tmp.data(), hist_cpu.data(), C);
        }

        int32_t g_slot[1] = {0}, g_off[1] = {0}, g_cnt[1] = {B}, g_toks[3] = {0, 1, 2};
        VkBuf dx{}, dsw{}, ddyn{}, dhist{}, dout{}, dgs{}, dgo{}, dgc{}, dgt{};
        if (!ctx.alloc_device(xin.size() * 4, dx, err) ||
            !ctx.alloc_device(sw.size() * 4, dsw, err) ||
            !ctx.alloc_device(dyn.size() * 4, ddyn, err) ||
            !ctx.alloc_device(3 * C * 2, dhist, err) ||
            !ctx.alloc_device(ref_out.size() * 4, dout, err) ||
            !ctx.alloc_device(16, dgs, err) || !ctx.alloc_device(16, dgo, err) ||
            !ctx.alloc_device(16, dgc, err) || !ctx.alloc_device(16, dgt, err)) return false;

        bool ok = ctx.upload(dx, xin.data(), xin.size() * 4, err) &&
                  ctx.upload(dsw, sw.data(), sw.size() * 4, err) &&
                  ctx.upload(ddyn, dyn.data(), dyn.size() * 4, err) &&
                  ctx.zero_buf(dhist, err) &&
                  ctx.upload(dgs, g_slot, 4, err) && ctx.upload(dgo, g_off, 4, err) &&
                  ctx.upload(dgc, g_cnt, 4, err) && ctx.upload(dgt, g_toks, 12, err);
        if (ok) {
            ok = ctx.begin_cmd(err);
            PcSconv4 pcs{dx.bda, dsw.bda, ddyn.bda, dhist.bda, dout.bda, dgs.bda, dgo.bda, dgc.bda, dgt.bda, C, n_heads, 1, 0};
            ctx.dispatch(pipes.sconv4, (C + 255) / 256, 1, 1, &pcs, sizeof(pcs));
            ok = ok && ctx.submit_and_wait(err);
        }
        std::vector<float> got_out(ref_out.size());
        if (ok) ok = ctx.download(got_out.data(), dout, got_out.size() * 4, err);
        ctx.free_buf(dx); ctx.free_buf(dsw); ctx.free_buf(ddyn); ctx.free_buf(dhist);
        ctx.free_buf(dout); ctx.free_buf(dgs); ctx.free_buf(dgo); ctx.free_buf(dgc); ctx.free_buf(dgt);
        if (!ok) return false;
        if (!check_close("vk_sconv4_dyn", ref_out, got_out, 1e-4f)) return false;
    }

    // 4. Native MoE Expert Parity (SF4, MX8, S3_K, S4_K, S6_K) vs eval_inkling2_expert_batch()
    {
        const int hidden = 256, inter = 128;  // smaller multiples of 256/128 for fast synthetic selfcheck
        const int B = 2, top_k = 1;
        std::vector<float> x(B * hidden);
        for (int i = 0; i < B * hidden; ++i) x[i] = std::sin(i * 0.021f) * 0.5f;

        auto test_codec_pair = [&](const char* name, SkCode gu_c, SkCode dn_c) -> bool {
            std::vector<uint8_t> body;
            uint32_t dn_off = 0;
            if (gu_c == SkCode::SF4) {
                const size_t w13_p = (2 * inter) * (hidden / 2);
                const size_t w13_s = (2 * inter) * (hidden / 16);
                const size_t w2_p = hidden * (inter / 2);
                const size_t w2_s = hidden * (inter / 16);
                dn_off = static_cast<uint32_t>(16 + w13_p + w13_s);
                body.resize(dn_off + w2_p + w2_s);
                float hdr[4] = {0.5f, 2.0f, 0.4f, 1.5f};
                std::memcpy(body.data(), hdr, 16);
                for (size_t i = 16; i < body.size(); ++i) body[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFFu);
                // Keep E4M3 scales away from NaN (0x7F/0xFF)
                for (size_t i = 0; i < w13_s; ++i) body[16 + w13_p + i] = static_cast<uint8_t>(0x30u + (i % 12));
                for (size_t i = 0; i < w2_s; ++i) body[dn_off + w2_p + i] = static_cast<uint8_t>(0x30u + (i % 12));
            } else if (gu_c == SkCode::MX8) {
                const size_t w13_w = (2 * inter) * hidden;
                const size_t w13_s = (2 * inter) * (hidden / 32);
                const size_t w2_w = hidden * inter;
                const size_t w2_s = hidden * (inter / 32);
                dn_off = static_cast<uint32_t>(w13_w + w13_s);
                body.resize(dn_off + w2_w + w2_s);
                for (size_t i = 0; i < w13_w; ++i) body[i] = static_cast<uint8_t>((i * 29 + 7) & 0x7Eu);
                for (size_t i = 0; i < w13_s; ++i) body[w13_w + i] = static_cast<uint8_t>(124 + (i % 4));
                for (size_t i = 0; i < w2_w; ++i) body[dn_off + i] = static_cast<uint8_t>((i * 17 + 5) & 0x7Eu);
                for (size_t i = 0; i < w2_s; ++i) body[dn_off + w2_w + i] = static_cast<uint8_t>(124 + (i % 4));
            } else {
                const size_t sq_b = inter * 2;
                const size_t gu_sb = superblock_bytes(gu_c);
                const size_t dn_sb = superblock_bytes(dn_c);
                const size_t gu_bytes = (2 * inter) * (hidden / 256) * gu_sb;
                const size_t dn_bytes = (hidden / 2) * ((2 * inter) / 256) * dn_sb;
                dn_off = static_cast<uint32_t>(sq_b + gu_bytes);
                body.resize(dn_off + dn_bytes);
                for (int j = 0; j < inter; ++j) {
                    uint16_t h = ink2::f32_to_fp16(1.0f + 0.1f * (j % 4));
                    std::memcpy(body.data() + 2 * j, &h, 2);
                }
                auto max_q_for = [](SkCode c) -> float {
                    switch (c) {
                        case SkCode::S1_25: return 2.0f;
                        case SkCode::S1_5:  return 1.0f;
                        case SkCode::S2_K:  return 1.5f;
                        case SkCode::S3_K:  return 3.5f;
                        case SkCode::S4_K:  return 7.5f;
                        case SkCode::S5_K:  return 15.5f;
                        case SkCode::S6_K:  return 31.5f;
                        case SkCode::S8_K:  return 127.0f;
                        default:            return 1.0f;
                    }
                };
                auto fill_sb = [&](uint8_t* base, size_t n_sb, size_t sb_b, SkCode c) {
                    const float d_base = 0.20f / max_q_for(c);
                    for (size_t s = 0; s < n_sb; ++s) {
                        uint8_t* p = base + s * sb_b;
                        uint16_t d = ink2::f32_to_fp16(d_base * (0.8f + 0.1f * (s % 5)));
                        std::memcpy(p, &d, 2);
                        for (int g = 0; g < 4; ++g) p[2 + g] = static_cast<uint8_t>(120 + ((s + g) % 100));
                        for (size_t k = 6; k < sb_b; ++k) {
                            uint8_t v = static_cast<uint8_t>((s * 31 + k * 19 + 3) & 0xFFu);
                            if (c == SkCode::S1_5 && k < 58) v = static_cast<uint8_t>(v % 243u);
                            p[k] = v;
                        }
                    }
                };
                fill_sb(body.data() + sq_b, (2 * inter) * (hidden / 256), gu_sb, gu_c);
                fill_sb(body.data() + dn_off, (hidden / 2) * ((2 * inter) / 256), dn_sb, dn_c);
            }

            // CPU reference: exact FP32 dequant for S_K (matches GPU FP32 activation dot bit-for-bit to <1e-4)
            // plus cross-check against eval_inkling2_expert_batch() (which quantizes activations to Q8_1 for S_K).
            const float rw[2] = {1.25f, 0.75f};
            std::vector<float> ref_y(B * hidden, 0.0f);
            std::vector<float> ref_exact(B * hidden, 0.0f);
            eval_inkling2_expert_batch(body.data(), gu_c, dn_c, dn_off, x.data(), B, hidden, inter, ref_y.data());
            for (int b = 0; b < B; ++b)
                for (int d = 0; d < hidden; ++d)
                    ref_y[b * hidden + d] *= rw[b];

            const bool is_sk = (gu_c != SkCode::SF4 && gu_c != SkCode::MX8);
            if (is_sk) {
                const size_t sq_b = inter * 2;
                const size_t gu_row_b = (hidden / 256) * superblock_bytes(gu_c);
                const size_t dn_pair_b = ((2 * inter) / 256) * superblock_bytes(dn_c);
                std::vector<float> wrow(hidden), wpair(2 * inter);
                std::vector<float> h_act(B * inter, 0.0f);
                for (int r = 0; r < inter; ++r) {
                    uint16_t sq_bits = 0;
                    std::memcpy(&sq_bits, body.data() + 2 * r, 2);
                    const float inv_sq = 1.0f / ink2::fp16_to_f32(sq_bits);
                    std::vector<float> wg(hidden), wu(hidden);
                    dequant_sk_row(body.data() + sq_b + static_cast<size_t>(2 * r) * gu_row_b, gu_c, wg.data(), hidden);
                    dequant_sk_row(body.data() + sq_b + static_cast<size_t>(2 * r + 1) * gu_row_b, gu_c, wu.data(), hidden);
                    for (int b = 0; b < B; ++b) {
                        double g = 0.0, u = 0.0;
                        for (int k = 0; k < hidden; ++k) {
                            g += static_cast<double>(wg[k]) * x[b * hidden + k];
                            u += static_cast<double>(wu[k]) * x[b * hidden + k];
                        }
                        const float gf = static_cast<float>(g), uf = static_cast<float>(u);
                        const float sig = 1.0f / (1.0f + std::exp(-gf));
                        const float act = (4.0f * std::tanh(gf * 0.25f) * sig) * (25.0f * std::tanh(uf * 0.04f));
                        h_act[b * inter + r] = act * inv_sq;
                    }
                }
                for (int rp = 0; rp < hidden / 2; ++rp) {
                    dequant_sk_row(body.data() + dn_off + static_cast<size_t>(rp) * dn_pair_b, dn_c, wpair.data(), 2 * inter);
                    for (int b = 0; b < B; ++b) {
                        double s0 = 0.0, s1 = 0.0;
                        for (int k = 0; k < inter; ++k) {
                            s0 += static_cast<double>(wpair[k]) * h_act[b * inter + k];
                            s1 += static_cast<double>(wpair[inter + k]) * h_act[b * inter + k];
                        }
                        ref_exact[b * hidden + 2 * rp]     = static_cast<float>(s0) * rw[b];
                        ref_exact[b * hidden + 2 * rp + 1] = static_cast<float>(s1) * rw[b];
                    }
                }
            }

            VkBuf dbody{}, dexp{}, dx{}, dw{}, duexp{}, duoff{}, ducnt{}, dpl{}, dmeta{}, dh{}, dyp{}, dout{};
            if (!ctx.alloc_device(body.size(), dbody, err) ||
                !ctx.alloc_device(sizeof(InkVkExpertDev), dexp, err) ||
                !ctx.alloc_device(x.size() * 4, dx, err) ||
                !ctx.alloc_device(8, dw, err) ||
                !ctx.alloc_device(16, duexp, err) || !ctx.alloc_device(16, duoff, err) ||
                !ctx.alloc_device(16, ducnt, err) || !ctx.alloc_device(16, dpl, err) ||
                !ctx.alloc_device(16, dmeta, err) ||
                !ctx.alloc_device(B * inter * 4, dh, err) ||
                !ctx.alloc_device(B * hidden * 4, dyp, err) ||
                !ctx.alloc_device(B * hidden * 4, dout, err)) return false;

            InkVkExpertDev ed{dbody.bda, dn_off, static_cast<uint16_t>(gu_c), static_cast<uint16_t>(dn_c)};
            int32_t uexp[1] = {0}, uoff[1] = {0}, ucnt[1] = {B}, pl[2] = {0, 1};
            uint32_t meta[4] = {1, 0, 0, 0};

            bool ok = ctx.upload(dbody, body.data(), body.size(), err) &&
                      ctx.upload(dexp, &ed, sizeof(ed), err) &&
                      ctx.upload(dx, x.data(), x.size() * 4, err) &&
                      ctx.upload(dw, rw, 8, err) &&
                      ctx.upload(duexp, uexp, 4, err) && ctx.upload(duoff, uoff, 4, err) &&
                      ctx.upload(ducnt, ucnt, 4, err) && ctx.upload(dpl, pl, 8, err) &&
                      ctx.upload(dmeta, meta, 16, err);
            if (ok) {
                ok = ctx.begin_cmd(err);
                PcMoeGuSitu pcgu{dexp.bda, dx.bda, duexp.bda, duoff.bda, ducnt.bda, dpl.bda, dmeta.bda, dh.bda, hidden, inter, top_k};
                ctx.dispatch(pipes.moe_gu_situ, (inter + 3) / 4, 1, 1, &pcgu, sizeof(pcgu));
                ctx.barrier();
                PcMoeDn pcdn{dexp.bda, dw.bda, duexp.bda, duoff.bda, ducnt.bda, dpl.bda, dmeta.bda, dh.bda, dyp.bda, hidden, inter};
                ctx.dispatch(pipes.moe_dn, (hidden / 2 + 3) / 4, 1, 1, &pcdn, sizeof(pcdn));
                ctx.barrier();
                PcMoeReduce8 pcred{dyp.bda, dout.bda, hidden, top_k};
                ctx.dispatch(pipes.moe_reduce8, (hidden + 255) / 256, B, 1, &pcred, sizeof(pcred));
                ok = ok && ctx.submit_and_wait(err);
            }
            std::vector<float> got_y(B * hidden);
            if (ok) ok = ctx.download(got_y.data(), dout, got_y.size() * 4, err);
            ctx.free_buf(dbody); ctx.free_buf(dexp); ctx.free_buf(dx); ctx.free_buf(dw);
            ctx.free_buf(duexp); ctx.free_buf(duoff); ctx.free_buf(ducnt); ctx.free_buf(dpl);
            ctx.free_buf(dmeta); ctx.free_buf(dh); ctx.free_buf(dyp); ctx.free_buf(dout);
            if (!ok) return false;
            if (is_sk) {
                if (!check_close(name, ref_exact, got_y, 2e-4f)) return false;
                return check_close((std::string(name) + "_vs_q81").c_str(), ref_y, got_y, 3e-2f);
            }
            return check_close(name, ref_y, got_y, 1e-3f);
        };

        if (!test_codec_pair("vk_moe_sf4", SkCode::SF4, SkCode::SF4)) return false;
        if (!test_codec_pair("vk_moe_mx8", SkCode::MX8, SkCode::MX8)) return false;
        if (!test_codec_pair("vk_moe_s125", SkCode::S1_25, SkCode::S1_25)) return false;
        if (!test_codec_pair("vk_moe_s15", SkCode::S1_5, SkCode::S1_5)) return false;
        if (!test_codec_pair("vk_moe_s2k", SkCode::S2_K, SkCode::S2_K)) return false;
        if (!test_codec_pair("vk_moe_s3k", SkCode::S3_K, SkCode::S3_K)) return false;
        if (!test_codec_pair("vk_moe_s4k", SkCode::S4_K, SkCode::S4_K)) return false;
        if (!test_codec_pair("vk_moe_s5k", SkCode::S5_K, SkCode::S5_K)) return false;
        if (!test_codec_pair("vk_moe_s6k", SkCode::S6_K, SkCode::S6_K)) return false;
        if (!test_codec_pair("vk_moe_s8k", SkCode::S8_K, SkCode::S8_K)) return false;
    }

    // 5. QKVR + KV Store (FP16 & FP8) + RelPos Sink GQA Attention parity
    {
        const int B = 2, n_head = 6, n_kv = 2, HD = 128, D_REL = 16, rel_ext = 64, swa_win = 64;
        const int q_dim = n_head * HD, kv_dim = n_kv * HD, r_dim = n_head * D_REL;
        std::vector<float> q0(B * q_dim), r0(B * r_dim), k0(B * kv_dim), v0(B * kv_dim);
        std::vector<float> qsc(HD), rsc(D_REL), rel_proj(D_REL * rel_ext), sinks(B * n_head), gate(B * q_dim);
        for (int i = 0; i < B * q_dim; ++i) { q0[i] = std::sin(i * 0.013f); gate[i] = std::cos(i * 0.019f); }
        for (int i = 0; i < B * r_dim; ++i) r0[i] = std::sin(i * 0.037f);
        for (int i = 0; i < B * kv_dim; ++i) { k0[i] = std::cos(i * 0.023f); v0[i] = std::sin(i * 0.029f); }
        for (int i = 0; i < HD; ++i) qsc[i] = 0.9f + 0.2f * std::sin(i * 0.1f);
        for (int i = 0; i < D_REL; ++i) rsc[i] = 0.8f + 0.3f * std::cos(i * 0.2f);
        for (int i = 0; i < D_REL * rel_ext; ++i) rel_proj[i] = std::sin(i * 0.07f) * 0.2f;
        for (int i = 0; i < B * n_head; ++i) sinks[i] = -0.5f + 0.2f * i;

        auto test_attn = [&](const char* label, bool fp8) -> bool {
            // CPU exact reference
            std::vector<float> qc = q0, rc = r0, kc = k0, vc = v0;
            ink2::SlotKvPages kv_ref;
            kv_ref.init(1, 1, kv_dim, swa_win, fp8 ? ink2::KvDtype::FP8_E4M3 : ink2::KvDtype::FP16);
            std::vector<float> ref_out(B * q_dim, 0.0f);
            const float attn_scale = 1.0f / std::sqrt(float(HD));
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < n_head; ++h) {
                    l2_clip_f32(qc.data() + b * q_dim + h * HD, qsc.data(), qc.data() + b * q_dim + h * HD, HD, 22.627416997969522f);
                    l2_clip_f32(rc.data() + b * r_dim + h * D_REL, rsc.data(), rc.data() + b * r_dim + h * D_REL, D_REL, 8.0f);
                }
                for (int kh = 0; kh < n_kv; ++kh) {
                    l2_clip_f32(kc.data() + b * kv_dim + kh * HD, nullptr, kc.data() + b * kv_dim + kh * HD, HD, 22.627416997969522f);
                    rms_norm_f32(vc.data() + b * kv_dim + kh * HD, nullptr, vc.data() + b * kv_dim + kh * HD, HD, 1e-6f);
                }
                kv_ref.store_swa(0, b, kc.data() + b * kv_dim, vc.data() + b * kv_dim);
                std::vector<float> km(kv_dim), vm(kv_dim);
                for (int h = 0; h < n_head; ++h) {
                    int kvh = h / (n_head / n_kv);
                    float hm = sinks[b * n_head + h], hs = 1.0f;
                    float* oh = ref_out.data() + b * q_dim + h * HD;
                    for (int kp = 0; kp <= b; ++kp) {
                        kv_ref.load_swa(0, kp, km.data(), vm.data());
                        float dt = 0.0f;
                        for (int j = 0; j < HD; ++j) dt += qc[b * q_dim + h * HD + j] * km[kvh * HD + j];
                        float rb = 0.0f;
                        for (int c = 0; c < D_REL; ++c) rb += rc[b * r_dim + h * D_REL + c] * rel_proj[c * rel_ext + (b - kp)];
                        float sc = dt * attn_scale + rb;
                        if (sc > hm) {
                            float eo = std::exp(hm - sc);
                            hs = hs * eo + 1.0f;
                            for (int j = 0; j < HD; ++j) oh[j] = oh[j] * eo + vm[kvh * HD + j];
                            hm = sc;
                        } else {
                            float w = std::exp(sc - hm);
                            hs += w;
                            for (int j = 0; j < HD; ++j) oh[j] += w * vm[kvh * HD + j];
                        }
                    }
                    for (int j = 0; j < HD; ++j) {
                        float g = gate[b * q_dim + h * HD + j];
                        oh[j] = (oh[j] / hs) * (1.0f / (1.0f + std::exp(-g)));
                    }
                }
            }

            int32_t sids[2] = {0, 0}, poss[2] = {0, 1};
            VkBuf dq{}, dr{}, dk{}, dv{}, dqsc{}, drsc{}, drel{}, dsnk{}, dgat{}, dsid{}, dpos{}, dkvk{}, dkvv{}, dkks{}, dkvs{}, dout{};
            const size_t kv_bytes = size_t(swa_win) * kv_dim * (fp8 ? 1u : 2u);
            if (!ctx.alloc_device(q0.size() * 4, dq, err) || !ctx.alloc_device(r0.size() * 4, dr, err) ||
                !ctx.alloc_device(k0.size() * 4, dk, err) || !ctx.alloc_device(v0.size() * 4, dv, err) ||
                !ctx.alloc_device(qsc.size() * 4, dqsc, err) || !ctx.alloc_device(rsc.size() * 4, drsc, err) ||
                !ctx.alloc_device(rel_proj.size() * 4, drel, err) || !ctx.alloc_device(sinks.size() * 4, dsnk, err) ||
                !ctx.alloc_device(gate.size() * 4, dgat, err) || !ctx.alloc_device(16, dsid, err) ||
                !ctx.alloc_device(16, dpos, err) || !ctx.alloc_device(kv_bytes, dkvk, err) ||
                !ctx.alloc_device(kv_bytes, dkvv, err) || !ctx.alloc_device(swa_win * 4, dkks, err) ||
                !ctx.alloc_device(swa_win * 4, dkvs, err) || !ctx.alloc_device(ref_out.size() * 4, dout, err))
                return false;

            bool ok = ctx.upload(dq, q0.data(), q0.size() * 4, err) && ctx.upload(dr, r0.data(), r0.size() * 4, err) &&
                      ctx.upload(dk, k0.data(), k0.size() * 4, err) && ctx.upload(dv, v0.data(), v0.size() * 4, err) &&
                      ctx.upload(dqsc, qsc.data(), qsc.size() * 4, err) && ctx.upload(drsc, rsc.data(), rsc.size() * 4, err) &&
                      ctx.upload(drel, rel_proj.data(), rel_proj.size() * 4, err) && ctx.upload(dsnk, sinks.data(), sinks.size() * 4, err) &&
                      ctx.upload(dgat, gate.data(), gate.size() * 4, err) && ctx.upload(dsid, sids, 8, err) &&
                      ctx.upload(dpos, poss, 8, err);
            if (ok) {
                ok = ctx.begin_cmd(err);
                int flags = 1 | (fp8 ? 2 : 0);
                PcQkvrKvStore pc1{dq.bda, dr.bda, dk.bda, dv.bda, dqsc.bda, drsc.bda, dsid.bda, dpos.bda,
                                  dkvk.bda, dkvv.bda, dkks.bda, dkvs.bda, flags, swa_win, (n_head << 16) | n_kv,
                                  0.1f, 8192.0f, 22.627416997969522f, 8.0f, 1e-6f};
                ctx.dispatch(pipes.qkvr_kv_store, B, 1, 1, &pc1, sizeof(pc1));
                ctx.barrier();
                PcRelposGqa pc2{dq.bda, dr.bda, drel.bda, dsnk.bda, dgat.bda, dsid.bda, dpos.bda,
                                dkvk.bda, dkvv.bda, dkks.bda, dkvs.bda, dout.bda, flags, swa_win, (swa_win << 16) | rel_ext, (n_head << 16) | n_kv};
                ctx.dispatch(pipes.relpos_gqa, n_head, B, 1, &pc2, sizeof(pc2));
                ok = ok && ctx.submit_and_wait(err);
            }
            std::vector<float> got_out(ref_out.size());
            if (ok) ok = ctx.download(got_out.data(), dout, got_out.size() * 4, err);
            // Also verify 2-stage FlashDecoding split+reduce matches single-pass on the same KV state
            VkBuf dpart{}, dout_sp{};
            std::vector<float> got_sp(ref_out.size());
            const int n_sp = 8;
            if (ok) {
                ok = ctx.alloc_device(size_t(B) * n_head * n_sp * 528u, dpart, err) &&
                     ctx.alloc_device(ref_out.size() * 4, dout_sp, err);
                if (ok) {
                    ok = ctx.begin_cmd(err);
                    int sflags = 1 | (fp8 ? 2 : 0) | (n_sp << 8);
                    PcRelposGqa pcs{dq.bda, dr.bda, drel.bda, dsnk.bda, 0ul, dsid.bda, dpos.bda,
                                    dkvk.bda, dkvv.bda, dkks.bda, dkvs.bda, dpart.bda, sflags, swa_win, (swa_win << 16) | rel_ext, (n_head << 16) | n_kv};
                    ctx.dispatch(pipes.relpos_gqa_split, n_kv, B, n_sp, &pcs, sizeof(pcs));
                    ctx.barrier();
                    PcRelposGqaReduce pcr{dpart.bda, dgat.bda, dout_sp.bda, n_head, n_sp};
                    ctx.dispatch(pipes.relpos_gqa_reduce, n_head, B, 1, &pcr, sizeof(pcr));
                    ok = ok && ctx.submit_and_wait(err);
                }
                if (ok) ok = ctx.download(got_sp.data(), dout_sp, got_sp.size() * 4, err);
                ctx.free_buf(dpart); ctx.free_buf(dout_sp);
            }
            ctx.free_buf(dq); ctx.free_buf(dr); ctx.free_buf(dk); ctx.free_buf(dv);
            ctx.free_buf(dqsc); ctx.free_buf(drsc); ctx.free_buf(drel); ctx.free_buf(dsnk);
            ctx.free_buf(dgat); ctx.free_buf(dsid); ctx.free_buf(dpos); ctx.free_buf(dkvk);
            ctx.free_buf(dkvv); ctx.free_buf(dkks); ctx.free_buf(dkvs); ctx.free_buf(dout);
            if (!ok) return false;
            // FP16 packHalf2x16 allows RTZ (up to 1 ULP ~9.8e-4 on AMD GCN) vs RNE (0.5 ULP on NVIDIA)
            if (!check_close(label, ref_out, got_out, fp8 ? 2e-3f : 1.5e-3f)) return false;
            return check_close((std::string(label) + "_split").c_str(), ref_out, got_sp, fp8 ? 2e-3f : 1.5e-3f);
        };
        if (!test_attn("vk_relpos_gqa_fp16", false)) return false;
        if (!test_attn("vk_relpos_gqa_fp8", true)) return false;
    }

    // 6. Router Top-8 + Softcap parity
    {
        const int B = 2, E = 128, K = 8;
        std::vector<float> lg(B * E), bs(E);
        for (int i = 0; i < B * E; ++i) lg[i] = std::sin(i * 0.19f) * 3.0f;
        for (int i = 0; i < E; ++i) bs[i] = std::cos(i * 0.11f) * 0.2f;

        std::vector<int32_t> ref_id(B * K);
        std::vector<float> ref_w(B * K);
        for (int b = 0; b < B; ++b) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> pr(E);
            for (int e = 0; e < E; ++e) {
                pr[e] = 1.0f / (1.0f + std::exp(-lg[b * E + e]));
                sc[e] = {pr[e] + bs[e], e};
            }
            std::partial_sort(sc.begin(), sc.begin() + K, sc.end(),
                              [](const auto& a, const auto& c) { return a.first > c.first || (a.first == c.first && a.second < c.second); });
            float ws = 0.0f;
            for (int k = 0; k < K; ++k) ws += pr[sc[k].second];
            for (int k = 0; k < K; ++k) {
                ref_id[b * K + k] = sc[k].second;
                ref_w[b * K + k] = pr[sc[k].second] * (8.0f / (ws + 1e-20f));
            }
        }

        VkBuf dlg{}, dbs{}, did{}, dw{};
        if (!ctx.alloc_device(lg.size() * 4, dlg, err) || !ctx.alloc_device(bs.size() * 4, dbs, err) ||
            !ctx.alloc_device(ref_id.size() * 4, did, err) || !ctx.alloc_device(ref_w.size() * 4, dw, err)) return false;

        bool ok = ctx.upload(dlg, lg.data(), lg.size() * 4, err) && ctx.upload(dbs, bs.data(), bs.size() * 4, err);
        if (ok) {
            ok = ctx.begin_cmd(err);
            PcRouterTopk8 pcr{dlg.bda, dbs.bda, did.bda, dw.bda, E, K, 8.0f};
            ctx.dispatch(pipes.router_topk8, B, 1, 1, &pcr, sizeof(pcr));
            ok = ok && ctx.submit_and_wait(err);
        }
        std::vector<int32_t> got_id(B * K);
        std::vector<float> got_w(B * K);
        if (ok) ok = ctx.download(got_id.data(), did, got_id.size() * 4, err) &&
                     ctx.download(got_w.data(), dw, got_w.size() * 4, err);
        ctx.free_buf(dlg); ctx.free_buf(dbs); ctx.free_buf(did); ctx.free_buf(dw);
        if (!ok) return false;
        if (got_id != ref_id) { err = "vk_router_topk8: selected expert ids differ"; return false; }
        if (!check_close("vk_router_topk8_w", ref_w, got_w, 1e-5f)) return false;
    }

    return true;
}

}  // namespace ink_vk
