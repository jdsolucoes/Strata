// engine/src/inkling2/vulkan/ink_vk_backend.cpp - InkBackend plugin for Linux Vulkan 1.2 (strata-inkling)
// Supports native .strata v1.1 (SQ-20 / SQ-15 / SQ-10), multi-slot batching, FP16/FP8 KV, and seamless VRAM+RAM hybrid MoE.
// 100% MIT clean-room implementation.
#include "../ink_backend.h"
#include "../ink_batch.h"
#include "../ink_manifest.h"
#include "ink_vk_common.h"
#include "ink_vk_runner.h"
#include "strata/inkling2/inkling2_loop.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ink2 {
namespace {

using namespace ink_vk;
using namespace strata::inkling2;
using namespace strata::quant::sk;

class VulkanBackend final : public InkBackend {
public:
    explicit VulkanBackend(const BackendOpts* opts) {
        if (opts) {
            init_gpu_index_ = (!opts->gpu_ids.empty()) ? opts->gpu_ids[0] : opts->gpu_index;
            peer_gpu_index_ = (opts->gpu_ids.size() >= 2) ? opts->gpu_ids[1] : -1;
            want_multi_gpu_ = (opts->gpus >= 2 || opts->gpu_ids.size() >= 2);
        }
    }

    ~VulkanBackend() override { cleanup(); }

    const char* backend_name() const noexcept override { return peer_ready_ ? "vulkan-mgpu" : "vulkan"; }

    std::string device_info() const override {
        if (!vk_ready_) return "Vulkan (uninitialized)";
        char buf[512];
        if (peer_ready_) {
            std::snprintf(buf, sizeof(buf),
                          "Vulkan %u.%u: %s (%.2f GiB, sg=%u%s) + Peer: %s (%.2f GiB, sg=%u%s)",
                          VK_VERSION_MAJOR(ctx_.dev_props.apiVersion),
                          VK_VERSION_MINOR(ctx_.dev_props.apiVersion),
                          ctx_.device_name.c_str(),
                          static_cast<double>(ctx_.vram_total_bytes) / 1073741824.0,
                          ctx_.subgroup_size,
                          ctx_.use_subgroup_arith ? ", sg-arith" : ", smem-fallback",
                          peer_ctx_.device_name.c_str(),
                          static_cast<double>(peer_ctx_.vram_total_bytes) / 1073741824.0,
                          peer_ctx_.subgroup_size,
                          peer_ctx_.use_subgroup_arith ? ", sg-arith" : ", smem-fallback");
        } else {
            std::snprintf(buf, sizeof(buf), "Vulkan %u.%u: %s (%.2f GiB VRAM, subgroup=%u%s)",
                          VK_VERSION_MAJOR(ctx_.dev_props.apiVersion),
                          VK_VERSION_MINOR(ctx_.dev_props.apiVersion),
                          ctx_.device_name.c_str(),
                          static_cast<double>(ctx_.vram_total_bytes) / 1073741824.0,
                          ctx_.subgroup_size,
                          ctx_.use_subgroup_arith ? ", sg-arith" : ", smem-fallback");
        }
        return std::string(buf);
    }

    BackendStats stats() const override {
        BackendStats st;
        st.vram_experts_loaded = vram_experts_loaded_ + peer_experts_loaded_;
        st.ram_experts_loaded = ram_experts_loaded_ + host_bda_experts_loaded_;
        st.total_experts = model_ ? model_->expert_directory().size() : 0;
        st.vram_used_bytes = ctx_.vram_allocated_bytes + (peer_ready_ ? peer_ctx_.vram_allocated_bytes : 0);
        st.vram_total_bytes = ctx_.vram_total_bytes + (peer_ready_ ? peer_ctx_.vram_total_bytes : 0);
        st.max_slots = max_slots_;
        for (bool a : slot_alloc_) if (a) ++st.active_slots;
        st.kv_dtype = kv_dtype_;
        st.expert_selections = stat_selections_;
        st.expert_misses = stat_misses_;
        return st;
    }

    int effective_max_ctx() const override { return max_ctx_; }

    bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) override {
        cleanup();
        model_ = &model;
        opts_ = opts;
        c_ = model.m.c;
        init_gpu_index_ = (!opts.gpu_ids.empty()) ? opts.gpu_ids[0] : opts.gpu_index;
        peer_gpu_index_ = (opts.gpu_ids.size() >= 2) ? opts.gpu_ids[1] : -1;
        want_multi_gpu_ = (opts.gpus >= 2 || opts.gpu_ids.size() >= 2);

        if (!ensure_vk_ready(err)) return false;

        // Validate shader compile-time limits
        if (c_.head_dim != 128 || c_.d_rel != 16) {
            err = "Vulkan backend requires head_dim=128 and d_rel=16 (got " +
                  std::to_string(c_.head_dim) + ", " + std::to_string(c_.d_rel) + ")";
            return false;
        }
        if (c_.n_kv * c_.head_dim > 1024 || c_.rel_extent > 1024 || c_.n_experts > 128 || c_.top_k > 16) {
            err = "Vulkan backend shader limit exceeded (kv_dim<=1024, rel_extent<=1024, n_experts<=128, top_k<=16)";
            return false;
        }
        int active_blk = 0;
        for (int ip = 0; ip < c_.n_phys; ++ip) {
            if (ip % c_.block_size == 0) ++active_blk;
        }
        if (active_blk > 15) {
            err = "Vulkan backend supports up to 15 AttnRes blocks (got " + std::to_string(active_blk) + ")";
            return false;
        }
        bank_off_ = std::max(1, active_blk);
        max_blocks_ = std::max(12, bank_off_ * 2);

        // KV dtype selection (FP16 / FP8_E4M3; reject K8V8/K8V4 if explicitly requested, #6681)
        kv_dtype_ = opts.kv_dtype;
        if (opts.kv_dtype_auto) {
            kv_dtype_ = (opts.parallel >= 16 || ctx_.vram_total_bytes <= (16ULL << 30)) ? KvDtype::FP8_E4M3 : KvDtype::FP16;
        }
        if (kv_dtype_is_int_quant(kv_dtype_)) {
            err = std::string("Vulkan backend supports FP16 and FP8_E4M3 KV caches only (got ") + kv_dtype_name(kv_dtype_) + ")";
            return false;
        }
        kv_fp8_ = (kv_dtype_ == KvDtype::FP8_E4M3);

        max_slots_ = std::max(1, std::min(kMaxParallelSlots, opts.parallel));
        max_ctx_ = std::max(64, opts.max_ctx);
        max_batch_ = std::max(1, std::min(512, opts.chunk));
        logits_chunk_ = std::min(max_batch_, 16);
        swa_ring_ = compute_swa_ring(max_ctx_, max_batch_);

        // 1. Read & upload Section 1 trunk tensors into device slabs
        std::vector<uint8_t> sec1;
        if (!model.read_section1(sec1, err)) return false;

        const std::string embed_k = "model.llm.embed.weight";
        const std::string unemb_k = "model.llm.unembed.weight";

        // Identify tensors that should stay in FP32 on GPU (1D norms, biases, scales, queries, rel_proj, sconv)
        auto needs_f32_decode = [&](const std::string& name, const TInfo& ti) -> bool {
            if (name == embed_k || name == unemb_k) return false;
            if (ti.shape.size() <= 1) return true;
            if (name.find("attn_res.") != std::string::npos) return true;
            if (name.find("cross_pass") != std::string::npos) return true;
            if (name.find("sconv") != std::string::npos) return true;
            if (name.find("rel_logits_proj") != std::string::npos) return true;
            if (name.find("l2_clip") != std::string::npos) return true;
            if (name.find(".gate.bias") != std::string::npos) return true;
            return false;
        };

        std::unordered_map<std::string, std::vector<float>> host_f32_tmp;
        for (const auto& kv : model.m.trunk) {
            const std::string& name = kv.first;
            const TInfo& ti = kv.second;
            VkTensorRef ref{};
            ref.rows = static_cast<int>(ti.rows());
            ref.cols = static_cast<int>(ti.cols());
            if (needs_f32_decode(name, ti)) {
                std::vector<float> f32 = decode_sec1_f32(sec1.data(), ti);
                ref.fmt = F_F32;
                ref.bytes = f32.size() * 4;
                if (!trunk_pool_.alloc_and_upload(ctx_, f32.data(), ref.bytes, ref.bda, err)) return false;
                if (name.find("cross_pass") != std::string::npos || name.find("k_sconv.static_w") != std::string::npos ||
                    name.find("v_sconv.static_w") != std::string::npos || name.find("l2_clip.scale") != std::string::npos) {
                    host_f32_tmp[name] = std::move(f32);
                }
            } else {
                ref.fmt = ti.fmt;
                ref.bytes = static_cast<size_t>(ti.bytes);
                if (!trunk_pool_.alloc_and_upload(ctx_, sec1.data() + ti.off, ref.bytes, ref.bda, err)) return false;
            }
            trunk_[name] = ref;
        }

        // Precompute stacked cross-pass msg_queries [4, D] per core layer
        const auto& q_cp = host_f32_tmp.at("model.llm.middle_cycle_cross_pass_queries");
        const auto& kv_cp = host_f32_tmp.at("model.llm.middle_cycle_cross_pass_kv_queries");
        const int core_len = c_.core_end - c_.core_start;
        msg_queries_bda_.assign(c_.n_phys, 0);
        for (int i = 0; i < core_len; ++i) {
            std::vector<float> mq(4u * c_.hidden);
            std::memcpy(mq.data() + 0 * c_.hidden, q_cp.data() + (2 * i + 0) * c_.hidden, c_.hidden * 4);
            std::memcpy(mq.data() + 1 * c_.hidden, kv_cp.data() + (2 * i + 0) * c_.hidden, c_.hidden * 4);
            std::memcpy(mq.data() + 2 * c_.hidden, kv_cp.data() + (2 * i + 1) * c_.hidden, c_.hidden * 4);
            std::memcpy(mq.data() + 3 * c_.hidden, q_cp.data() + (2 * i + 1) * c_.hidden, c_.hidden * 4);
            if (!trunk_pool_.alloc_and_upload(ctx_, mq.data(), mq.size() * 4, msg_queries_bda_[c_.core_start + i], err)) return false;
        }

        // Precompute static ShortConv [C, 4] (lag 3..0) for every physical layer
        static_sconv_k_bda_.resize(c_.n_phys, 0);
        static_sconv_v_bda_.resize(c_.n_phys, 0);
        q_clip_per_head_.assign(c_.n_phys, false);
        r_clip_per_head_.assign(c_.n_phys, false);
        const int kv_dim = c_.n_kv * c_.head_dim;
        for (int il = 0; il < c_.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            q_clip_per_head_[il] = (host_f32_tmp.at(p + ".attn.q_l2_clip.scale").size() >= static_cast<size_t>(c_.n_head * c_.head_dim));
            r_clip_per_head_[il] = (host_f32_tmp.at(p + ".attn.rel_l2_clip.scale").size() >= static_cast<size_t>(c_.n_head * c_.d_rel));
            if (c_.is_swa[il]) {
                static_sconv_k_bda_[il] = trunk_.at(p + ".attn.k_sconv.weight").bda;
                static_sconv_v_bda_[il] = trunk_.at(p + ".attn.v_sconv.weight").bda;
            } else {
                const auto& kw = host_f32_tmp.at(p + ".attn.k_sconv.static_w");
                const auto& vw = host_f32_tmp.at(p + ".attn.v_sconv.static_w");
                std::vector<float> kt(kv_dim * 4), vt(kv_dim * 4);
                for (int c = 0; c < kv_dim; ++c) {
                    for (int lag = 0; lag < 4; ++lag) {
                        kt[c * 4 + (3 - lag)] = kw[lag * kv_dim + c];
                        vt[c * 4 + (3 - lag)] = vw[lag * kv_dim + c];
                    }
                }
                if (!trunk_pool_.alloc_and_upload(ctx_, kt.data(), kt.size() * 4, static_sconv_k_bda_[il], err)) return false;
                if (!trunk_pool_.alloc_and_upload(ctx_, vt.data(), vt.size() * 4, static_sconv_v_bda_[il], err)) return false;
            }
        }
        sec1.clear();
        sec1.shrink_to_fit();

        // Pre-resolve all trunk tensor handles into flat per-layer tables (zero string/hash lookups per token)
        ref_embed_ = trunk_.at("model.llm.embed.weight");
        ref_embed_norm_ = trunk_.at("model.llm.embed_norm.weight");
        ref_out_query_ = trunk_.at("model.llm.attn_res.output_query");
        ref_out_norm_ = trunk_.at("model.llm.norm.weight");
        ref_unembed_ = trunk_.at("model.llm.unembed.weight");
        layer_refs_.assign(c_.n_phys, LayerRefs{});
        for (int il = 0; il < c_.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            auto& lr = layer_refs_[il];
            if (il > 0) lr.attn_res_q_bda = trunk_.at("model.llm.attn_res.attn_queries." + std::to_string(il - 1)).bda;
            lr.mlp_res_q_bda = trunk_.at("model.llm.attn_res.mlp_queries." + std::to_string(il)).bda;
            if (c_.is_swa[il]) {
                lr.attn_norm_bda = trunk_.at(p + ".attn_norm.weight").bda;
            } else {
                lr.q_in_norm_bda = trunk_.at(p + ".q_input_norm.weight").bda;
                lr.k_in_norm_bda = trunk_.at(p + ".k_input_norm.weight").bda;
                lr.v_in_norm_bda = trunk_.at(p + ".v_input_norm.weight").bda;
                lr.w_k_dyn = trunk_.at(p + ".attn.k_sconv.weight_proj");
                lr.w_v_dyn = trunk_.at(p + ".attn.v_sconv.weight_proj");
            }
            lr.wq = trunk_.at(p + ".attn.wq_du.weight");
            lr.wk = trunk_.at(p + ".attn.wk_dv.weight");
            lr.wv = trunk_.at(p + ".attn.wv_dv.weight");
            lr.wr = trunk_.at(p + ".attn.wr_du.weight");
            lr.w_sink = trunk_.at(p + ".attn.attn_sink_proj.weight");
            lr.w_gate_a = trunk_.at(p + ".attn.gate_attn.weight");
            lr.q_l2_scale_bda = trunk_.at(p + ".attn.q_l2_clip.scale").bda;
            lr.r_l2_scale_bda = trunk_.at(p + ".attn.rel_l2_clip.scale").bda;
            lr.rel_proj_bda = trunk_.at(p + ".attn.rel_logits_proj.proj").bda;
            lr.wo = trunk_.at(p + ".attn.wo_ud.weight");
            lr.attn_sconv_bda = trunk_.at(p + ".attn_sconv.weight").bda;
            lr.mlp_norm_bda = trunk_.at(p + ".mlp_norm.weight").bda;
            lr.w_router = trunk_.at(p + ".mlp.gate.weight");
            lr.router_bias_bda = trunk_.at(p + ".mlp.gate.bias").bda;
            lr.mlp_sconv_bda = trunk_.at(p + ".mlp_sconv.weight").bda;
            if (il >= c_.core_start && il < c_.core_end) {
                const char* cnames[4] = {"attn", "k", "v", "mlp"};
                for (int j = 0; j < 4; ++j) {
                    const std::string cp = p + ".controllers." + cnames[j];
                    lr.ctrl[j].down = trunk_.at(cp + ".down_weight");
                    lr.ctrl[j].gain = trunk_.at(cp + ".gain_weight");
                    lr.ctrl[j].forget = trunk_.at(cp + ".forget_weight");
                }
            }
        }

        // 2. Fit max_ctx_ to free VRAM (leaving room for scratch + headroom), then allocate KV, ShortConv, and scratch
        fit_ctx_to_vram();
        if (!alloc_kv_and_state(err)) return false;
        if (!alloc_batch_scratch(err)) return false;
        if (peer_ready_ && !alloc_peer_scratch(err)) return false;

        // 3. Load Section 4 experts in 3x loop-weighted vram_load_order: Primary VRAM -> Peer VRAM -> Host RAM
        if (!load_experts(model, opts, err)) return false;

        slot_alloc_.assign(max_slots_, false);
        slot_seq_len_.assign(max_slots_, 0);
        slot_snap_.assign(max_slots_, {});
        slot_ckpt_.assign(max_slots_, {});

        if (peer_ready_) {
            if (host_bda_experts_loaded_ > 0) {
                std::fprintf(stderr, "[inkling-vulkan] %s | kv=%s ctx=%d swa_ring=%d slots=%d | experts: %zu VRAM + %zu PeerVRAM + %zu HostBDA + %zu CPU / %zu total\n",
                             device_info().c_str(), kv_dtype_name(kv_dtype_), max_ctx_, swa_ring_, max_slots_,
                             vram_experts_loaded_, peer_experts_loaded_, host_bda_experts_loaded_, ram_experts_loaded_, model.expert_directory().size());
            } else {
                std::fprintf(stderr, "[inkling-vulkan] %s | kv=%s ctx=%d swa_ring=%d slots=%d | experts: %zu VRAM + %zu PeerVRAM + %zu RAM / %zu total\n",
                             device_info().c_str(), kv_dtype_name(kv_dtype_), max_ctx_, swa_ring_, max_slots_,
                             vram_experts_loaded_, peer_experts_loaded_, ram_experts_loaded_, model.expert_directory().size());
            }
        } else if (host_bda_experts_loaded_ > 0) {
            std::fprintf(stderr, "[inkling-vulkan] %s | kv=%s ctx=%d swa_ring=%d slots=%d | experts: %zu VRAM + %zu HostBDA + %zu CPU / %zu total\n",
                         device_info().c_str(), kv_dtype_name(kv_dtype_), max_ctx_, swa_ring_, max_slots_,
                         vram_experts_loaded_, host_bda_experts_loaded_, ram_experts_loaded_, model.expert_directory().size());
        } else {
            std::fprintf(stderr, "[inkling-vulkan] %s | kv=%s ctx=%d swa_ring=%d slots=%d | experts: %zu VRAM + %zu RAM / %zu total\n",
                         device_info().c_str(), kv_dtype_name(kv_dtype_), max_ctx_, swa_ring_, max_slots_,
                         vram_experts_loaded_, ram_experts_loaded_, model.expert_directory().size());
        }
        return true;
    }

    bool alloc_slot(int slot, int max_ctx, KvDtype kv_dtype, std::string& err) override {
        (void)kv_dtype;
        if (slot < 0 || slot >= max_slots_) {
            err = "slot index out of range";
            return false;
        }
        if (max_ctx > max_ctx_) {
            err = "requested slot max_ctx " + std::to_string(max_ctx) + " exceeds initialized max_ctx " + std::to_string(max_ctx_);
            return false;
        }
        slot_alloc_[slot] = true;
        slot_seq_len_[slot] = 0;
        slot_snap_[slot] = {};
        slot_ckpt_[slot] = {};
        return zero_slot_sconv(slot, err);
    }

    void free_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_) return;
        slot_alloc_[slot] = false;
        slot_seq_len_[slot] = 0;
        slot_snap_[slot] = {};
        slot_ckpt_[slot] = {};
    }

    void reset_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_ || !slot_alloc_[slot]) return;
        slot_seq_len_[slot] = 0;
        slot_snap_[slot].valid = false;
        slot_ckpt_[slot].valid = false;
        std::string ignore;
        zero_slot_sconv(slot, ignore);
    }

    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= max_slots_ || !slot_alloc_[slot] || seq_len <= 0) return false;
        std::string err;
        if (!capture_slot_state(slot, seq_len, slot_ckpt_[slot], err)) return false;
        return true;
    }

    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= max_slots_ || !slot_alloc_[slot]) return false;
        const auto& ck = slot_ckpt_[slot];
        if (!ck.valid || ck.seq_len != seq_len) return false;
        std::string err;
        if (!restore_slot_state(slot, ck, err)) return false;
        slot_seq_len_[slot] = seq_len;
        slot_snap_[slot].valid = false;
        return true;
    }

    void snapshot_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_ || !slot_alloc_[slot]) return;
        std::string err;
        capture_slot_state(slot, slot_seq_len_[slot], slot_snap_[slot], err);
    }

    void rollback_slot(int slot, int keep_len) override {
        if (slot < 0 || slot >= max_slots_ || !slot_alloc_[slot]) return;
        slot_seq_len_[slot] = keep_len;
        const auto& sn = slot_snap_[slot];
        if (sn.valid && keep_len == sn.seq_len) {
            std::string err;
            restore_slot_state(slot, sn, err);
        }
        slot_snap_[slot].valid = false;
    }

    bool forward_batch(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err) override {
        const int B_tot = batch.n_tokens;
        if (B_tot <= 0) return true;

        // Validate slots and positions
        for (int b = 0; b < B_tot; ++b) {
            const int s = batch.slot_ids[b];
            if (s < 0 || s >= max_slots_ || !slot_alloc_[s]) {
                err = "unallocated slot " + std::to_string(s);
                return false;
            }
            if (batch.pos[b] < 0 || batch.pos[b] >= max_ctx_) {
                err = "token position " + std::to_string(batch.pos[b]) + " out of range [0, " + std::to_string(max_ctx_) + ")";
                return false;
            }
        }

        // If batch exceeds scratch capacity, chunk sequentially preserving causal order
        if (B_tot > max_batch_) {
            const int V = c_.vocab_unpadded;
            const int D = c_.hidden;
            if (taps_out) {
                for (int k = 0; k < 4; ++k) taps_out->taps[k].assign(static_cast<size_t>(B_tot) * D, 0.0f);
            }
            size_t logit_row_off = 0;
            for (int off = 0; off < B_tot; off += max_batch_) {
                const int n = std::min(max_batch_, B_tot - off);
                StepBatch sub;
                sub.n_tokens = n;
                sub.slot_ids.assign(batch.slot_ids.begin() + off, batch.slot_ids.begin() + off + n);
                sub.pos.assign(batch.pos.begin() + off, batch.pos.begin() + off + n);
                sub.token_ids.assign(batch.token_ids.begin() + off, batch.token_ids.begin() + off + n);
                sub.img_embed_idx.assign(batch.img_embed_idx.begin() + off, batch.img_embed_idx.begin() + off + n);
                sub.img_embeds = batch.img_embeds;
                sub.want_logits.assign(batch.want_logits.begin() + off, batch.want_logits.begin() + off + n);
                sub.capture_taps = batch.capture_taps;
                float* sub_logits = logits_out ? (logits_out + logit_row_off * V) : nullptr;
                TapCapture sub_taps;
                if (!forward_chunk(sub, sub_logits, taps_out ? &sub_taps : nullptr, err)) return false;
                if (taps_out) {
                    for (int k = 0; k < 4; ++k) {
                        if (sub_taps.taps[k].size() == static_cast<size_t>(n) * D) {
                            std::memcpy(taps_out->taps[k].data() + static_cast<size_t>(off) * D,
                                        sub_taps.taps[k].data(), static_cast<size_t>(n) * D * 4);
                        }
                    }
                }
                logit_row_off += static_cast<size_t>(sub.count_logits());
            }
            return true;
        }
        return forward_chunk(batch, logits_out, taps_out, err);
    }

    bool selfcheck(std::string& err) override {
        if (!ensure_vk_ready(err)) return false;
        if (!run_gpu_kernel_selfcheck(ctx_, pipes_, err)) return false;
        if (model_ && model_->kind == ModelSourceKind::Strata) {
            std::vector<uint8_t> s5;
            if (!model_->rd.read_section(5, s5, err)) return false;
            if (s5.empty()) {
                err = "Section 5 sq.selfcheck is empty";
                return false;
            }
        }
        return true;
    }

private:
    bool ensure_vk_ready(std::string& err) {
        if (!vk_ready_) {
            if (!ctx_.init(init_gpu_index_, err)) return false;
            if (!pipes_.init(ctx_, err)) return false;
            expert_pool_.slab_bytes = (ctx_.vram_total_bytes <= (6ULL << 30)) ? (64ULL << 20) : DeviceSlabPool::kSlabBytes;
            vk_ready_ = true;
        }
        if (want_multi_gpu_ && !peer_ready_) {
            int p_idx = peer_gpu_index_;
            if (p_idx < 0 && ctx_.enumerated_gpu_count >= 2) {
                p_idx = (ctx_.selected_gpu_index == 0) ? 1 : 0;
            }
            if (p_idx >= 0 && p_idx != ctx_.selected_gpu_index) {
                if (!peer_ctx_.init(p_idx, err, false)) return false;
                if (!peer_pipes_.init(peer_ctx_, err)) return false;
                peer_expert_pool_.slab_bytes = (peer_ctx_.vram_total_bytes <= (6ULL << 30)) ? (64ULL << 20) : DeviceSlabPool::kSlabBytes;
                peer_gpu_index_ = p_idx;
                peer_ready_ = true;
            }
        }
        return true;
    }

    void cleanup() {
        if (peer_ready_) {
            peer_expert_pool_.clear(peer_ctx_);
            for (auto& b : peer_layer_experts_buf_) peer_ctx_.free_buf(b);
            peer_layer_experts_buf_.clear();
            peer_ctx_.free_buf(peer_uexp_); peer_ctx_.free_buf(peer_uoff_); peer_ctx_.free_buf(peer_ucnt_);
            peer_ctx_.free_buf(peer_pair_list_); peer_ctx_.free_buf(peer_topk_w_); peer_ctx_.free_buf(peer_meta_);
            peer_ctx_.free_buf(peer_mlp_in_host_); peer_ctx_.free_buf(peer_mlp_in_dev_);
            peer_ctx_.free_buf(peer_h_act_); peer_ctx_.free_buf(peer_y_pairs_dev_); peer_ctx_.free_buf(peer_y_pairs_host_);
            peer_expert_descs_.clear();
            peer_expert_resident_.clear();
            peer_experts_loaded_ = 0;
            peer_ctx_.shutdown();
            peer_ready_ = false;
        }
        if (!vk_ready_) return;
        trunk_pool_.clear(ctx_);
        expert_pool_.clear(ctx_);
        host_expert_pool_.clear(ctx_);
        host_bda_experts_loaded_ = 0;
        for (auto& b : layer_experts_buf_) ctx_.free_buf(b);
        layer_experts_buf_.clear();
        for (auto& b : swa_k_) ctx_.free_buf(b);
        for (auto& b : swa_v_) ctx_.free_buf(b);
        for (auto& b : swa_ks_) ctx_.free_buf(b);
        for (auto& b : swa_vs_) ctx_.free_buf(b);
        for (auto& b : glob_k_) ctx_.free_buf(b);
        for (auto& b : glob_v_) ctx_.free_buf(b);
        for (auto& b : glob_ks_) ctx_.free_buf(b);
        for (auto& b : glob_vs_) ctx_.free_buf(b);
        swa_k_.clear(); swa_v_.clear(); swa_ks_.clear(); swa_vs_.clear();
        glob_k_.clear(); glob_v_.clear(); glob_ks_.clear(); glob_vs_.clear();
        ctx_.free_buf(sconv_k_); ctx_.free_buf(sconv_v_); ctx_.free_buf(sconv_a_); ctx_.free_buf(sconv_m_);
        slot_snap_.clear();
        slot_ckpt_.clear();

        ctx_.free_buf(b_tok_ids_); ctx_.free_buf(b_img_idx_); ctx_.free_buf(b_img_emb_);
        ctx_.free_buf(b_slot_ids_); ctx_.free_buf(b_pos_); ctx_.free_buf(b_want_idx_);
        ctx_.free_buf(b_grp_slot_); ctx_.free_buf(b_grp_off_); ctx_.free_buf(b_grp_cnt_); ctx_.free_buf(b_grp_toks_);
        ctx_.free_buf(b_cur_); ctx_.free_buf(b_res_); ctx_.free_buf(b_blocks_); ctx_.free_buf(b_prelude_);
        ctx_.free_buf(b_bank_out_); ctx_.free_buf(b_msgs_);
        ctx_.free_buf(b_in0_); ctx_.free_buf(b_in1_); ctx_.free_buf(b_in2_);
        ctx_.free_buf(b_ctrl_cat_); ctx_.free_buf(b_ctrl_gate_); ctx_.free_buf(b_ctrl_g_); ctx_.free_buf(b_ctrl_f_);
        ctx_.free_buf(b_q_); ctx_.free_buf(b_k_raw_); ctx_.free_buf(b_v_raw_); ctx_.free_buf(b_r_raw_);
        ctx_.free_buf(b_sinks_); ctx_.free_buf(b_gate_a_); ctx_.free_buf(b_k_dyn_); ctx_.free_buf(b_v_dyn_);
        ctx_.free_buf(b_k_conv_); ctx_.free_buf(b_v_conv_); ctx_.free_buf(b_attn_out_); ctx_.free_buf(b_gqa_part_); ctx_.free_buf(b_o_proj_);
        ctx_.free_buf(b_a_sconv_); ctx_.free_buf(b_mlp_in_); ctx_.free_buf(b_r_logits_);
        ctx_.free_buf(b_topk_idx_); ctx_.free_buf(b_topk_w_); ctx_.free_buf(b_uexp_); ctx_.free_buf(b_uoff_);
        ctx_.free_buf(b_ucnt_); ctx_.free_buf(b_pair_list_); ctx_.free_buf(b_cold_pairs_); ctx_.free_buf(b_meta_);
        ctx_.free_buf(b_mlp_in_host_); ctx_.free_buf(b_cold_y_host_);
        ctx_.free_buf(b_h_act_); ctx_.free_buf(b_y_pairs_); ctx_.free_buf(b_moe_out_); ctx_.free_buf(b_m_sconv_);
        ctx_.free_buf(b_h_norm_); ctx_.free_buf(b_logits_);

        trunk_.clear();
        expert_ram_bodies_.clear();
        vram_experts_loaded_ = 0;
        ram_experts_loaded_ = 0;
        all_layers_vram_ = false;
        decode_cmd_valid_ = false;
        decode_ts_spans_.clear();
        decode_ts_next_ = 0;
    }

    struct SlotStateBackup {
        bool valid = false;
        int seq_len = -1;
        std::vector<uint8_t> sc_k, sc_v, sc_a, sc_m;
        std::vector<std::vector<uint8_t>> swa_k, swa_v;
        std::vector<std::vector<float>> swa_ks, swa_vs;
    };

    int compute_swa_ring(int ctx, int batch) const {
        if (ctx <= c_.swa_win) return ctx;
        int ring = c_.swa_win + std::max(batch, 64);
        ring = ((ring + 63) / 64) * 64;
        return std::min(ctx, ring);
    }

    size_t estimate_scratch_bytes() const {
        const size_t B = static_cast<size_t>(max_batch_);
        const size_t D = static_cast<size_t>(c_.hidden);
        const size_t q_dim = static_cast<size_t>(c_.n_head * c_.head_dim);
        const size_t kv_dim = static_cast<size_t>(c_.n_kv * c_.head_dim);
        const size_t max_pairs = B * static_cast<size_t>(c_.top_k);
        return (static_cast<size_t>(max_blocks_) + 18u) * B * D * 4u +
               (3u * q_dim + 4u * kv_dim) * B * 4u +
               max_pairs * (static_cast<size_t>(c_.inter) + D) * 4u +
               static_cast<size_t>(logits_chunk_) * static_cast<size_t>(c_.vocab_unpadded) * 4u +
               (16ULL << 20);
    }

    void fit_ctx_to_vram() {
        const size_t kv_dim = static_cast<size_t>(c_.n_kv * c_.head_dim);
        const size_t elem_b = kv_fp8_ ? 1u : 2u;
        const size_t tok_b = kv_dim * elem_b + (kv_fp8_ ? 4u : 0u);
        const size_t sc_b = static_cast<size_t>(max_slots_) * c_.n_visits * 3u * (kv_dim + static_cast<size_t>(c_.hidden)) * 4u;
        const size_t fixed_b = sc_b + estimate_scratch_bytes();

        size_t free_b = 0, tot_b = 0;
        ctx_.query_vram_budget(free_b, tot_b);
        const size_t headroom = (opts_.vram_reserve_mib >= 0)
            ? (static_cast<size_t>(opts_.vram_reserve_mib) << 20)
            : std::min<size_t>(256ULL << 20, tot_b / 8u);
        const size_t avail_for_kv = (free_b > fixed_b + headroom) ? (free_b - fixed_b - headroom) : 0;

        auto kv_bytes_for = [&](int ctx, int batch) -> size_t {
            const size_t sr = static_cast<size_t>(compute_swa_ring(ctx, batch));
            const size_t swa_b = 2u * static_cast<size_t>(c_.n_swa_visits) * static_cast<size_t>(max_slots_) * sr * tok_b;
            const size_t glob_b = 2u * static_cast<size_t>(c_.n_global_visits) * static_cast<size_t>(max_slots_) * static_cast<size_t>(ctx) * tok_b;
            return swa_b + glob_b;
        };

        if (avail_for_kv > 0 && kv_bytes_for(max_ctx_, max_batch_) > avail_for_kv) {
            const int orig_ctx = max_ctx_;
            if (opts_.chunk_auto && max_batch_ > 128) {
                max_batch_ = 128;
                logits_chunk_ = std::min(max_batch_, 16);
            }
            const size_t per_glob_tok = 2u * static_cast<size_t>(c_.n_global_visits) * static_cast<size_t>(max_slots_) * tok_b;
            const size_t min_swa_b = 2u * static_cast<size_t>(c_.n_swa_visits) * static_cast<size_t>(max_slots_) *
                                     static_cast<size_t>(compute_swa_ring(max_ctx_, max_batch_)) * tok_b;
            int fitted = std::min(orig_ctx, 512);
            if (avail_for_kv > min_swa_b && per_glob_tok > 0) {
                const size_t max_tok = (avail_for_kv - min_swa_b) / per_glob_tok;
                fitted = static_cast<int>(std::min<size_t>(static_cast<size_t>(orig_ctx), max_tok));
                fitted = std::max(std::min(orig_ctx, 512), (fitted / 256) * 256);
            }
            if (fitted < orig_ctx) {
                max_ctx_ = fitted;
                std::fprintf(stderr, "[inkling-vulkan] lowered max_ctx %d -> %d to fit %.2f GiB free VRAM\n",
                             orig_ctx, max_ctx_, static_cast<double>(free_b) / 1073741824.0);
            }
        }
        swa_ring_ = compute_swa_ring(max_ctx_, max_batch_);
    }

    bool capture_slot_state(int slot, int seq_len, SlotStateBackup& dst, std::string& err) {
        const size_t kv_dim = static_cast<size_t>(c_.n_kv * c_.head_dim);
        const size_t sc_kv_b = static_cast<size_t>(c_.n_visits) * 3u * kv_dim * 2u;
        const size_t sc_h_b  = static_cast<size_t>(c_.n_visits) * 3u * static_cast<size_t>(c_.hidden) * 2u;
        const size_t swa_slot_b = static_cast<size_t>(swa_ring_) * kv_dim * (kv_fp8_ ? 1u : 2u);

        dst.sc_k.resize(sc_kv_b);
        dst.sc_v.resize(sc_kv_b);
        dst.sc_a.resize(sc_h_b);
        dst.sc_m.resize(sc_h_b);
        if (!ctx_.download(dst.sc_k.data(), sconv_k_, sc_kv_b, err, static_cast<size_t>(slot) * sc_kv_b) ||
            !ctx_.download(dst.sc_v.data(), sconv_v_, sc_kv_b, err, static_cast<size_t>(slot) * sc_kv_b) ||
            !ctx_.download(dst.sc_a.data(), sconv_a_, sc_h_b,  err, static_cast<size_t>(slot) * sc_h_b) ||
            !ctx_.download(dst.sc_m.data(), sconv_m_, sc_h_b,  err, static_cast<size_t>(slot) * sc_h_b)) {
            dst.valid = false;
            return false;
        }
        dst.swa_k.resize(c_.n_swa_visits);
        dst.swa_v.resize(c_.n_swa_visits);
        if (kv_fp8_) {
            dst.swa_ks.resize(c_.n_swa_visits);
            dst.swa_vs.resize(c_.n_swa_visits);
        }
        for (int i = 0; i < c_.n_swa_visits; ++i) {
            dst.swa_k[i].resize(swa_slot_b);
            dst.swa_v[i].resize(swa_slot_b);
            if (!ctx_.download(dst.swa_k[i].data(), swa_k_[i], swa_slot_b, err, static_cast<size_t>(slot) * swa_slot_b) ||
                !ctx_.download(dst.swa_v[i].data(), swa_v_[i], swa_slot_b, err, static_cast<size_t>(slot) * swa_slot_b)) {
                dst.valid = false;
                return false;
            }
            if (kv_fp8_) {
                dst.swa_ks[i].resize(swa_ring_);
                dst.swa_vs[i].resize(swa_ring_);
                const size_t sc_b = static_cast<size_t>(swa_ring_) * 4u;
                if (!ctx_.download(dst.swa_ks[i].data(), swa_ks_[i], sc_b, err, static_cast<size_t>(slot) * sc_b) ||
                    !ctx_.download(dst.swa_vs[i].data(), swa_vs_[i], sc_b, err, static_cast<size_t>(slot) * sc_b)) {
                    dst.valid = false;
                    return false;
                }
            }
        }
        dst.seq_len = seq_len;
        dst.valid = true;
        return true;
    }

    bool restore_slot_state(int slot, const SlotStateBackup& src, std::string& err) {
        if (!src.valid) return false;
        const size_t kv_dim = static_cast<size_t>(c_.n_kv * c_.head_dim);
        const size_t sc_kv_b = static_cast<size_t>(c_.n_visits) * 3u * kv_dim * 2u;
        const size_t sc_h_b  = static_cast<size_t>(c_.n_visits) * 3u * static_cast<size_t>(c_.hidden) * 2u;
        const size_t swa_slot_b = static_cast<size_t>(swa_ring_) * kv_dim * (kv_fp8_ ? 1u : 2u);

        if (!ctx_.upload(sconv_k_, src.sc_k.data(), sc_kv_b, err, static_cast<size_t>(slot) * sc_kv_b) ||
            !ctx_.upload(sconv_v_, src.sc_v.data(), sc_kv_b, err, static_cast<size_t>(slot) * sc_kv_b) ||
            !ctx_.upload(sconv_a_, src.sc_a.data(), sc_h_b,  err, static_cast<size_t>(slot) * sc_h_b) ||
            !ctx_.upload(sconv_m_, src.sc_m.data(), sc_h_b,  err, static_cast<size_t>(slot) * sc_h_b)) {
            return false;
        }
        for (int i = 0; i < c_.n_swa_visits; ++i) {
            if (!ctx_.upload(swa_k_[i], src.swa_k[i].data(), swa_slot_b, err, static_cast<size_t>(slot) * swa_slot_b) ||
                !ctx_.upload(swa_v_[i], src.swa_v[i].data(), swa_slot_b, err, static_cast<size_t>(slot) * swa_slot_b)) {
                return false;
            }
            if (kv_fp8_) {
                const size_t sc_b = static_cast<size_t>(swa_ring_) * 4u;
                if (!ctx_.upload(swa_ks_[i], src.swa_ks[i].data(), sc_b, err, static_cast<size_t>(slot) * sc_b) ||
                    !ctx_.upload(swa_vs_[i], src.swa_vs[i].data(), sc_b, err, static_cast<size_t>(slot) * sc_b)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool zero_slot_sconv(int slot, std::string& err) {
        const size_t kv_b = static_cast<size_t>(c_.n_visits) * 3u * static_cast<size_t>(c_.n_kv * c_.head_dim) * 2u;
        const size_t h_b  = static_cast<size_t>(c_.n_visits) * 3u * static_cast<size_t>(c_.hidden) * 2u;
        if (!ctx_.begin_cmd(err)) return false;
        ctx_.fill_buf(sconv_k_.buf, static_cast<VkDeviceSize>(slot) * kv_b, kv_b, 0);
        ctx_.fill_buf(sconv_v_.buf, static_cast<VkDeviceSize>(slot) * kv_b, kv_b, 0);
        ctx_.fill_buf(sconv_a_.buf, static_cast<VkDeviceSize>(slot) * h_b, h_b, 0);
        ctx_.fill_buf(sconv_m_.buf, static_cast<VkDeviceSize>(slot) * h_b, h_b, 0);
        return ctx_.submit_and_wait(err);
    }

    bool alloc_kv_and_state(std::string& err) {
        const size_t kv_dim = static_cast<size_t>(c_.n_kv * c_.head_dim);
        const size_t elem_b = kv_fp8_ ? 1u : 2u;

        // 1. ShortConv 3-lag BF16 state pools
        const size_t sc_kv_b = static_cast<size_t>(max_slots_) * c_.n_visits * 3u * kv_dim * 2u;
        const size_t sc_h_b  = static_cast<size_t>(max_slots_) * c_.n_visits * 3u * static_cast<size_t>(c_.hidden) * 2u;
        if (!ctx_.alloc_device(sc_kv_b, sconv_k_, err) || !ctx_.alloc_device(sc_kv_b, sconv_v_, err) ||
            !ctx_.alloc_device(sc_h_b, sconv_a_, err) || !ctx_.alloc_device(sc_h_b, sconv_m_, err)) return false;
        if (!ctx_.zero_buf(sconv_k_, err) || !ctx_.zero_buf(sconv_v_, err) ||
            !ctx_.zero_buf(sconv_a_, err) || !ctx_.zero_buf(sconv_m_, err)) return false;

        // 2. SWA KV pools (40 visits)
        const size_t swa_toks = static_cast<size_t>(max_slots_) * swa_ring_;
        const size_t swa_b = swa_toks * kv_dim * elem_b;
        swa_k_.resize(c_.n_swa_visits);
        swa_v_.resize(c_.n_swa_visits);
        if (kv_fp8_) { swa_ks_.resize(c_.n_swa_visits); swa_vs_.resize(c_.n_swa_visits); }
        for (int i = 0; i < c_.n_swa_visits; ++i) {
            if (!ctx_.alloc_device(swa_b, swa_k_[i], err) || !ctx_.alloc_device(swa_b, swa_v_[i], err)) return false;
            if (kv_fp8_) {
                if (!ctx_.alloc_device(swa_toks * 4u, swa_ks_[i], err) ||
                    !ctx_.alloc_device(swa_toks * 4u, swa_vs_[i], err)) return false;
            }
        }

        // 3. Global KV pools (8 visits)
        const size_t glob_toks = static_cast<size_t>(max_slots_) * max_ctx_;
        const size_t glob_b = glob_toks * kv_dim * elem_b;
        glob_k_.resize(c_.n_global_visits);
        glob_v_.resize(c_.n_global_visits);
        if (kv_fp8_) { glob_ks_.resize(c_.n_global_visits); glob_vs_.resize(c_.n_global_visits); }
        for (int i = 0; i < c_.n_global_visits; ++i) {
            if (!ctx_.alloc_device(glob_b, glob_k_[i], err) || !ctx_.alloc_device(glob_b, glob_v_[i], err)) return false;
            if (kv_fp8_) {
                if (!ctx_.alloc_device(glob_toks * 4u, glob_ks_[i], err) ||
                    !ctx_.alloc_device(glob_toks * 4u, glob_vs_[i], err)) return false;
            }
        }
        return true;
    }

    bool alloc_batch_scratch(std::string& err) {
        const size_t B = static_cast<size_t>(max_batch_);
        const size_t D = static_cast<size_t>(c_.hidden);
        const size_t q_dim = static_cast<size_t>(c_.n_head * c_.head_dim);
        const size_t kv_dim = static_cast<size_t>(c_.n_kv * c_.head_dim);
        const size_t r_dim = static_cast<size_t>(c_.n_head * c_.d_rel);
        const size_t max_pairs = B * static_cast<size_t>(c_.top_k);
        const size_t max_blocks = static_cast<size_t>(max_blocks_);

        // Persistent host-coherent metadata buffers eliminate per-step synchronous upload submissions.
        return ctx_.alloc_host(B * 4, b_tok_ids_, err) &&
               ctx_.alloc_host(B * 4, b_img_idx_, err) &&
               ctx_.alloc_host(B * 4, b_slot_ids_, err) &&
               ctx_.alloc_host(B * 4, b_pos_, err) &&
               ctx_.alloc_host(B * 4, b_want_idx_, err) &&
               ctx_.alloc_host(B * 4, b_grp_slot_, err) &&
               ctx_.alloc_host(B * 4, b_grp_off_, err) &&
               ctx_.alloc_host(B * 4, b_grp_cnt_, err) &&
               ctx_.alloc_host(B * 4, b_grp_toks_, err) &&
               ctx_.alloc_device(B * D * 4, b_cur_, err) &&
               ctx_.alloc_device(B * D * 4, b_res_, err) &&
               ctx_.alloc_device(max_blocks * B * D * 4, b_blocks_, err) &&
               ctx_.alloc_device(B * D * 4, b_prelude_, err) &&
               ctx_.alloc_device(B * D * 4, b_bank_out_, err) &&
               ctx_.alloc_device(4 * B * D * 4, b_msgs_, err) &&
               ctx_.alloc_device(B * D * 4, b_in0_, err) &&
               ctx_.alloc_device(B * D * 4, b_in1_, err) &&
               ctx_.alloc_device(B * D * 4, b_in2_, err) &&
               ctx_.alloc_device(B * 2 * D * 4, b_ctrl_cat_, err) &&
               ctx_.alloc_device(B * static_cast<size_t>(c_.gate_rank) * 4, b_ctrl_gate_, err) &&
               ctx_.alloc_device(B * D * 4, b_ctrl_g_, err) &&
               ctx_.alloc_device(B * D * 4, b_ctrl_f_, err) &&
               ctx_.alloc_device(B * q_dim * 4, b_q_, err) &&
               ctx_.alloc_device(B * kv_dim * 4, b_k_raw_, err) &&
               ctx_.alloc_device(B * kv_dim * 4, b_v_raw_, err) &&
               ctx_.alloc_device(B * r_dim * 4, b_r_raw_, err) &&
               ctx_.alloc_device(B * static_cast<size_t>(c_.n_head) * 4, b_sinks_, err) &&
               ctx_.alloc_device(B * q_dim * 4, b_gate_a_, err) &&
               ctx_.alloc_device(B * static_cast<size_t>(c_.n_kv * 4) * 4, b_k_dyn_, err) &&
               ctx_.alloc_device(B * static_cast<size_t>(c_.n_kv * 4) * 4, b_v_dyn_, err) &&
               ctx_.alloc_device(B * kv_dim * 4, b_k_conv_, err) &&
               ctx_.alloc_device(B * kv_dim * 4, b_v_conv_, err) &&
               ctx_.alloc_device(B * q_dim * 4, b_attn_out_, err) &&
               ctx_.alloc_device(static_cast<size_t>(c_.n_head) * kGqaDecodeSplits * 528u, b_gqa_part_, err) &&
               ctx_.alloc_device(B * D * 4, b_o_proj_, err) &&
               ctx_.alloc_device(B * D * 4, b_a_sconv_, err) &&
               ctx_.alloc_device(B * D * 4, b_mlp_in_, err) &&
               ctx_.alloc_device(B * static_cast<size_t>(c_.n_experts) * 4, b_r_logits_, err) &&
               ctx_.alloc_device(max_pairs * 4, b_topk_idx_, err) &&
               ctx_.alloc_device(max_pairs * 4, b_topk_w_, err) &&
               ctx_.alloc_device(static_cast<size_t>(c_.n_experts) * 4, b_uexp_, err) &&
               ctx_.alloc_device(static_cast<size_t>(c_.n_experts) * 4, b_uoff_, err) &&
               ctx_.alloc_device(static_cast<size_t>(c_.n_experts) * 4, b_ucnt_, err) &&
               ctx_.alloc_device(max_pairs * 4, b_pair_list_, err) &&
               ctx_.alloc_host(16 + max_pairs * 12, b_cold_pairs_, err) &&
               ctx_.alloc_device(16, b_meta_, err) &&
               ctx_.alloc_host(B * D * 4, b_mlp_in_host_, err) &&
               ctx_.alloc_host(max_pairs * D * 4, b_cold_y_host_, err) &&
               ctx_.alloc_device(max_pairs * static_cast<size_t>(c_.inter) * 4, b_h_act_, err) &&
               ctx_.alloc_device(max_pairs * D * 4, b_y_pairs_, err) &&
               ctx_.alloc_device(B * D * 4, b_moe_out_, err) &&
               ctx_.alloc_device(B * D * 4, b_m_sconv_, err) &&
               ctx_.alloc_device(B * D * 4, b_h_norm_, err) &&
               ctx_.alloc_device(static_cast<size_t>(logits_chunk_) * static_cast<size_t>(c_.vocab_unpadded) * 4, b_logits_, err);
    }

    bool alloc_peer_scratch(std::string& err) {
        const size_t B = static_cast<size_t>(max_batch_);
        const size_t D = static_cast<size_t>(c_.hidden);
        const size_t max_pairs = B * static_cast<size_t>(c_.top_k);
        return peer_ctx_.alloc_host(static_cast<size_t>(c_.n_experts) * 4, peer_uexp_, err) &&
               peer_ctx_.alloc_host(static_cast<size_t>(c_.n_experts) * 4, peer_uoff_, err) &&
               peer_ctx_.alloc_host(static_cast<size_t>(c_.n_experts) * 4, peer_ucnt_, err) &&
               peer_ctx_.alloc_host(max_pairs * 4, peer_pair_list_, err) &&
               peer_ctx_.alloc_host(max_pairs * 4, peer_topk_w_, err) &&
               peer_ctx_.alloc_host(16, peer_meta_, err) &&
               peer_ctx_.alloc_host(B * D * 4, peer_mlp_in_host_, err) &&
               peer_ctx_.alloc_device(B * D * 4, peer_mlp_in_dev_, err) &&
               peer_ctx_.alloc_device(max_pairs * static_cast<size_t>(c_.inter) * 4, peer_h_act_, err) &&
               peer_ctx_.alloc_device(max_pairs * D * 4, peer_y_pairs_dev_, err) &&
               peer_ctx_.alloc_host(max_pairs * D * 4, peer_y_pairs_host_, err);
    }

    bool load_experts(const InkModelFile& model, const BackendOpts& opts, std::string& err) {
        const auto& dir = model.expert_directory();
        expert_ram_bodies_.assign(dir.size(), {});
        expert_vram_descs_.assign(static_cast<size_t>(c_.n_phys) * c_.n_experts, InkVkExpertDev{});
        layer_all_vram_.assign(c_.n_phys, true);
        layer_n_vram_.assign(c_.n_phys, 0);
        layer_has_peer_.assign(c_.n_phys, false);
        peer_expert_descs_.clear();
        peer_expert_resident_.clear();
        peer_experts_loaded_ = 0;
        host_bda_experts_loaded_ = 0;
        host_expert_pool_.use_host = true;
        host_expert_pool_.slab_bytes = 64ULL << 20;

        size_t free_b = 0, tot_b = 0;
        ctx_.query_vram_budget(free_b, tot_b);
        const size_t reserve_b = (opts.vram_reserve_mib >= 0)
            ? (static_cast<size_t>(opts.vram_reserve_mib) << 20)
            : (512ULL << 20);
        size_t vram_budget = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_gb >= 0.0) {
            vram_budget = std::min(vram_budget, static_cast<size_t>(opts.vram_experts_gb * 1073741824.0));
        }

        size_t vram_used = 0;
        vram_experts_loaded_ = 0;
        ram_experts_loaded_ = 0;

        std::vector<int> idx_to_flat(dir.size(), -1);
        for (int il = 0; il < c_.n_phys; ++il) {
            for (int e = 0; e < c_.n_experts; ++e) {
                const int d_i = model.dir_index_of[il * c_.n_experts + e];
                if (d_i >= 0 && static_cast<size_t>(d_i) < dir.size()) {
                    idx_to_flat[d_i] = il * c_.n_experts + e;
                }
            }
        }

        // Build placement order:
        // - Single-GPU: use model.vram_load_order (minimizes slow CPU RAM misses on hot experts).
        // - Multi-GPU (peer_ready_): pack full layers onto Primary in (3x core first, then hottest layer avg rank,
        //   then within-layer vram_load_order). This concentrates Peer overflow into the fewest physical layers so
        //   all other visits run 100% sync-free on Primary, cutting decode submits by ~8x!
        std::vector<uint16_t> place_order;
        if (peer_ready_) {
            std::vector<double> layer_rank_sum(static_cast<size_t>(c_.n_phys), 0.0);
            std::vector<int> layer_rank_cnt(static_cast<size_t>(c_.n_phys), 0);
            std::vector<std::vector<uint16_t>> by_layer(static_cast<size_t>(c_.n_phys));
            for (size_t r = 0; r < model.vram_load_order.size(); ++r) {
                const uint16_t idx = model.vram_load_order[r];
                if (idx >= dir.size() || idx_to_flat[idx] < 0) continue;
                const int il = idx_to_flat[idx] / c_.n_experts;
                by_layer[static_cast<size_t>(il)].push_back(idx);
                layer_rank_sum[static_cast<size_t>(il)] += static_cast<double>(r);
                layer_rank_cnt[static_cast<size_t>(il)] += 1;
            }
            std::vector<int> layer_order(static_cast<size_t>(c_.n_phys));
            for (int il = 0; il < c_.n_phys; ++il) layer_order[static_cast<size_t>(il)] = il;
            std::stable_sort(layer_order.begin(), layer_order.end(), [&](int a, int b) {
                const bool ca = (a >= c_.core_start && a < c_.core_end);
                const bool cb = (b >= c_.core_start && b < c_.core_end);
                if (ca != cb) return ca;
                const double ra = layer_rank_cnt[a] > 0 ? (layer_rank_sum[a] / layer_rank_cnt[a]) : 1e18;
                const double rb = layer_rank_cnt[b] > 0 ? (layer_rank_sum[b] / layer_rank_cnt[b]) : 1e18;
                return ra < rb;
            });
            place_order.reserve(model.vram_load_order.size());
            for (int il : layer_order) {
                for (uint16_t idx : by_layer[static_cast<size_t>(il)]) place_order.push_back(idx);
            }
        } else {
            place_order = model.vram_load_order;
        }

        std::vector<uint16_t> overflow_indices;
        std::vector<uint8_t> body;
        for (uint16_t idx : place_order) {
            if (idx >= dir.size()) continue;
            const auto& ent = dir[idx];
            if (!model.read_expert_body(idx, body, err)) return false;

            const bool gpu_codec_ok = (ent.gu_code_id != static_cast<uint8_t>(SkCode::GGUF_RAW)) &&
                                      (ent.dn_code_id != static_cast<uint8_t>(SkCode::GGUF_RAW));
            const size_t aligned = (body.size() + 255u) & ~size_t(255u);
            if (gpu_codec_ok && idx_to_flat[idx] >= 0 && (vram_used + aligned <= vram_budget)) {
                uint64_t bda = 0;
                if (expert_pool_.alloc_and_upload(ctx_, body.data(), body.size(), bda, err)) {
                    InkVkExpertDev ed{bda, ent.dn_offset, ent.gu_code_id, ent.dn_code_id};
                    expert_vram_descs_[static_cast<size_t>(idx_to_flat[idx])] = ed;
                    vram_used += aligned;
                    ++vram_experts_loaded_;
                    continue;
                }
                // VRAM full -> fall through to Peer VRAM / host RAM cleanly
                err.clear();
                vram_budget = vram_used;
            }
            expert_ram_bodies_[idx] = std::move(body);
            overflow_indices.push_back(idx);
            ++ram_experts_loaded_;
        }

        // Tier 2: Place overflow experts onto heterogeneous Peer GPU VRAM (zero trunk/KV/unembed!)
        if (peer_ready_) {
            peer_expert_descs_.assign(static_cast<size_t>(c_.n_phys) * c_.n_experts, InkVkExpertDev{});
            peer_expert_resident_.assign(static_cast<size_t>(c_.n_phys) * c_.n_experts, 0);

            if (!overflow_indices.empty()) {
                size_t p_free = 0, p_tot = 0;
                peer_ctx_.query_vram_budget(p_free, p_tot);
                const size_t p_reserve = std::max<size_t>(384ULL << 20, p_tot / 10u);
                size_t peer_budget = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
                if (const char* pe = std::getenv("STRATA_VK_PEER_VRAM_GB"); pe && pe[0] != '\0') {
                    const double gb = std::atof(pe);
                    if (gb >= 0.0) {
                        peer_budget = std::min(peer_budget, static_cast<size_t>(gb * 1073741824.0));
                    }
                }
                size_t peer_max_cnt = overflow_indices.size();
                if (const char* pm = std::getenv("STRATA_VK_PEER_MAX_EXPERTS"); pm && pm[0] != '\0') {
                    const long m = std::atol(pm);
                    if (m >= 0) peer_max_cnt = std::min(peer_max_cnt, static_cast<size_t>(m));
                }

                // overflow_indices is already in layer-coherent priority order (3x core first, then hottest layers)
                size_t peer_used = 0;
                for (uint16_t idx : overflow_indices) {
                    if (peer_experts_loaded_ >= peer_max_cnt) break;
                    const int flat = idx_to_flat[idx];
                    if (flat < 0) continue;
                    const auto& ent = dir[idx];
                    const bool gpu_codec_ok = (ent.gu_code_id != static_cast<uint8_t>(SkCode::GGUF_RAW)) &&
                                              (ent.dn_code_id != static_cast<uint8_t>(SkCode::GGUF_RAW));
                    const auto& eb = expert_ram_bodies_[idx];
                    const size_t aligned = (eb.size() + 255u) & ~size_t(255u);
                    if (!gpu_codec_ok || eb.empty() || (peer_used + aligned > peer_budget)) continue;
                    uint64_t bda = 0;
                    if (peer_expert_pool_.alloc_and_upload(peer_ctx_, eb.data(), eb.size(), bda, err)) {
                        InkVkExpertDev ed{bda, ent.dn_offset, ent.gu_code_id, ent.dn_code_id};
                        peer_expert_descs_[static_cast<size_t>(flat)] = ed;
                        peer_expert_resident_[static_cast<size_t>(flat)] = 1;
                        layer_has_peer_[static_cast<size_t>(flat / c_.n_experts)] = true;
                        peer_used += aligned;
                        ++peer_experts_loaded_;
                        if (ram_experts_loaded_ > 0) --ram_experts_loaded_;
                        expert_ram_bodies_[idx].clear();
                        expert_ram_bodies_[idx].shrink_to_fit();
                    } else {
                        err.clear();
                        break;
                    }
                }
            }

            peer_layer_experts_buf_.resize(c_.n_phys);
            for (int il = 0; il < c_.n_phys; ++il) {
                const InkVkExpertDev* row = peer_expert_descs_.data() + static_cast<size_t>(il) * c_.n_experts;
                if (!peer_ctx_.alloc_device(static_cast<size_t>(c_.n_experts) * sizeof(InkVkExpertDev),
                                            peer_layer_experts_buf_[il], err)) return false;
                if (!peer_ctx_.upload(peer_layer_experts_buf_[il], row,
                                      static_cast<size_t>(c_.n_experts) * sizeof(InkVkExpertDev), err)) return false;
            }
        }

        // Tier 3A: Zero-copy PCIe Host BDA for remaining overflow experts on >=6 GiB GPUs (eliminates CPU syncs
        // and preserves the single reusable cmd_decode submission path on 1-GPU hybrid!). Opt-out: STRATA_VK_HOST_BDA=0.
        bool use_host_bda = (ctx_.vram_total_bytes >= (6ULL << 30));
        if (const char* he = std::getenv("STRATA_VK_HOST_BDA"); he && he[0] != '\0') {
            use_host_bda = (he[0] != '0');
        }
        if (use_host_bda && ram_experts_loaded_ > 0 && !overflow_indices.empty()) {
            size_t avail_ram_b = 0;
            if (std::FILE* mf = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof(line), mf)) {
                    unsigned long long kb = 0;
                    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                        avail_ram_b = static_cast<size_t>(kb) * 1024u;
                        break;
                    }
                }
                std::fclose(mf);
            }
            size_t host_budget = (avail_ram_b > 0) ? static_cast<size_t>(static_cast<double>(avail_ram_b) * 0.45) : (8ULL << 30);
            if (opts.ram_experts_gb >= 0.0) {
                host_budget = std::min(host_budget, static_cast<size_t>(opts.ram_experts_gb * 1073741824.0));
            }
            size_t host_used = 0;
            for (uint16_t idx : overflow_indices) {
                const auto& eb = expert_ram_bodies_[idx];
                if (eb.empty()) continue;
                const int flat = idx_to_flat[idx];
                if (flat < 0) continue;
                const auto& ent = dir[idx];
                const bool gpu_codec_ok = (ent.gu_code_id != static_cast<uint8_t>(SkCode::GGUF_RAW)) &&
                                          (ent.dn_code_id != static_cast<uint8_t>(SkCode::GGUF_RAW));
                const size_t aligned = (eb.size() + 255u) & ~size_t(255u);
                if (!gpu_codec_ok || (host_used + aligned > host_budget)) continue;
                uint64_t bda = 0;
                if (host_expert_pool_.alloc_and_upload(ctx_, eb.data(), eb.size(), bda, err)) {
                    InkVkExpertDev ed{bda, ent.dn_offset, ent.gu_code_id, ent.dn_code_id};
                    expert_vram_descs_[static_cast<size_t>(flat)] = ed;
                    host_used += aligned;
                    ++host_bda_experts_loaded_;
                    if (ram_experts_loaded_ > 0) --ram_experts_loaded_;
                    expert_ram_bodies_[idx].clear();
                    expert_ram_bodies_[idx].shrink_to_fit();
                } else {
                    err.clear();
                    break;
                }
            }
        }

        layer_experts_buf_.resize(c_.n_phys);
        all_layers_vram_ = true;
        for (int il = 0; il < c_.n_phys; ++il) {
            int n_v = 0;
            const InkVkExpertDev* row = expert_vram_descs_.data() + static_cast<size_t>(il) * c_.n_experts;
            for (int e = 0; e < c_.n_experts; ++e) {
                if (row[e].body_bda != 0) ++n_v;
            }
            layer_n_vram_[il] = n_v;
            layer_all_vram_[il] = (n_v == c_.n_experts);
            if (!layer_all_vram_[il]) all_layers_vram_ = false;
            if (!ctx_.alloc_device(static_cast<size_t>(c_.n_experts) * sizeof(InkVkExpertDev), layer_experts_buf_[il], err)) return false;
            if (!ctx_.upload(layer_experts_buf_[il], row, static_cast<size_t>(c_.n_experts) * sizeof(InkVkExpertDev), err)) return false;
        }
        return true;
    }

    void cmd_linear(uint64_t x_bda, const VkTensorRef& w, uint64_t y_bda, int M,
                    int N_override = 0, uint64_t row_idx_bda = 0, int row_off = 0, int y_stride = 0) {
        const int N = N_override > 0 ? N_override : w.rows;
        const int K = w.cols;
        const int ys = y_stride > 0 ? y_stride : N;
        if (is_sk_fmt(w.fmt)) {
            PcLinearSk pc{x_bda, w.bda, y_bda, row_idx_bda, M, N, K, w.fmt, row_off, ys};
            ctx_.dispatch(M == 1 ? pipes_.linear_sk_b1 : pipes_.linear_sk, static_cast<uint32_t>((N + 3) / 4), static_cast<uint32_t>((M + 3) / 4), 1, &pc, sizeof(pc));
        } else {
            PcLinearDense pc{x_bda, w.bda, y_bda, row_idx_bda, M, N, K, w.fmt, w.rows, row_off, ys};
            ctx_.dispatch(M == 1 ? pipes_.linear_dense_b1 : pipes_.linear_dense, static_cast<uint32_t>((N + 7) / 8), static_cast<uint32_t>((M + 3) / 4), 1, &pc, sizeof(pc));
        }
    }

    void cmd_rms(uint64_t x_bda, uint64_t w_bda, uint64_t out_bda, int M, int D) {
        PcRmsNorm pc{x_bda, w_bda, out_bda, D, c_.rms_eps};
        ctx_.dispatch(pipes_.rms_norm, static_cast<uint32_t>(M), 1, 1, &pc, sizeof(pc));
    }

    void cmd_add(uint64_t a_bda, uint64_t b_bda, uint64_t out_bda, uint32_t n) {
        PcAddVec pc{a_bda, b_bda, out_bda, n};
        ctx_.dispatch(pipes_.add_vec, (n + 255u) / 256u, 1, 1, &pc, sizeof(pc));
    }

    struct CtrlRefs {
        VkTensorRef down{}, gain{}, forget{};
    };
    struct LayerRefs {
        uint64_t attn_res_q_bda = 0;
        uint64_t mlp_res_q_bda = 0;
        uint64_t attn_norm_bda = 0;
        uint64_t q_in_norm_bda = 0;
        uint64_t k_in_norm_bda = 0;
        uint64_t v_in_norm_bda = 0;
        VkTensorRef wq{}, wk{}, wv{}, wr{}, w_sink{}, w_gate_a{}, w_k_dyn{}, w_v_dyn{}, wo{}, w_router{};
        uint64_t q_l2_scale_bda = 0;
        uint64_t r_l2_scale_bda = 0;
        uint64_t rel_proj_bda = 0;
        uint64_t attn_sconv_bda = 0;
        uint64_t mlp_norm_bda = 0;
        uint64_t router_bias_bda = 0;
        uint64_t mlp_sconv_bda = 0;
        CtrlRefs ctrl[4]{};
    };

    void cmd_loop_ctrl(uint64_t cur_bda, uint64_t msg_bda, const CtrlRefs& cr, int M) {
        const int D = c_.hidden;
        PcLoopCtrl pc0{cur_bda, msg_bda, 0, 0, b_ctrl_cat_.bda, 0, D, c_.rms_eps};
        ctx_.dispatch(pipes_.loop_ctrl, static_cast<uint32_t>(M), 1, 1, &pc0, sizeof(pc0));
        ctx_.barrier();
        cmd_linear(b_ctrl_cat_.bda, cr.down, b_ctrl_gate_.bda, M);
        ctx_.barrier();
        cmd_linear(b_ctrl_gate_.bda, cr.gain, b_ctrl_g_.bda, M);
        cmd_linear(b_ctrl_gate_.bda, cr.forget, b_ctrl_f_.bda, M);
        ctx_.barrier();
        PcLoopCtrl pc1{cur_bda, msg_bda, b_ctrl_g_.bda, b_ctrl_f_.bda, cur_bda, 1, D, c_.rms_eps};
        ctx_.dispatch(pipes_.loop_ctrl, static_cast<uint32_t>(M), 1, 1, &pc1, sizeof(pc1));
        ctx_.barrier();
    }

    bool forward_chunk(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err) {
        const int B = batch.n_tokens;
        struct ProfScope {
            VkContext& c;
            VkContext* p;
            ProfScope(VkContext& ctx, VkContext* peer, int n) : c(ctx), p(peer) {
                c.prof_begin_batch(n);
                if (p) p->prof_begin_batch(n);
            }
            ~ProfScope() {
                c.prof_end_batch();
                if (p) p->prof_end_batch();
            }
        } prof_scope(ctx_, peer_ready_ ? &peer_ctx_ : nullptr, B);
        const int D = c_.hidden;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int block_stride = max_batch_ * D;

        // Build per-slot causal token groups for ShortConv4 (zero heap alloc fast path for B == 1 decode)
        int32_t gs_one = 0, go_one = 0, gc_one = 1, gt_one = 0;
        std::vector<int32_t> grp_slot, grp_off, grp_cnt, grp_toks;
        const int32_t* p_gs = &gs_one;
        const int32_t* p_go = &go_one;
        const int32_t* p_gc = &gc_one;
        const int32_t* p_gt = &gt_one;
        int n_groups = 1;
        if (B == 1) {
            gs_one = batch.slot_ids[0];
        } else {
            std::unordered_map<int, std::vector<int>> by_slot;
            for (int b = 0; b < B; ++b) by_slot[batch.slot_ids[b]].push_back(b);
            for (auto& kv : by_slot) {
                auto& tv = kv.second;
                std::sort(tv.begin(), tv.end(), [&](int a, int b) { return batch.pos[a] < batch.pos[b]; });
                grp_slot.push_back(kv.first);
                grp_off.push_back(static_cast<int32_t>(grp_toks.size()));
                grp_cnt.push_back(static_cast<int32_t>(tv.size()));
                for (int t : tv) grp_toks.push_back(t);
            }
            n_groups = static_cast<int>(grp_slot.size());
            p_gs = grp_slot.data();
            p_go = grp_off.data();
            p_gc = grp_cnt.data();
            p_gt = grp_toks.data();
        }

        // Precompute want_logits indices & unembed tile policy so single-tile unembed can fuse into the forward submit.
        int32_t want_one = 0;
        std::vector<int32_t> want_idx;
        const int32_t* p_want = &want_one;
        int n_want = 0;
        if (logits_out != nullptr) {
            if (B == 1) {
                if (batch.want_logits[0]) { want_one = 0; n_want = 1; }
            } else {
                want_idx.reserve(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) if (batch.want_logits[b]) want_idx.push_back(b);
                n_want = static_cast<int>(want_idx.size());
                p_want = want_idx.data();
            }
        }
        const int V = c_.vocab_unpadded;
        int tile_rows = V;
        if (ctx_.dev_props.vendorID == 0x1002u || ctx_.vram_total_bytes <= (6ULL << 30)) {
            tile_rows = 16384;
        }
        if (const char* te = std::getenv("STRATA_VK_UNEMBED_TILE"); te && std::atoi(te) > 0) {
            tile_rows = std::max(1024, std::atoi(te));
        }

        // Write batch metadata directly into persistently mapped host-coherent buffers (zero vkQueueSubmit).
        if (!ctx_.upload(b_tok_ids_, batch.token_ids.data(), B * 4, err) ||
            !ctx_.upload(b_img_idx_, batch.img_embed_idx.data(), B * 4, err) ||
            !ctx_.upload(b_slot_ids_, batch.slot_ids.data(), B * 4, err) ||
            !ctx_.upload(b_pos_, batch.pos.data(), B * 4, err) ||
            !ctx_.upload(b_grp_slot_, p_gs, n_groups * 4, err) ||
            !ctx_.upload(b_grp_off_, p_go, n_groups * 4, err) ||
            !ctx_.upload(b_grp_cnt_, p_gc, n_groups * 4, err) ||
            !ctx_.upload(b_grp_toks_, p_gt, B * 4, err)) return false;

        const bool trace = (std::getenv("STRATA_VK_TRACE") && std::getenv("STRATA_VK_TRACE")[0] == '1');
        const size_t fused_logits_b = static_cast<size_t>(n_want) * static_cast<size_t>(V) * 4u;
        const bool fuse_unembed = (logits_out != nullptr) && (n_want > 0) && (n_want <= logits_chunk_) &&
                                  (tile_rows >= V) && !trace && (fused_logits_b <= ctx_.staging.bytes);
        if (fuse_unembed) {
            if (!ctx_.upload(b_want_idx_, p_want, n_want * 4, err)) return false;
        }

        int max_img_idx = -1;
        for (int b = 0; b < B; ++b) max_img_idx = std::max(max_img_idx, batch.img_embed_idx[b]);

        // Reusable pre-recorded command buffer for full-VRAM B==1 decode:
        // All 1,788 dispatches, push constants, barriers, and buffer addresses are invariant across tokens;
        // only the persistently mapped host-coherent metadata buffers written above change per token.
        const bool can_reuse_decode = (B == 1) && all_layers_vram_ && fuse_unembed && (n_want == 1) &&
                                      (taps_out == nullptr) && (max_img_idx < 0) && !trace;
        if (can_reuse_decode && decode_cmd_valid_) {
            stat_selections_ += static_cast<uint64_t>(c_.n_visits) * static_cast<uint64_t>(c_.top_k);
            slot_seq_len_[batch.slot_ids[0]] = std::max(slot_seq_len_[batch.slot_ids[0]], batch.pos[0] + 1);
            if (!ctx_.submit_and_wait_cmd(ctx_.cmd_decode, decode_ts_spans_, decode_ts_next_, err)) return false;
            std::memcpy(logits_out, ctx_.staging.mapped, fused_logits_b);
            return true;
        }

        if (max_img_idx >= 0 && batch.img_embeds != nullptr) {
            const size_t need_b = static_cast<size_t>(max_img_idx + 1) * D * 4;
            if (b_img_emb_.bytes < need_b) {
                if (!ctx_.alloc_device(need_b, b_img_emb_, err)) return false;
            }
            if (!ctx_.upload(b_img_emb_, batch.img_embeds, need_b, err)) return false;
        }
        auto trace_flush = [&](const char* tag) -> bool {
            if (!trace) return true;
            const auto t0 = std::chrono::steady_clock::now();
            if (!ctx_.submit_and_wait(err)) {
                std::fprintf(stderr, "[vk-trace] FAIL at %s: %s\n", tag, err.c_str());
                return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[vk-trace] %-24s %.2f ms\n", tag, ms);
            return ctx_.begin_cmd(err);
        };

        // 1. Embeddings
        const bool record_decode_cmd = can_reuse_decode && !decode_cmd_valid_;
        struct DecodeCmdGuard {
            VkContext& c;
            bool active;
            ~DecodeCmdGuard() {
                if (active) {
                    c.cmd_recording = false;
                    c.cmd = c.cmd_scratch;
                }
            }
        } decode_guard{ctx_, record_decode_cmd};
        if (record_decode_cmd) {
            if (!ctx_.begin_reusable_cmd(ctx_.cmd_decode, err)) return false;
        } else {
            if (!ctx_.begin_cmd(err)) return false;
        }
        {
            const uint64_t img_bda = (max_img_idx >= 0 && batch.img_embeds != nullptr) ? b_img_emb_.bda : 0ul;
            PcEmbed pce{ref_embed_.bda, ref_embed_norm_.bda, b_tok_ids_.bda, b_img_idx_.bda, img_bda, b_cur_.bda,
                        ref_embed_.fmt, D, ref_embed_.rows, c_.rms_eps};
            ctx_.dispatch(pipes_.embed, static_cast<uint32_t>(B), 1, 1, &pce, sizeof(pce));
            ctx_.barrier();
        }
        if (!trace_flush("embed")) return false;

        int n_blocks = 0;
        int prelude_n_blocks = 0;
        int bank_off = 0;
        int bank_cnt = 0;
        int visit = 0;

        auto maybe_tap = [&](int vid, const VkBuf& src) -> bool {
            if (!taps_out) return true;
            for (int k = 0; k < 4 && k < static_cast<int>(model_->m.dspark.target_visits.size()); ++k) {
                if (model_->m.dspark.target_visits[k] == vid) {
                    if (!ctx_.submit_and_wait(err)) return false;
                    taps_out->taps[k].resize(static_cast<size_t>(B) * D);
                    if (!ctx_.download(taps_out->taps[k].data(), src, static_cast<size_t>(B) * D * 4, err)) return false;
                    if (!ctx_.begin_cmd(err)) return false;
                }
            }
            return true;
        };

        auto run_visit = [&](int ip, bool has_msgs) -> bool {
            if (!maybe_tap(visit, b_cur_)) return false;
            const auto& lr = layer_refs_[ip];
            const bool is_swa = c_.is_swa[ip] != 0;
            const int kv_slot = c_.visit_kv_slot[visit];
            const size_t bd_bytes = static_cast<size_t>(B) * D * 4;

            // residual = cur
            ctx_.copy_buf(b_cur_.buf, 0, b_res_.buf, 0, bd_bytes);
            ctx_.barrier();

            // k1: AttnRes depth mix -> in0, in1, in2
            if (ip > 0) {
                if (is_swa) {
                    PcAttnResMix pcm{b_blocks_.bda, b_cur_.bda, lr.attn_res_q_bda, b_in0_.bda, n_blocks, 0, block_stride, B * D, D, 1, D, c_.rms_eps};
                    ctx_.dispatch(pipes_.attn_res_mix, static_cast<uint32_t>(B), 1, 1, &pcm, sizeof(pcm));
                    ctx_.barrier();
                    ctx_.copy_buf(b_in0_.buf, 0, b_in1_.buf, 0, bd_bytes);
                    ctx_.copy_buf(b_in0_.buf, 0, b_in2_.buf, 0, bd_bytes);
                    ctx_.barrier();
                } else {
                    for (int qi = 0; qi < 3; ++qi) {
                        uint64_t dst = (qi == 0) ? b_in0_.bda : (qi == 1 ? b_in1_.bda : b_in2_.bda);
                        PcAttnResMix pcm{b_blocks_.bda, b_cur_.bda, lr.attn_res_q_bda + static_cast<uint64_t>(qi) * D * 4, dst,
                                         n_blocks, 0, block_stride, B * D, D, 1, D, c_.rms_eps};
                        ctx_.dispatch(pipes_.attn_res_mix, static_cast<uint32_t>(B), 1, 1, &pcm, sizeof(pcm));
                    }
                    ctx_.barrier();
                }
            } else {
                ctx_.copy_buf(b_cur_.buf, 0, b_in0_.buf, 0, bd_bytes);
                ctx_.copy_buf(b_cur_.buf, 0, b_in1_.buf, 0, bd_bytes);
                ctx_.copy_buf(b_cur_.buf, 0, b_in2_.buf, 0, bd_bytes);
                ctx_.barrier();
            }

            // Optional Rank-64 loop controllers for attn, k, v
            if (has_msgs) {
                uint64_t ins[3] = {b_in0_.bda, b_in1_.bda, b_in2_.bda};
                for (int j = 0; j < 3; ++j) {
                    cmd_loop_ctrl(ins[j], b_msgs_.bda + static_cast<uint64_t>(j) * B * D * 4, lr.ctrl[j], B);
                }
            }

            // Input RMSNorms
            if (is_swa) {
                cmd_rms(b_in0_.bda, lr.attn_norm_bda, b_in0_.bda, B, D);
                if (has_msgs) {
                    cmd_rms(b_in1_.bda, lr.attn_norm_bda, b_in1_.bda, B, D);
                    cmd_rms(b_in2_.bda, lr.attn_norm_bda, b_in2_.bda, B, D);
                    ctx_.barrier();
                } else {
                    ctx_.barrier();
                    ctx_.copy_buf(b_in0_.buf, 0, b_in1_.buf, 0, bd_bytes);
                    ctx_.copy_buf(b_in0_.buf, 0, b_in2_.buf, 0, bd_bytes);
                    ctx_.barrier();
                }
            } else {
                cmd_rms(b_in0_.bda, lr.q_in_norm_bda, b_in0_.bda, B, D);
                cmd_rms(b_in1_.bda, lr.k_in_norm_bda, b_in1_.bda, B, D);
                cmd_rms(b_in2_.bda, lr.v_in_norm_bda, b_in2_.bda, B, D);
                ctx_.barrier();
            }

            // Q, K, V, R, Sink, Gate projections
            cmd_linear(b_in0_.bda, lr.wq, b_q_.bda, B);
            cmd_linear(b_in1_.bda, lr.wk, b_k_raw_.bda, B);
            cmd_linear(b_in2_.bda, lr.wv, b_v_raw_.bda, B);
            cmd_linear(b_in0_.bda, lr.wr, b_r_raw_.bda, B);
            cmd_linear(b_in0_.bda, lr.w_sink, b_sinks_.bda, B);
            cmd_linear(b_in0_.bda, lr.w_gate_a, b_gate_a_.bda, B);
            if (!is_swa) {
                cmd_linear(b_in1_.bda, lr.w_k_dyn, b_k_dyn_.bda, B);
                cmd_linear(b_in2_.bda, lr.w_v_dyn, b_v_dyn_.bda, B);
            }
            ctx_.barrier();

            // Causal ShortConv4 on K & V
            {
                PcSconv4 pck{b_k_raw_.bda, static_sconv_k_bda_[ip], is_swa ? 0ul : b_k_dyn_.bda, sconv_k_.bda, b_k_conv_.bda,
                             b_grp_slot_.bda, b_grp_off_.bda, b_grp_cnt_.bda, b_grp_toks_.bda, kv_dim, is_swa ? 0 : c_.n_kv, c_.n_visits, visit};
                PcSconv4 pcv{b_v_raw_.bda, static_sconv_v_bda_[ip], is_swa ? 0ul : b_v_dyn_.bda, sconv_v_.bda, b_v_conv_.bda,
                             b_grp_slot_.bda, b_grp_off_.bda, b_grp_cnt_.bda, b_grp_toks_.bda, kv_dim, is_swa ? 0 : c_.n_kv, c_.n_visits, visit};
                ctx_.dispatch(pipes_.sconv4, static_cast<uint32_t>((kv_dim + 255) / 256), static_cast<uint32_t>(n_groups), 1, &pck, sizeof(pck));
                ctx_.dispatch(pipes_.sconv4, static_cast<uint32_t>((kv_dim + 255) / 256), static_cast<uint32_t>(n_groups), 1, &pcv, sizeof(pcv));
                ctx_.barrier();
            }

            // Q/R/K L2 clip + V RMSNorm + KV store + RelPos Sink GQA
            {
                const uint64_t k_bda = is_swa ? swa_k_[kv_slot].bda : glob_k_[kv_slot].bda;
                const uint64_t v_bda = is_swa ? swa_v_[kv_slot].bda : glob_v_[kv_slot].bda;
                const uint64_t ks_bda = kv_fp8_ ? (is_swa ? swa_ks_[kv_slot].bda : glob_ks_[kv_slot].bda) : 0ul;
                const uint64_t vs_bda = kv_fp8_ ? (is_swa ? swa_vs_[kv_slot].bda : glob_vs_[kv_slot].bda) : 0ul;
                const int kv_stride = is_swa ? swa_ring_ : max_ctx_;
                const int flags = (is_swa ? 1 : 0) | (kv_fp8_ ? 2 : 0) | (q_clip_per_head_[ip] ? 4 : 0) | (r_clip_per_head_[ip] ? 8 : 0);
                const int nhkv = (c_.n_head << 16) | c_.n_kv;

                PcQkvrKvStore pcqkv{b_q_.bda, b_r_raw_.bda, b_k_conv_.bda, b_v_conv_.bda,
                                    lr.q_l2_scale_bda, lr.r_l2_scale_bda,
                                    b_slot_ids_.bda, b_pos_.bda, k_bda, v_bda, ks_bda, vs_bda,
                                    flags, kv_stride, nhkv, c_.log_scale_alpha,
                                    static_cast<float>(c_.log_scale_floor), c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps};
                ctx_.dispatch(pipes_.qkvr_kv_store, static_cast<uint32_t>(B), 1, 1, &pcqkv, sizeof(pcqkv));
                ctx_.barrier();

                const bool use_split_gqa = (B == 1) && (c_.n_kv > 0) && (c_.n_head % c_.n_kv == 0) && ((c_.n_head / c_.n_kv) <= 4);
                if (use_split_gqa) {
                    const int sflags = (is_swa ? 1 : 0) | (kv_fp8_ ? 2 : 0) | (kGqaDecodeSplits << 8);
                    PcRelposGqa pcgqa{b_q_.bda, b_r_raw_.bda, lr.rel_proj_bda,
                                      b_sinks_.bda, 0ul, b_slot_ids_.bda, b_pos_.bda,
                                      k_bda, v_bda, ks_bda, vs_bda, b_gqa_part_.bda,
                                      sflags, kv_stride, (c_.swa_win << 16) | c_.rel_extent, nhkv};
                    ctx_.dispatch(pipes_.relpos_gqa_split, static_cast<uint32_t>(c_.n_kv), 1u, static_cast<uint32_t>(kGqaDecodeSplits), &pcgqa, sizeof(pcgqa));
                    ctx_.barrier();
                    PcRelposGqaReduce pcred{b_gqa_part_.bda, b_gate_a_.bda, b_attn_out_.bda, c_.n_head, kGqaDecodeSplits};
                    ctx_.dispatch(pipes_.relpos_gqa_reduce, static_cast<uint32_t>(c_.n_head), 1u, 1u, &pcred, sizeof(pcred));
                    ctx_.barrier();
                } else {
                    PcRelposGqa pcgqa{b_q_.bda, b_r_raw_.bda, lr.rel_proj_bda,
                                      b_sinks_.bda, b_gate_a_.bda, b_slot_ids_.bda, b_pos_.bda,
                                      k_bda, v_bda, ks_bda, vs_bda, b_attn_out_.bda,
                                      (is_swa ? 1 : 0) | (kv_fp8_ ? 2 : 0), kv_stride, (c_.swa_win << 16) | c_.rel_extent, nhkv};
                    ctx_.dispatch(pipes_.relpos_gqa, static_cast<uint32_t>(c_.n_head), static_cast<uint32_t>(B), 1, &pcgqa, sizeof(pcgqa));
                    ctx_.barrier();
                }
            }

            // O-proj + post-attention ShortConv4
            cmd_linear(b_attn_out_.bda, lr.wo, b_o_proj_.bda, B);
            ctx_.barrier();
            {
                PcSconv4 pca{b_o_proj_.bda, lr.attn_sconv_bda, 0ul, sconv_a_.bda, b_a_sconv_.bda,
                             b_grp_slot_.bda, b_grp_off_.bda, b_grp_cnt_.bda, b_grp_toks_.bda, D, 0, c_.n_visits, visit};
                ctx_.dispatch(pipes_.sconv4, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(n_groups), 1, &pca, sizeof(pca));
                ctx_.barrier();
            }

            // Attention-Residual block boundary rule
            if (ip % c_.block_size == 0) {
                ctx_.copy_buf(b_res_.buf, 0, b_blocks_.buf, static_cast<VkDeviceSize>(n_blocks) * block_stride * 4, bd_bytes);
                ++n_blocks;
                ctx_.copy_buf(b_a_sconv_.buf, 0, b_cur_.buf, 0, bd_bytes);
                ctx_.barrier();
            } else {
                cmd_add(b_res_.bda, b_a_sconv_.bda, b_cur_.bda, static_cast<uint32_t>(B * D));
                ctx_.barrier();
            }

            // MoE sublayer: residual = cur, AttnRes mix + optional mlp loop controller + mlp_norm
            ctx_.copy_buf(b_cur_.buf, 0, b_res_.buf, 0, bd_bytes);
            {
                PcAttnResMix pcm{b_blocks_.bda, b_cur_.bda, lr.mlp_res_q_bda, b_mlp_in_.bda, n_blocks, 0, block_stride, B * D, D, 1, D, c_.rms_eps};
                ctx_.dispatch(pipes_.attn_res_mix, static_cast<uint32_t>(B), 1, 1, &pcm, sizeof(pcm));
                ctx_.barrier();
            }
            if (has_msgs) {
                cmd_loop_ctrl(b_mlp_in_.bda, b_msgs_.bda + 3ul * B * D * 4, lr.ctrl[3], B);
            }
            cmd_rms(b_mlp_in_.bda, lr.mlp_norm_bda, b_mlp_in_.bda, B, D);
            ctx_.barrier();

            // Router logits + Top-8 selection
            cmd_linear(b_mlp_in_.bda, lr.w_router, b_r_logits_.bda, B);
            ctx_.barrier();
            {
                PcRouterTopk8 pcr{b_r_logits_.bda, lr.router_bias_bda, b_topk_idx_.bda, b_topk_w_.bda,
                                  c_.n_experts, c_.top_k, c_.route_scale};
                ctx_.dispatch(pipes_.router_topk8, static_cast<uint32_t>(B), 1, 1, &pcr, sizeof(pcr));
                ctx_.barrier();
            }

            // MoE dispatch:
            //   1) Full-VRAM layer: 100% GPU, zero host sync.
            //   2) Zero-VRAM layer: single-sync host-coherent readback + row-split CPU eval + direct BDA reduce.
            //   3) Hybrid VRAM+RAM layer: GPU moe_plan partitions VRAM vs cold pairs and conditionally copies ONLY
            //      cold tokens' mlp_in to host-coherent RAM (zero PCIe readback when n_cold == 0); on cold hits,
            //      GPU VRAM experts overlap asynchronously with row-split OpenMP CPU cold evaluation.
            const int n_pairs = B * c_.top_k;
            stat_selections_ += static_cast<uint64_t>(n_pairs);
            uint64_t reduce_yp_bda = b_y_pairs_.bda;

            auto eval_cold_cpu = [&](const uint32_t* cold_tuples, int n_cold,
                                     const float* h_xin, float* h_yp) {
                if (n_cold <= 0) return;
                // Each tuple in cold_tuples is 3 x u32: {pid, expert_id, float_bits(weight)}
                int e_head[128];
                std::fill(e_head, e_head + c_.n_experts, -1);
                std::vector<int> p_next(static_cast<size_t>(n_cold), -1);
                int cold_es[128];
                int cold_cnt[128];
                int n_ce = 0;
                for (int i = n_cold - 1; i >= 0; --i) {
                    const int e = static_cast<int>(cold_tuples[i * 3 + 1]);
                    if (e_head[e] < 0) {
                        cold_es[n_ce] = e;
                        cold_cnt[n_ce] = 0;
                        ++n_ce;
                    }
                    p_next[i] = e_head[e];
                    e_head[e] = i;
                }
                const auto& dir = model_->expert_directory();
                bool all_m1_split = (n_ce <= 16);
                for (int ci = 0; ci < n_ce; ++ci) {
                    const int e = cold_es[ci];
                    int cnt = 0;
                    for (int it = e_head[e]; it >= 0; it = p_next[it]) ++cnt;
                    cold_cnt[ci] = cnt;
                    if (cnt != 1) { all_m1_split = false; continue; }
                    const int di = model_->dir_index_of[ip * c_.n_experts + e];
                    if (di < 0 || expert_ram_bodies_[di].empty()) { all_m1_split = false; continue; }
                    const auto& ent = dir[di];
                    if (!expert_m1_splittable(static_cast<SkCode>(ent.gu_code_id),
                                              static_cast<SkCode>(ent.dn_code_id),
                                              expert_ram_bodies_[di].data(), D, c_.inter)) {
                        all_m1_split = false;
                    }
                }

                auto load_w = [](uint32_t bits) -> float {
                    float v = 0.0f;
                    std::memcpy(&v, &bits, 4);
                    return v;
                };

                if (all_m1_split) {
                    // Row-split m=1 path: splits each cold expert across all CPU cores (bit-identical to eval_inkling2_expert)
                    const size_t gu_rows = static_cast<size_t>(2 * c_.inter);
                    const size_t dn_rows = static_cast<size_t>(D);
                    const size_t tile = 64;
                    const int n_gu_tiles = static_cast<int>((gu_rows + tile - 1) / tile);
                    const int n_dn_tiles = static_cast<int>((dn_rows + tile - 1) / tile);
                    cold_gu_buf_.resize(static_cast<size_t>(n_ce) * gu_rows);
                    cold_act_buf_.resize(static_cast<size_t>(n_ce) * static_cast<size_t>(c_.inter));

                    int pids[16];
                    float pws[16];
                    int dir_idxs[16];
                    for (int ci = 0; ci < n_ce; ++ci) {
                        const int idx = e_head[cold_es[ci]];
                        pids[ci] = static_cast<int>(cold_tuples[idx * 3 + 0]);
                        pws[ci] = load_w(cold_tuples[idx * 3 + 2]);
                        dir_idxs[ci] = model_->dir_index_of[ip * c_.n_experts + cold_es[ci]];
                    }

                    #pragma omp parallel for schedule(dynamic)
                    for (int job = 0; job < n_ce * n_gu_tiles; ++job) {
                        const int ci = job / n_gu_tiles;
                        const int ti = job % n_gu_tiles;
                        const size_t r0 = static_cast<size_t>(ti) * tile;
                        const size_t r1 = std::min(r0 + tile, gu_rows);
                        const int di = dir_idxs[ci];
                        const auto& ent = dir[di];
                        const int tok = pids[ci] / c_.top_k;
                        expert_m1_gu_rows(expert_ram_bodies_[di].data(), static_cast<SkCode>(ent.gu_code_id),
                                          h_xin + static_cast<size_t>(tok) * D, D, c_.inter,
                                          r0, r1, cold_gu_buf_.data() + static_cast<size_t>(ci) * gu_rows);
                    }
                    #pragma omp parallel for schedule(static)
                    for (int ci = 0; ci < n_ce; ++ci) {
                        expert_m1_act(cold_gu_buf_.data() + static_cast<size_t>(ci) * gu_rows, 0, c_.inter,
                                      cold_act_buf_.data() + static_cast<size_t>(ci) * static_cast<size_t>(c_.inter));
                    }
                    #pragma omp parallel for schedule(dynamic)
                    for (int job = 0; job < n_ce * n_dn_tiles; ++job) {
                        const int ci = job / n_dn_tiles;
                        const int ti = job % n_dn_tiles;
                        const size_t r0 = static_cast<size_t>(ti) * tile;
                        const size_t r1 = std::min(r0 + tile, dn_rows);
                        const int di = dir_idxs[ci];
                        const auto& ent = dir[di];
                        const int pid = pids[ci];
                        float* dst = h_yp + static_cast<size_t>(pid) * D;
                        expert_m1_dn_rows(expert_ram_bodies_[di].data(), static_cast<SkCode>(ent.dn_code_id),
                                          ent.dn_offset,
                                          cold_act_buf_.data() + static_cast<size_t>(ci) * static_cast<size_t>(c_.inter),
                                          D, c_.inter, r0, r1, dst);
                        const float rw = pws[ci];
                        for (size_t d = r0; d < r1; ++d) dst[d] *= rw;
                    }
                } else {
                    // Batched multi-token / many-expert path: parallelize across active cold experts
                    #pragma omp parallel for schedule(dynamic)
                    for (int ci = 0; ci < n_ce; ++ci) {
                        const int e = cold_es[ci];
                        const int di = model_->dir_index_of[ip * c_.n_experts + e];
                        const size_t m = static_cast<size_t>(cold_cnt[ci]);
                        std::vector<int> pids;
                        std::vector<float> pws;
                        pids.reserve(m);
                        pws.reserve(m);
                        for (int it = e_head[e]; it >= 0; it = p_next[it]) {
                            pids.push_back(static_cast<int>(cold_tuples[it * 3 + 0]));
                            pws.push_back(load_w(cold_tuples[it * 3 + 2]));
                        }
                        if (di < 0 || expert_ram_bodies_[di].empty()) {
                            for (size_t t = 0; t < m; ++t) {
                                std::memset(h_yp + static_cast<size_t>(pids[t]) * D, 0, static_cast<size_t>(D) * 4u);
                            }
                            continue;
                        }
                        const auto& ent = dir[di];
                        std::vector<float> xe(m * D), ye(m * D, 0.0f);
                        for (size_t t = 0; t < m; ++t) {
                            const int tok = pids[t] / c_.top_k;
                            std::memcpy(xe.data() + t * D, h_xin + static_cast<size_t>(tok) * D, static_cast<size_t>(D) * 4u);
                        }
                        eval_inkling2_expert_batch(expert_ram_bodies_[di].data(),
                                                   static_cast<SkCode>(ent.gu_code_id),
                                                   static_cast<SkCode>(ent.dn_code_id),
                                                   ent.dn_offset, xe.data(), m, D, c_.inter, ye.data());
                        for (size_t t = 0; t < m; ++t) {
                            const float rw = pws[t];
                            const float* src = ye.data() + t * D;
                            float* dst = h_yp + static_cast<size_t>(pids[t]) * D;
                            for (int d = 0; d < D; ++d) dst[d] = src[d] * rw;
                        }
                    }
                }
            };

            if (layer_all_vram_[ip]) {
                // Path 1: 100% VRAM-resident layer — zero GPU-to-CPU synchronization and zero PCIe traffic!
                PcMoePlan pcp{b_topk_idx_.bda, b_topk_w_.bda, 0ul, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                              b_pair_list_.bda, 0ul, b_meta_.bda, 0ul, 0ul, n_pairs, c_.n_experts, c_.top_k, D};
                ctx_.dispatch(pipes_.moe_plan, 1, 1, 1, &pcp, sizeof(pcp));
                ctx_.barrier();
                const uint32_t max_u = static_cast<uint32_t>(std::min(n_pairs, c_.n_experts));
                PcMoeGuSitu pcgu{layer_experts_buf_[ip].bda, b_mlp_in_.bda, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                                 b_pair_list_.bda, b_meta_.bda, b_h_act_.bda, D, c_.inter, c_.top_k};
                ctx_.dispatch(B == 1 ? pipes_.moe_gu_situ_b1 : pipes_.moe_gu_situ, static_cast<uint32_t>((c_.inter + 3) / 4), max_u, 1, &pcgu, sizeof(pcgu));
                ctx_.barrier();
                PcMoeDn pcdn{layer_experts_buf_[ip].bda, b_topk_w_.bda, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                             b_pair_list_.bda, b_meta_.bda, b_h_act_.bda, b_y_pairs_.bda, D, c_.inter};
                ctx_.dispatch(B == 1 ? pipes_.moe_dn_b1 : pipes_.moe_dn, static_cast<uint32_t>((D / 2 + 3) / 4), max_u, 1, &pcdn, sizeof(pcdn));
                ctx_.barrier();
            } else {
                // Path 2 & 3: All-RAM or Hybrid VRAM + RAM layer
                // GPU moe_plan partitions VRAM vs cold pairs into device-local VRAM plan + host-coherent cold_buf
                // and copies ONLY cold tokens' mlp_in to host RAM (zero PCIe readback when n_cold == 0!).
                PcMoePlan pcp{b_topk_idx_.bda, b_topk_w_.bda, layer_experts_buf_[ip].bda, b_uexp_.bda, b_uoff_.bda,
                              b_ucnt_.bda, b_pair_list_.bda, b_cold_pairs_.bda, b_meta_.bda, b_mlp_in_.bda,
                              b_mlp_in_host_.bda, n_pairs, c_.n_experts, c_.top_k, D};
                ctx_.dispatch(pipes_.moe_plan, 1, 1, 1, &pcp, sizeof(pcp));
                ctx_.barrier_host_read();
                if (!ctx_.submit_and_wait(err)) return false;

                const uint32_t* h_cbuf = static_cast<const uint32_t*>(b_cold_pairs_.mapped);
                const uint32_t n_vram_u = h_cbuf[0];
                const uint32_t n_cold = h_cbuf[1];
                const uint32_t* h_cold_tuples = h_cbuf + 4;

                if (n_cold == 0u) {
                    // Fast path: all active experts are VRAM-resident!
                    // Zero mlp_in PCIe readback, zero plan uploads, zero CPU work, zero y_pairs uploads!
                    if (!ctx_.begin_cmd(err)) return false;
                    if (n_vram_u > 0u) {
                        PcMoeGuSitu pcgu{layer_experts_buf_[ip].bda, b_mlp_in_.bda, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                                         b_pair_list_.bda, b_meta_.bda, b_h_act_.bda, D, c_.inter, c_.top_k};
                        ctx_.dispatch(B == 1 ? pipes_.moe_gu_situ_b1 : pipes_.moe_gu_situ, static_cast<uint32_t>((c_.inter + 3) / 4), n_vram_u, 1, &pcgu, sizeof(pcgu));
                        ctx_.barrier();
                        PcMoeDn pcdn{layer_experts_buf_[ip].bda, b_topk_w_.bda, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                                     b_pair_list_.bda, b_meta_.bda, b_h_act_.bda, b_y_pairs_.bda, D, c_.inter};
                        ctx_.dispatch(B == 1 ? pipes_.moe_dn_b1 : pipes_.moe_dn, static_cast<uint32_t>((D / 2 + 3) / 4), n_vram_u, 1, &pcdn, sizeof(pcdn));
                        ctx_.barrier();
                    }
                } else {
                    // Cold-hit path: 3-way async overlap across Primary GPU (Tier 1) + Peer GPU (Tier 2) + CPU (Tier 3)!
                    const float* h_xin = static_cast<const float*>(b_mlp_in_host_.mapped);
                    float* h_cold_y = static_cast<float*>(b_cold_y_host_.mapped);

                    const uint32_t* cpu_ptr = h_cold_tuples;
                    uint32_t n_cpu = n_cold;
                    uint32_t n_peer = 0;

                    if (peer_ready_ && layer_has_peer_[ip]) {
                        peer_tuples_tmp_.clear();
                        cpu_tuples_tmp_.clear();
                        const uint8_t* p_res = peer_expert_resident_.data() + static_cast<size_t>(ip) * c_.n_experts;
                        for (uint32_t i = 0; i < n_cold; ++i) {
                            const uint32_t pid = h_cold_tuples[i * 3 + 0];
                            const uint32_t e = h_cold_tuples[i * 3 + 1];
                            const uint32_t wb = h_cold_tuples[i * 3 + 2];
                            if (p_res[e]) {
                                peer_tuples_tmp_.push_back(pid);
                                peer_tuples_tmp_.push_back(e);
                                peer_tuples_tmp_.push_back(wb);
                            } else {
                                cpu_tuples_tmp_.push_back(pid);
                                cpu_tuples_tmp_.push_back(e);
                                cpu_tuples_tmp_.push_back(wb);
                            }
                        }
                        n_peer = static_cast<uint32_t>(peer_tuples_tmp_.size() / 3u);
                        n_cpu = static_cast<uint32_t>(cpu_tuples_tmp_.size() / 3u);
                        cpu_ptr = cpu_tuples_tmp_.data();
                    }

                    stat_misses_ += static_cast<uint64_t>(n_cpu);

                    // 1) Launch Primary GPU async for VRAM-resident experts
                    bool gpu_inflight = false;
                    if (n_vram_u > 0u) {
                        if (!ctx_.begin_cmd(err)) return false;
                        PcMoeGuSitu pcgu{layer_experts_buf_[ip].bda, b_mlp_in_.bda, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                                         b_pair_list_.bda, b_meta_.bda, b_h_act_.bda, D, c_.inter, c_.top_k};
                        ctx_.dispatch(B == 1 ? pipes_.moe_gu_situ_b1 : pipes_.moe_gu_situ, static_cast<uint32_t>((c_.inter + 3) / 4), n_vram_u, 1, &pcgu, sizeof(pcgu));
                        ctx_.barrier();
                        PcMoeDn pcdn{layer_experts_buf_[ip].bda, b_topk_w_.bda, b_uexp_.bda, b_uoff_.bda, b_ucnt_.bda,
                                     b_pair_list_.bda, b_meta_.bda, b_h_act_.bda, b_y_pairs_.bda, D, c_.inter};
                        ctx_.dispatch(B == 1 ? pipes_.moe_dn_b1 : pipes_.moe_dn, static_cast<uint32_t>((D / 2 + 3) / 4), n_vram_u, 1, &pcdn, sizeof(pcdn));
                        if (!ctx_.submit_async(err)) return false;
                        gpu_inflight = true;
                    }

                    // 2) Launch Peer GPU async for Peer-VRAM-resident experts (concurrent with Primary GPU & CPU!)
                    bool peer_inflight = false;
                    peer_lpid_map_.clear();
                    if (n_peer > 0u) {
                        // Compact active tokens [0..n_ptoks-1] and assign compact lpid = ltk * top_k + slot_k
                        peer_tok_remap_.assign(static_cast<size_t>(B), -1);
                        peer_tok_kcnt_.clear();
                        int n_ptoks = 0;
                        float* h_peer_xin = static_cast<float*>(peer_mlp_in_host_.mapped);
                        float* h_peer_w = static_cast<float*>(peer_topk_w_.mapped);

                        int e_head[128];
                        std::fill(e_head, e_head + c_.n_experts, -1);
                        peer_pnext_.assign(n_peer, -1);
                        peer_lpids_.resize(n_peer);
                        peer_lpid_map_.reserve(n_peer);

                        int p_es[128];
                        int n_pu = 0;
                        for (int i = 0; i < static_cast<int>(n_peer); ++i) {
                            const int orig_pid = static_cast<int>(peer_tuples_tmp_[i * 3 + 0]);
                            const int e = static_cast<int>(peer_tuples_tmp_[i * 3 + 1]);
                            const uint32_t wb = peer_tuples_tmp_[i * 3 + 2];
                            const int orig_tk = orig_pid / c_.top_k;
                            int ltk = peer_tok_remap_[orig_tk];
                            if (ltk < 0) {
                                ltk = n_ptoks++;
                                peer_tok_remap_[orig_tk] = ltk;
                                peer_tok_kcnt_.push_back(0);
                                std::memcpy(h_peer_xin + static_cast<size_t>(ltk) * D,
                                            h_xin + static_cast<size_t>(orig_tk) * D,
                                            static_cast<size_t>(D) * 4u);
                            }
                            const int lpid = ltk * c_.top_k + peer_tok_kcnt_[ltk]++;
                            peer_lpids_[i] = lpid;
                            peer_lpid_map_.push_back({lpid, orig_pid});
                            std::memcpy(h_peer_w + lpid, &wb, 4u);
                            if (e_head[e] < 0) p_es[n_pu++] = e;
                            peer_pnext_[i] = e_head[e];
                            e_head[e] = i;
                        }

                        int32_t* h_uexp = static_cast<int32_t*>(peer_uexp_.mapped);
                        int32_t* h_uoff = static_cast<int32_t*>(peer_uoff_.mapped);
                        int32_t* h_ucnt = static_cast<int32_t*>(peer_ucnt_.mapped);
                        int32_t* h_plist = static_cast<int32_t*>(peer_pair_list_.mapped);
                        uint32_t* h_meta = static_cast<uint32_t*>(peer_meta_.mapped);

                        int cur_off = 0;
                        int max_cnt = 0;
                        for (int ui = 0; ui < n_pu; ++ui) {
                            const int e = p_es[ui];
                            h_uexp[ui] = e;
                            h_uoff[ui] = cur_off;
                            int cnt = 0;
                            for (int it = e_head[e]; it >= 0; it = peer_pnext_[it]) {
                                h_plist[cur_off++] = peer_lpids_[it];
                                ++cnt;
                            }
                            h_ucnt[ui] = cnt;
                            if (cnt > max_cnt) max_cnt = cnt;
                        }
                        h_meta[0] = static_cast<uint32_t>(n_pu);
                        h_meta[1] = 0u;
                        h_meta[2] = 0u;
                        h_meta[3] = 0u;

                        const bool peer_use_b1 = (B == 1 || max_cnt <= 1);
                        const VkDeviceSize row_b = static_cast<VkDeviceSize>(D) * 4u;
                        if (!peer_ctx_.begin_cmd(err)) return false;
                        peer_ctx_.copy_buf(peer_mlp_in_host_.buf, 0, peer_mlp_in_dev_.buf, 0,
                                           static_cast<VkDeviceSize>(n_ptoks) * row_b);
                        peer_ctx_.barrier();
                        PcMoeGuSitu pcgu{peer_layer_experts_buf_[ip].bda, peer_mlp_in_dev_.bda, peer_uexp_.bda,
                                         peer_uoff_.bda, peer_ucnt_.bda, peer_pair_list_.bda, peer_meta_.bda,
                                         peer_h_act_.bda, D, c_.inter, c_.top_k};
                        peer_ctx_.dispatch(peer_use_b1 ? peer_pipes_.moe_gu_situ_b1 : peer_pipes_.moe_gu_situ,
                                           static_cast<uint32_t>((c_.inter + 3) / 4), static_cast<uint32_t>(n_pu), 1,
                                           &pcgu, sizeof(pcgu));
                        peer_ctx_.barrier();
                        PcMoeDn pcdn{peer_layer_experts_buf_[ip].bda, peer_topk_w_.bda, peer_uexp_.bda,
                                     peer_uoff_.bda, peer_ucnt_.bda, peer_pair_list_.bda, peer_meta_.bda,
                                     peer_h_act_.bda, peer_y_pairs_dev_.bda, D, c_.inter};
                        peer_ctx_.dispatch(peer_use_b1 ? peer_pipes_.moe_dn_b1 : peer_pipes_.moe_dn,
                                           static_cast<uint32_t>((D / 2 + 3) / 4), static_cast<uint32_t>(n_pu), 1,
                                           &pcdn, sizeof(pcdn));
                        peer_ctx_.barrier();
                        for (int ltk = 0; ltk < n_ptoks; ++ltk) {
                            const VkDeviceSize off = static_cast<VkDeviceSize>(ltk * c_.top_k) * row_b;
                            const VkDeviceSize len = static_cast<VkDeviceSize>(peer_tok_kcnt_[ltk]) * row_b;
                            peer_ctx_.copy_buf(peer_y_pairs_dev_.buf, off, peer_y_pairs_host_.buf, off, len);
                        }
                        peer_ctx_.barrier_host_read();
                        if (!peer_ctx_.submit_async(err)) return false;
                        peer_inflight = true;
                    }

                    // 3) Evaluate remaining CPU-RAM experts while Primary GPU & Peer GPU compute in parallel!
                    if (n_cpu > 0u) {
                        eval_cold_cpu(cpu_ptr, static_cast<int>(n_cpu), h_xin, h_cold_y);
                    }

                    if (peer_inflight) {
                        if (!peer_ctx_.wait_fence(err)) return false;
                        const float* h_peer_y = static_cast<const float*>(peer_y_pairs_host_.mapped);
                        for (const auto& pr : peer_lpid_map_) {
                            std::memcpy(h_cold_y + static_cast<size_t>(pr.second) * D,
                                        h_peer_y + static_cast<size_t>(pr.first) * D,
                                        static_cast<size_t>(D) * 4u);
                        }
                    }

                    if (gpu_inflight && !ctx_.wait_fence(err)) return false;

                    if (!ctx_.begin_cmd(err)) return false;
                    if (n_vram_u == 0u) {
                        // Every pair was Peer/CPU -> moe_reduce8 reads directly from b_cold_y_host_!
                        reduce_yp_bda = b_cold_y_host_.bda;
                    } else {
                        const VkDeviceSize row_b = static_cast<VkDeviceSize>(D) * 4u;
                        for (uint32_t i = 0; i < n_cold; ++i) {
                            const int pid = static_cast<int>(h_cold_tuples[i * 3 + 0]);
                            const VkDeviceSize off = static_cast<VkDeviceSize>(pid) * row_b;
                            ctx_.copy_buf(b_cold_y_host_.buf, off, b_y_pairs_.buf, off, row_b);
                        }
                        ctx_.barrier();
                    }
                }
            }

            // Reduce top_k y_pairs -> moe_out
            {
                PcMoeReduce8 pcred{reduce_yp_bda, b_moe_out_.bda, D, c_.top_k};
                ctx_.dispatch(pipes_.moe_reduce8, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(B), 1, &pcred, sizeof(pcred));
                ctx_.barrier();
            }

            // Post-MLP ShortConv4 + residual add
            {
                PcSconv4 pcm{b_moe_out_.bda, lr.mlp_sconv_bda, 0ul, sconv_m_.bda, b_m_sconv_.bda,
                             b_grp_slot_.bda, b_grp_off_.bda, b_grp_cnt_.bda, b_grp_toks_.bda, D, 0, c_.n_visits, visit};
                ctx_.dispatch(pipes_.sconv4, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(n_groups), 1, &pcm, sizeof(pcm));
                ctx_.barrier();
            }
            cmd_add(b_res_.bda, b_m_sconv_.bda, b_cur_.bda, static_cast<uint32_t>(B * D));
            ctx_.barrier();
            if (trace && (visit == 0 || visit == 3 || visit == 6 || visit == 18 || visit == 47)) {
                char tbuf[32];
                std::snprintf(tbuf, sizeof(tbuf), "visit_%d_ip%d", visit, ip);
                if (!trace_flush(tbuf)) return false;
            }
            ++visit;
            return true;
        };

        // Prelude: physical layers 0..core_start-1
        for (int ip = 0; ip < c_.core_start; ++ip) {
            if (!run_visit(ip, false)) return false;
        }

        // Looped Core: physical layers core_start..core_end-1 x num_passes
        ctx_.copy_buf(b_cur_.buf, 0, b_prelude_.buf, 0, static_cast<VkDeviceSize>(B) * D * 4);
        prelude_n_blocks = n_blocks;
        ctx_.barrier();

        for (int p_idx = 0; p_idx < c_.num_passes; ++p_idx) {
            if (p_idx > 0) {
                bank_off = bank_off_;
                bank_cnt = std::max(0, n_blocks - (prelude_n_blocks + 1));
                for (int k = 0; k < bank_cnt; ++k) {
                    ctx_.copy_buf(b_blocks_.buf, static_cast<VkDeviceSize>(prelude_n_blocks + 1 + k) * block_stride * 4,
                                  b_blocks_.buf, static_cast<VkDeviceSize>(bank_off + k) * block_stride * 4,
                                  static_cast<VkDeviceSize>(B) * D * 4);
                }
                ctx_.copy_buf(b_cur_.buf, 0, b_bank_out_.buf, 0, static_cast<VkDeviceSize>(B) * D * 4);
                ctx_.copy_buf(b_prelude_.buf, 0, b_cur_.buf, 0, static_cast<VkDeviceSize>(B) * D * 4);
                n_blocks = prelude_n_blocks;
                ctx_.barrier();
            }
            for (int ip = c_.core_start; ip < c_.core_end; ++ip) {
                if (p_idx > 0) {
                    PcAttnResMix pcm{b_blocks_.bda, b_bank_out_.bda, msg_queries_bda_[ip], b_msgs_.bda,
                                     bank_cnt, bank_off, block_stride, B * D, D, 4, D, c_.rms_eps};
                    ctx_.dispatch(pipes_.attn_res_mix, static_cast<uint32_t>(B), 1, 1, &pcm, sizeof(pcm));
                    ctx_.barrier();
                }
                if (!run_visit(ip, p_idx > 0)) return false;
            }
        }

        // Coda: physical layers core_end..n_phys-1
        for (int ip = c_.core_end; ip < c_.n_phys; ++ip) {
            if (!run_visit(ip, false)) return false;
        }

        // 3. Output AttnRes mix + output_norm
        {
            PcAttnResMix pcm{b_blocks_.bda, b_cur_.bda, ref_out_query_.bda, b_h_norm_.bda, n_blocks, 0, block_stride, B * D, D, 1, D, c_.rms_eps};
            ctx_.dispatch(pipes_.attn_res_mix, static_cast<uint32_t>(B), 1, 1, &pcm, sizeof(pcm));
            ctx_.barrier();
            cmd_rms(b_h_norm_.bda, ref_out_norm_.bda, b_h_norm_.bda, B, D);
            ctx_.barrier();
        }
        if (!maybe_tap(c_.n_visits, b_h_norm_)) return false;

        for (int b = 0; b < B; ++b) {
            slot_seq_len_[batch.slot_ids[b]] = std::max(slot_seq_len_[batch.slot_ids[b]], batch.pos[b] + 1);
        }

        // 4. Unembed + softcap + logits readback
        if (fuse_unembed) {
            // Single-submit fused path: chain unembed + softcap + staging copy onto the forward command buffer.
            cmd_linear(b_h_norm_.bda, ref_unembed_, b_logits_.bda, n_want, V, b_want_idx_.bda, 0, V);
            ctx_.barrier();
            PcSoftcap pcs{b_logits_.bda, static_cast<uint32_t>(n_want * V), c_.logit_softcap, 1.0f / c_.logit_softcap};
            ctx_.dispatch(pipes_.softcap, static_cast<uint32_t>((n_want * V + 255) / 256), 1, 1, &pcs, sizeof(pcs));
            ctx_.barrier();
            ctx_.copy_buf(b_logits_.buf, 0, ctx_.staging.buf, 0, fused_logits_b);
            ctx_.barrier_host_read();
            if (record_decode_cmd) {
                if (!ctx_.end_reusable_cmd(decode_ts_spans_, decode_ts_next_, err)) return false;
                decode_guard.active = false;
                decode_cmd_valid_ = true;
                if (!ctx_.submit_and_wait_cmd(ctx_.cmd_decode, decode_ts_spans_, decode_ts_next_, err)) return false;
            } else {
                if (!ctx_.submit_and_wait(err)) return false;
            }
            std::memcpy(logits_out, ctx_.staging.mapped, fused_logits_b);
            return true;
        }

        // Finish forward pass command buffer before tiled/multi-chunk unembed or return
        if (trace) {
            if (!trace_flush("output_norm")) return false;
        }
        if (!ctx_.submit_and_wait(err)) return false;

        if (logits_out != nullptr && n_want > 0) {
            const int max_w = logits_chunk_;
            for (int w0 = 0; w0 < n_want; w0 += max_w) {
                const int nw = std::min(max_w, n_want - w0);
                // Scale row tile inversely with row-batch groups ((nw+3)/4) so multi-row unembed
                // (e.g. --kld-eval) also stays safely below Polaris's ~2s compute ring watchdog.
                const int eff_tile = (tile_rows < V)
                    ? std::max(1024, tile_rows / std::max(1, (nw + 3) / 4))
                    : V;
                // Safe: previous w0 iteration completed submit_and_wait before rewriting b_want_idx_.
                if (!ctx_.upload(b_want_idx_, p_want + w0, nw * 4, err)) return false;
                const size_t copy_b = static_cast<size_t>(nw) * static_cast<size_t>(V) * 4u;
                const bool inline_copy = (copy_b <= ctx_.staging.bytes);
                const auto tu0 = std::chrono::steady_clock::now();
                for (int r0 = 0; r0 < V; r0 += eff_tile) {
                    const int rn = std::min(eff_tile, V - r0);
                    if (!ctx_.begin_cmd(err)) return false;
                    if (trace && r0 == 0) {
                        std::fprintf(stderr, "[vk-trace] launching unembed nw=%d V=%d tile=%d fmt=%d...\n",
                                     nw, V, eff_tile, ref_unembed_.fmt);
                    }
                    cmd_linear(b_h_norm_.bda, ref_unembed_, b_logits_.bda, nw, rn, b_want_idx_.bda, r0, V);
                    if (r0 + rn >= V) {
                        ctx_.barrier();
                        PcSoftcap pcs{b_logits_.bda, static_cast<uint32_t>(nw * V), c_.logit_softcap, 1.0f / c_.logit_softcap};
                        ctx_.dispatch(pipes_.softcap, static_cast<uint32_t>((nw * V + 255) / 256), 1, 1, &pcs, sizeof(pcs));
                        if (inline_copy) {
                            ctx_.barrier();
                            ctx_.copy_buf(b_logits_.buf, 0, ctx_.staging.buf, 0, copy_b);
                            ctx_.barrier_host_read();
                        }
                    }
                    if (!ctx_.submit_and_wait(err)) {
                        if (trace) std::fprintf(stderr, "[vk-trace] FAIL at unembed r0=%d: %s\n", r0, err.c_str());
                        return false;
                    }
                }
                if (trace) {
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu0).count();
                    std::fprintf(stderr, "[vk-trace] %-24s %.2f ms\n", "unembed+softcap", ms);
                }
                if (inline_copy) {
                    std::memcpy(logits_out + static_cast<size_t>(w0) * V, ctx_.staging.mapped, copy_b);
                } else {
                    if (!ctx_.download(logits_out + static_cast<size_t>(w0) * V, b_logits_, copy_b, err))
                        return false;
                }
            }
        }
        return true;
    }

    int init_gpu_index_ = 0;
    int peer_gpu_index_ = -1;
    bool want_multi_gpu_ = false;
    bool vk_ready_ = false;
    bool peer_ready_ = false;
    VkContext ctx_;
    InkVkPipelines pipes_;
    VkContext peer_ctx_;
    InkVkPeerPipelines peer_pipes_;

    const InkModelFile* model_ = nullptr;
    BackendOpts opts_;
    InkCfg c_;
    KvDtype kv_dtype_ = KvDtype::FP16;
    bool kv_fp8_ = false;
    int max_slots_ = 1;
    int max_ctx_ = 8192;
    int max_batch_ = 512;
    int logits_chunk_ = 16;
    int swa_ring_ = 1024;
    int bank_off_ = 8;
    int max_blocks_ = 16;

    DeviceSlabPool trunk_pool_;
    DeviceSlabPool expert_pool_;
    DeviceSlabPool host_expert_pool_;
    DeviceSlabPool peer_expert_pool_;
    std::unordered_map<std::string, VkTensorRef> trunk_;
    VkTensorRef ref_embed_{}, ref_embed_norm_{}, ref_out_query_{}, ref_out_norm_{}, ref_unembed_{};
    std::vector<LayerRefs> layer_refs_;
    std::vector<uint64_t> msg_queries_bda_;
    std::vector<uint64_t> static_sconv_k_bda_;
    std::vector<uint64_t> static_sconv_v_bda_;
    std::vector<bool> q_clip_per_head_;
    std::vector<bool> r_clip_per_head_;

    std::vector<InkVkExpertDev> expert_vram_descs_;
    std::vector<VkBuf> layer_experts_buf_;
    std::vector<bool> layer_all_vram_;
    std::vector<bool> layer_has_peer_;
    bool all_layers_vram_ = false;
    bool decode_cmd_valid_ = false;
    std::vector<VkContext::TsSpan> decode_ts_spans_;
    uint32_t decode_ts_next_ = 0;
    std::vector<int> layer_n_vram_;
    std::vector<InkVkExpertDev> peer_expert_descs_;
    std::vector<uint8_t> peer_expert_resident_;
    std::vector<VkBuf> peer_layer_experts_buf_;
    size_t peer_experts_loaded_ = 0;
    std::vector<uint32_t> peer_tuples_tmp_;
    std::vector<uint32_t> cpu_tuples_tmp_;
    std::vector<int> peer_tok_remap_;
    std::vector<int> peer_tok_kcnt_;
    std::vector<int> peer_pnext_;
    std::vector<int> peer_lpids_;
    std::vector<std::pair<int, int>> peer_lpid_map_;
    std::vector<std::vector<uint8_t>> expert_ram_bodies_;
    std::vector<float> cold_gu_buf_;
    std::vector<float> cold_act_buf_;
    size_t vram_experts_loaded_ = 0;
    size_t host_bda_experts_loaded_ = 0;
    size_t ram_experts_loaded_ = 0;
    uint64_t stat_selections_ = 0;
    uint64_t stat_misses_ = 0;

    // Peer GPU scratch buffers (MoE-only, host-coherent plan + device-local activations)
    VkBuf peer_uexp_{}, peer_uoff_{}, peer_ucnt_{}, peer_pair_list_{}, peer_topk_w_{}, peer_meta_{};
    VkBuf peer_mlp_in_host_{}, peer_mlp_in_dev_{}, peer_h_act_{}, peer_y_pairs_dev_{}, peer_y_pairs_host_{};

    // KV & ShortConv GPU state
    std::vector<VkBuf> swa_k_, swa_v_, swa_ks_, swa_vs_;
    std::vector<VkBuf> glob_k_, glob_v_, glob_ks_, glob_vs_;
    VkBuf sconv_k_{}, sconv_v_{}, sconv_a_{}, sconv_m_{};
    std::vector<bool> slot_alloc_;
    std::vector<int> slot_seq_len_;
    std::vector<SlotStateBackup> slot_snap_, slot_ckpt_;

    // Batch scratch buffers
    VkBuf b_tok_ids_{}, b_img_idx_{}, b_img_emb_{}, b_slot_ids_{}, b_pos_{}, b_want_idx_{};
    VkBuf b_grp_slot_{}, b_grp_off_{}, b_grp_cnt_{}, b_grp_toks_{};
    VkBuf b_cur_{}, b_res_{}, b_blocks_{}, b_prelude_{}, b_bank_out_{}, b_msgs_{};
    VkBuf b_in0_{}, b_in1_{}, b_in2_{};
    VkBuf b_ctrl_cat_{}, b_ctrl_gate_{}, b_ctrl_g_{}, b_ctrl_f_{};
    VkBuf b_q_{}, b_k_raw_{}, b_v_raw_{}, b_r_raw_{}, b_sinks_{}, b_gate_a_{}, b_k_dyn_{}, b_v_dyn_{};
    static constexpr int kGqaDecodeSplits = 8;
    VkBuf b_k_conv_{}, b_v_conv_{}, b_attn_out_{}, b_gqa_part_{}, b_o_proj_{}, b_a_sconv_{};
    VkBuf b_mlp_in_{}, b_mlp_in_host_{}, b_r_logits_{}, b_topk_idx_{}, b_topk_w_{};
    VkBuf b_uexp_{}, b_uoff_{}, b_ucnt_{}, b_pair_list_{}, b_cold_pairs_{}, b_meta_{};
    VkBuf b_h_act_{}, b_y_pairs_{}, b_cold_y_host_{}, b_moe_out_{}, b_m_sconv_{}, b_h_norm_{}, b_logits_{};
};

}  // namespace

std::unique_ptr<InkBackend> make_vulkan_backend(const BackendOpts* opts) {
    return std::make_unique<VulkanBackend>(opts);
}

}  // namespace ink2
