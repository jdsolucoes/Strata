// engine/src/inkling2/vulkan/ink_vk_test.cpp - Standalone Vulkan 1.2 GPU kernel & full-model E2E parity test
// Tests every Vulkan GPU device present (or --gpu N) against CPU reference oracles; exits 77 if no Vulkan GPU exists.
#include "../ink_backend.h"
#include "../ink_batch.h"
#include "../ink_manifest.h"
#include "ink_vk_common.h"
#include "ink_vk_runner.h"
#include "strata/artifact/strata_reader.hpp"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

// Minimal valid RFC 8878 ZSTD frame containing uncompressed Raw_Block(s) (zero encoder dependency)
std::vector<uint8_t> zstd_wrap_raw(const std::string& data) {
    std::vector<uint8_t> out;
    out.reserve(data.size() + 32);
    // Magic 0xFD2FB528 LE
    const uint8_t magic[4] = {0x28, 0xB5, 0x2F, 0xFD};
    out.insert(out.end(), magic, magic + 4);
    // FHD: Single_Segment_Flag=1 (0x20), FCS_Field_Size=2 (0x80 -> 4-byte exact size)
    out.push_back(0xA0);
    const uint32_t sz = static_cast<uint32_t>(data.size());
    out.push_back(static_cast<uint8_t>(sz & 0xFFu));
    out.push_back(static_cast<uint8_t>((sz >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((sz >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((sz >> 24) & 0xFFu));
    // Raw blocks of up to 65536 bytes each
    size_t pos = 0;
    do {
        const size_t chunk = std::min<size_t>(65536, data.size() - pos);
        const bool last = (pos + chunk == data.size());
        const uint32_t bh = (last ? 1u : 0u) | (static_cast<uint32_t>(chunk) << 3u);
        out.push_back(static_cast<uint8_t>(bh & 0xFFu));
        out.push_back(static_cast<uint8_t>((bh >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((bh >> 16) & 0xFFu));
        if (chunk > 0) {
            out.insert(out.end(),
                       reinterpret_cast<const uint8_t*>(data.data() + pos),
                       reinterpret_cast<const uint8_t*>(data.data() + pos + chunk));
        }
        pos += chunk;
    } while (pos < data.size());
    return out;
}

// Deterministic small synthetic Inkling-2-Mini .strata v1.1 model (8 phys layers -> 16 visits, SWA+Global, SF4+MX8)
bool build_synthetic_strata_model(const std::string& path, std::string& err) {
    using namespace ink2;
    using namespace strata::artifact;
    using namespace strata::quant::sk;

    constexpr int n_phys = 8;
    constexpr int core_start = 2;
    constexpr int core_end = 6;
    constexpr int num_passes = 3;
    constexpr int gate_rank = 32;
    constexpr int block_size = 2;
    constexpr int D = 256;
    constexpr int inter = 128;
    constexpr int n_head = 6;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 16;
    constexpr int swa_win = 12;
    constexpr int n_experts = 8;
    constexpr int top_k = 4;
    constexpr int vocab_padded = 64;
    constexpr int vocab_unpadded = 60;
    constexpr int q_dim = n_head * head_dim;
    constexpr int kv_dim = n_kv * head_dim;
    constexpr int r_dim = n_head * d_rel;
    const uint8_t is_swa[n_phys] = {1, 1, 1, 0, 1, 1, 1, 0};  // layers 3 (in looped core!) and 7 (coda) are Global

    uint64_t seed = 0x57A7A123456789ABull;
    auto next_f = [&](float scale) -> float {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        const int32_t s = static_cast<int32_t>(seed >> 33) - (1 << 30);
        return (static_cast<float>(s) / static_cast<float>(1 << 30)) * scale;
    };

    std::vector<uint8_t> sec1;
    std::ostringstream tj;
    bool first_t = true;

    auto add_tensor_raw = [&](const std::string& name, const char* fmt, const std::vector<int>& shape, const void* data, size_t bytes) {
        while (sec1.size() % 16 != 0) sec1.push_back(0);
        const uint64_t off = sec1.size();
        sec1.insert(sec1.end(), static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + bytes);
        if (!first_t) tj << ",";
        first_t = false;
        tj << "{\"name\":\"" << name << "\",\"format\":\"" << fmt << "\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) tj << (i ? "," : "") << shape[i];
        tj << "],\"offset\":" << off << ",\"bytes\":" << bytes << "}";
    };

    auto add_f32 = [&](const std::string& name, const std::vector<int>& shape, float scale, float bias = 0.0f) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = bias + next_f(scale);
        add_tensor_raw(name, "F32", shape, v.data(), v.size() * 4);
    };

    auto add_bf16 = [&](const std::string& name, const std::vector<int>& shape, float scale) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(next_f(scale));
        add_tensor_raw(name, "BF16", shape, v.data(), v.size() * 2);
    };

    auto add_q8row = [&](const std::string& name, int rows, int cols, float scale) {
        std::vector<uint8_t> buf(static_cast<size_t>(rows) * 4 + static_cast<size_t>(rows) * cols);
        float* sc = reinterpret_cast<float*>(buf.data());
        int8_t* q = reinterpret_cast<int8_t*>(buf.data() + static_cast<size_t>(rows) * 4);
        for (int r = 0; r < rows; ++r) {
            sc[r] = scale * (0.7f + 0.05f * (r % 7));
            for (int c = 0; c < cols; ++c) {
                q[r * cols + c] = static_cast<int8_t>(std::clamp(static_cast<int>(next_f(90.0f)), -120, 120));
            }
        }
        add_tensor_raw(name, "Q8_ROW", {rows, cols}, buf.data(), buf.size());
    };

    // Global trunk tensors
    add_q8row("model.llm.embed.weight", vocab_padded, D, 0.004f);
    add_f32("model.llm.embed_norm.weight", {D}, 0.1f, 1.0f);
    add_bf16("model.llm.unembed.weight", {vocab_padded, D}, 0.15f);
    add_f32("model.llm.norm.weight", {D}, 0.1f, 1.0f);
    add_f32("model.llm.attn_res.output_query", {D}, 0.2f);
    const int core_len = core_end - core_start;
    add_f32("model.llm.middle_cycle_cross_pass_queries", {2 * core_len, D}, 0.2f);
    add_f32("model.llm.middle_cycle_cross_pass_kv_queries", {2 * core_len, D}, 0.2f);

    // Per-layer trunk tensors
    for (int il = 0; il < n_phys; ++il) {
        const std::string p = "model.llm.layers." + std::to_string(il);
        if (il > 0) {
            add_f32("model.llm.attn_res.attn_queries." + std::to_string(il - 1), {is_swa[il] ? 1 : 3, D}, 0.2f);
        }
        add_f32("model.llm.attn_res.mlp_queries." + std::to_string(il), {1, D}, 0.2f);
        if (is_swa[il]) {
            add_f32(p + ".attn_norm.weight", {D}, 0.1f, 1.0f);
            add_f32(p + ".attn.k_sconv.weight", {kv_dim, 4}, 0.15f);
            add_f32(p + ".attn.v_sconv.weight", {kv_dim, 4}, 0.15f);
        } else {
            add_f32(p + ".q_input_norm.weight", {D}, 0.1f, 1.0f);
            add_f32(p + ".k_input_norm.weight", {D}, 0.1f, 1.0f);
            add_f32(p + ".v_input_norm.weight", {D}, 0.1f, 1.0f);
            add_f32(p + ".attn.k_sconv.static_w", {4, kv_dim}, 0.15f);
            add_f32(p + ".attn.v_sconv.static_w", {4, kv_dim}, 0.15f);
            add_bf16(p + ".attn.k_sconv.weight_proj", {n_kv * 4, D}, 0.08f);
            add_bf16(p + ".attn.v_sconv.weight_proj", {n_kv * 4, D}, 0.08f);
        }
        if (il == 0) add_q8row(p + ".attn.wq_du.weight", q_dim, D, 0.001f);
        else         add_bf16(p + ".attn.wq_du.weight", {q_dim, D}, 0.08f);
        add_bf16(p + ".attn.wk_dv.weight", {kv_dim, D}, 0.08f);
        add_bf16(p + ".attn.wv_dv.weight", {kv_dim, D}, 0.08f);
        add_bf16(p + ".attn.wr_du.weight", {r_dim, D}, 0.08f);
        add_f32(p + ".attn.attn_sink_proj.weight", {n_head, D}, 0.05f);
        add_bf16(p + ".attn.gate_attn.weight", {q_dim, D}, 0.08f);
        add_bf16(p + ".attn.wo_ud.weight", {D, q_dim}, 0.06f);
        // Exercise per-head clip scale on layer 1, shared clip scale on others
        add_f32(p + ".attn.q_l2_clip.scale", {il == 1 ? q_dim : head_dim}, 0.1f, 1.0f);
        add_f32(p + ".attn.rel_l2_clip.scale", {il == 1 ? r_dim : d_rel}, 0.1f, 1.0f);
        add_f32(p + ".attn.rel_logits_proj.proj", {d_rel, rel_extent}, 0.15f);
        add_f32(p + ".attn_sconv.weight", {D, 4}, 0.15f);

        if (il >= core_start && il < core_end) {
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            for (const char* cn : cnames) {
                const std::string cp = p + ".controllers." + cn;
                add_bf16(cp + ".down_weight", {gate_rank, 2 * D}, 0.05f);
                add_bf16(cp + ".gain_weight", {D, gate_rank}, 0.05f);
                add_bf16(cp + ".forget_weight", {D, gate_rank}, 0.05f);
            }
        }
        add_f32(p + ".mlp_norm.weight", {D}, 0.1f, 1.0f);
        add_f32(p + ".mlp.gate.weight", {n_experts, D}, 0.2f);
        add_f32(p + ".mlp.gate.bias", {n_experts}, 0.05f);
        add_f32(p + ".mlp_sconv.weight", {D, 4}, 0.15f);
    }

    // Section 3 + Section 4: mixed SF4 and MX8 experts
    std::vector<StrataExpertEntry> dir;
    std::vector<uint8_t> sec4;
    for (int il = 0; il < n_phys; ++il) {
        for (int e = 0; e < n_experts; ++e) {
            while (sec4.size() % 64 != 0) sec4.push_back(0);
            const bool use_mx8 = ((il + e) % 2 == 1);
            std::vector<uint8_t> body;
            uint32_t dn_off = 0;
            if (!use_mx8) {
                const size_t w13_p = (2 * inter) * (D / 2);
                const size_t w13_s = (2 * inter) * (D / 16);
                const size_t w2_p = D * (inter / 2);
                const size_t w2_s = D * (inter / 16);
                dn_off = static_cast<uint32_t>(16 + w13_p + w13_s);
                body.resize(dn_off + w2_p + w2_s);
                const float hdr[4] = {0.06f, 1.5f, 0.05f, 1.5f};
                std::memcpy(body.data(), hdr, 16);
                for (size_t i = 16; i < body.size(); ++i) {
                    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                    body[i] = static_cast<uint8_t>((seed >> 48) & 0xFFu);
                }
                for (size_t i = 0; i < w13_s; ++i) body[16 + w13_p + i] = static_cast<uint8_t>(0x28u + (i % 10));
                for (size_t i = 0; i < w2_s; ++i)  body[dn_off + w2_p + i] = static_cast<uint8_t>(0x28u + (i % 10));
            } else {
                const size_t w13_w = (2 * inter) * D;
                const size_t w13_s = (2 * inter) * (D / 32);
                const size_t w2_w = D * inter;
                const size_t w2_s = D * (inter / 32);
                dn_off = static_cast<uint32_t>(w13_w + w13_s);
                body.resize(dn_off + w2_w + w2_s);
                for (size_t i = 0; i < w13_w; ++i) {
                    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                    body[i] = static_cast<uint8_t>((seed >> 48) & 0x7Eu);
                }
                for (size_t i = 0; i < w13_s; ++i) body[w13_w + i] = static_cast<uint8_t>(115 + (i % 3));
                for (size_t i = 0; i < w2_w; ++i) {
                    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                    body[dn_off + i] = static_cast<uint8_t>((seed >> 48) & 0x7Eu);
                }
                for (size_t i = 0; i < w2_s; ++i) body[dn_off + w2_w + i] = static_cast<uint8_t>(115 + (i % 3));
            }
            StrataExpertEntry ent{};
            ent.expert_id = static_cast<uint16_t>(e);
            ent.gu_code_id = static_cast<uint8_t>(use_mx8 ? SkCode::MX8 : SkCode::SF4);
            ent.dn_code_id = static_cast<uint8_t>(use_mx8 ? SkCode::MX8 : SkCode::SF4);
            ent.body_offset = sec4.size();
            ent.body_bytes = static_cast<uint32_t>(body.size());
            ent.dn_offset = dn_off;
            dir.push_back(ent);
            sec4.insert(sec4.end(), body.begin(), body.end());
        }
    }

    // 3x loop-weighted vram_load_order: core layers first, then prelude & coda
    std::vector<uint16_t> vram_order;
    for (int il = core_start; il < core_end; ++il)
        for (int e = 0; e < n_experts; ++e) vram_order.push_back(static_cast<uint16_t>(il * n_experts + e));
    for (int il = 0; il < core_start; ++il)
        for (int e = 0; e < n_experts; ++e) vram_order.push_back(static_cast<uint16_t>(il * n_experts + e));
    for (int il = core_end; il < n_phys; ++il)
        for (int e = 0; e < n_experts; ++e) vram_order.push_back(static_cast<uint16_t>(il * n_experts + e));

    std::vector<uint8_t> sec3(dir.size() * sizeof(StrataExpertEntry) + vram_order.size() * sizeof(uint16_t));
    std::memcpy(sec3.data(), dir.data(), dir.size() * sizeof(StrataExpertEntry));
    std::memcpy(sec3.data() + dir.size() * sizeof(StrataExpertEntry), vram_order.data(), vram_order.size() * sizeof(uint16_t));

    std::ostringstream mj;
    mj << "{\"format\":\"strata-v1.1\",\"build\":\"vk-synthetic-test\",\"arch\":\"inkling2_loop\","
       << "\"num_physical_layers\":" << n_phys << ",\"num_experts_per_layer\":" << n_experts << ","
       << "\"config\":{\"text_config\":{"
       << "\"num_hidden_layers\":" << n_phys << ",\"hidden_size\":" << D << ",\"intermediate_size\":" << inter << ","
       << "\"num_attention_heads\":" << n_head << ",\"num_key_value_heads\":" << n_kv << ",\"head_dim\":" << head_dim << ","
       << "\"d_rel\":" << d_rel << ",\"rel_extent\":" << rel_extent << ",\"sliding_window_size\":" << swa_win << ","
       << "\"sconv_kernel_size\":4,\"n_layers_per_attn_res_block\":" << block_size << ","
       << "\"n_routed_experts\":" << n_experts << ",\"num_experts_per_tok\":" << top_k << ","
       << "\"vocab_size\":" << vocab_padded << ",\"unpadded_vocab_size\":" << vocab_unpadded << ","
       << "\"rms_norm_eps\":1e-6,\"qk_l2_clip_threshold\":22.627416997969522,\"rel_l2_clip_threshold\":8.0,"
       << "\"log_scaling_n_floor\":8,\"log_scaling_alpha\":0.1,\"route_scale\":8.0,\"final_logit_softcapping\":30.0,"
       << "\"loop_config\":{\"core_start\":" << core_start << ",\"core_end\":" << core_end
       << ",\"num_passes\":" << num_passes << ",\"gate_rank\":" << gate_rank << "},"
       << "\"local_layer_ids\":[0,1,2,4,5,6]}},"
       << "\"trunk_tensors\":[" << tj.str() << "]}";

    std::vector<uint8_t> sec0 = zstd_wrap_raw(mj.str());
    std::vector<uint8_t> sec5 = {'O', 'K', '\n'};

    // Assemble 4 KiB-aligned .strata v1.1 file
    std::vector<uint8_t> file(STRATA_PAGE_SIZE, 0);
    auto append_section = [&](int sid, const std::vector<uint8_t>& data, uint32_t flags, StrataSectionEntry& se) {
        se = StrataSectionEntry{};
        se.section_id = static_cast<uint32_t>(sid);
        se.flags = flags;
        if (data.empty()) return;
        while (file.size() % STRATA_PAGE_SIZE != 0) file.push_back(0);
        se.file_offset = file.size();
        se.byte_length = data.size();
        Sha256 h;
        h.update(data.data(), data.size());
        auto dg = h.finish();
        std::memcpy(se.sha256, dg.data(), 32);
        file.insert(file.end(), data.begin(), data.end());
    };

    StrataSectionEntry secs[STRATA_NUM_SECTIONS]{};
    append_section(0, sec0, 0, secs[0]);
    append_section(1, sec1, 0, secs[1]);
    append_section(2, {}, 0, secs[2]);
    append_section(3, sec3, 1u, secs[3]);  // bit 0: has vram_load_order
    append_section(4, sec4, 0, secs[4]);
    append_section(5, sec5, 0, secs[5]);

    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    const uint32_t h_flags = 1u;  // minor = 1
    const uint16_t h_prof = static_cast<uint16_t>(StrataProfile::Tiered);
    const uint16_t h_nsec = STRATA_NUM_SECTIONS;
    std::memcpy(file.data() + 0, magic, 8);
    std::memcpy(file.data() + 8, &h_flags, 4);
    std::memcpy(file.data() + 12, &h_prof, 2);
    std::memcpy(file.data() + 14, &h_nsec, 2);
    std::memcpy(file.data() + STRATA_TABLE_OFFSET_4K, secs, sizeof(secs));

    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) { err = "cannot create synthetic model " + path; return false; }
    const bool wrote = (std::fwrite(file.data(), 1, file.size(), fp) == file.size());
    std::fclose(fp);
    if (!wrote) { err = "short write to " + path; return false; }
    return true;
}

bool check_logits_close(const char* label, const std::vector<float>& ref, const std::vector<float>& got, float max_abs_tol, std::string& err) {
    if (ref.size() != got.size()) {
        err = std::string(label) + ": logit vector size mismatch";
        return false;
    }
    float max_abs = 0.0f;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!(got[i] == got[i])) {
            err = std::string(label) + ": NaN at index " + std::to_string(i);
            return false;
        }
        float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs) { max_abs = d; bad = i; }
    }
    if (max_abs > max_abs_tol) {
        err = std::string(label) + ": max_abs=" + std::to_string(max_abs) +
              " (tol=" + std::to_string(max_abs_tol) + ") at idx " + std::to_string(bad) +
              " ref=" + std::to_string(ref[bad]) + " got=" + std::to_string(got[bad]);
        return false;
    }
    return true;
}

bool run_e2e_parity(int gpu_index, const ink2::InkModelFile& mf, std::string& err) {
    using namespace ink2;
    const int V = mf.m.c.vocab_unpadded;
    const int D = mf.m.c.hidden;

    // 1. Full 16-visit FP16 parity: 20-token multi-chunk prefill (wrapping swa_win=12!) + 3 decode steps vs CPU & 1-by-1 Vulkan
    {
        BackendOpts cpu_opts;
        cpu_opts.max_ctx = 64;
        cpu_opts.parallel = 2;
        cpu_opts.chunk = 8;
        cpu_opts.kv_dtype = KvDtype::FP16;
        cpu_opts.kv_dtype_auto = false;
        cpu_opts.enable_dspark = false;

        BackendOpts vk_opts = cpu_opts;
        vk_opts.gpu_index = gpu_index;

        auto cpu = make_cpu_backend();
        auto vk = make_vulkan_backend(&vk_opts);
        if (!cpu->init(mf, cpu_opts, err) || !vk->init(mf, vk_opts, err)) return false;
        if (!cpu->alloc_slot(0, 64, KvDtype::FP16, err) || !vk->alloc_slot(0, 64, KvDtype::FP16, err)) return false;
        if (!cpu->alloc_slot(1, 64, KvDtype::FP16, err) || !vk->alloc_slot(1, 64, KvDtype::FP16, err)) return false;

        std::vector<int32_t> prompt(20);
        for (int i = 0; i < 20; ++i) prompt[i] = (i * 7 + 3) % V;

        // First check single-token (pos=0) parity on slot 1 before resetting
        {
            StepBatch s1;
            s1.n_tokens = 1;
            s1.slot_ids = {1};
            s1.pos = {0};
            s1.token_ids = {prompt[0]};
            s1.img_embed_idx = {-1};
            s1.want_logits = {1};
            std::vector<float> lc(V), lv(V);
            if (!cpu->forward_batch(s1, lc.data(), nullptr, err)) return false;
            if (!vk->forward_batch(s1, lv.data(), nullptr, err)) return false;
            if (!check_logits_close("e2e_single_tok_pos0", lc, lv, 8e-3f, err)) return false;
            cpu->reset_slot(1);
            vk->reset_slot(1);
        }

        // Prefill in chunks of 8, 8, 4 (pos 0..7, 8..15, 16..19 -> wraps swa_win=12 across chunk boundaries!)
        std::vector<float> lg_cpu(V), lg_vk(V);
        for (int off = 0; off < 20; off += 8) {
            const int n = std::min(8, 20 - off);
            StepBatch sb;
            sb.n_tokens = n;
            sb.slot_ids.assign(n, 0);
            sb.pos.resize(n);
            sb.token_ids.resize(n);
            sb.img_embed_idx.assign(n, -1);
            sb.want_logits.assign(n, 0);
            for (int i = 0; i < n; ++i) {
                sb.pos[i] = off + i;
                sb.token_ids[i] = prompt[off + i];
            }
            const bool want = (off + n == 20);
            if (want) sb.want_logits.back() = 1;
            if (!cpu->forward_batch(sb, want ? lg_cpu.data() : nullptr, nullptr, err)) return false;
            if (!vk->forward_batch(sb, want ? lg_vk.data() : nullptr, nullptr, err)) return false;
        }
        if (!check_logits_close("e2e_prefill_swa_wrap_fp16", lg_cpu, lg_vk, 8e-3f, err)) return false;

        // Save prompt checkpoint at len=20, decode 3 steps, verify vs CPU
        if (!vk->save_prompt_checkpoint(0, 20)) { err = "save_prompt_checkpoint failed"; return false; }
        std::vector<float> lg_dec0_vk(V);
        for (int step = 0; step < 3; ++step) {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {0};
            sb.pos = {20 + step};
            sb.token_ids = {(step * 11 + 5) % V};
            sb.img_embed_idx = {-1};
            sb.want_logits = {1};
            if (!cpu->forward_batch(sb, lg_cpu.data(), nullptr, err)) return false;
            if (!vk->forward_batch(sb, lg_vk.data(), nullptr, err)) return false;
            if (!check_logits_close("e2e_decode_fp16", lg_cpu, lg_vk, 8e-3f, err)) return false;
            if (step == 0) lg_dec0_vk = lg_vk;
        }

        // Diverge 14 more tokens (wrapping SWA window again!), then restore_prompt_checkpoint(0, 20) and check exact match!
        for (int step = 3; step < 17; ++step) {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {0};
            sb.pos = {20 + step};
            sb.token_ids = {(step * 17 + 1) % V};
            sb.img_embed_idx = {-1};
            sb.want_logits = {0};
            if (!vk->forward_batch(sb, nullptr, nullptr, err)) return false;
        }
        if (!vk->restore_prompt_checkpoint(0, 20)) { err = "restore_prompt_checkpoint failed"; return false; }
        {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {0};
            sb.pos = {20};
            sb.token_ids = {5 % V};
            sb.img_embed_idx = {-1};
            sb.want_logits = {1};
            if (!vk->forward_batch(sb, lg_vk.data(), nullptr, err)) return false;
            if (!check_logits_close("e2e_prompt_ckpt_restore", lg_dec0_vk, lg_vk, 1e-5f, err)) return false;
        }

        // Snapshot + speculative verify + rollback_slot(0, 21) exact restore check
        vk->snapshot_slot(0);
        std::vector<float> lg_snap_ref(V);
        {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {0};
            sb.pos = {21};
            sb.token_ids = {16 % V};
            sb.img_embed_idx = {-1};
            sb.want_logits = {1};
            if (!vk->forward_batch(sb, lg_snap_ref.data(), nullptr, err)) return false;
            // Advance 3 more speculative tokens then roll back to 21
            for (int k = 1; k <= 3; ++k) {
                sb.pos = {21 + k};
                sb.token_ids = {(16 + k * 7) % V};
                sb.want_logits = {0};
                if (!vk->forward_batch(sb, nullptr, nullptr, err)) return false;
            }
            vk->rollback_slot(0, 21);
            sb.pos = {21};
            sb.token_ids = {16 % V};
            sb.want_logits = {1};
            if (!vk->forward_batch(sb, lg_vk.data(), nullptr, err)) return false;
            if (!check_logits_close("e2e_snapshot_rollback", lg_snap_ref, lg_vk, 1e-5f, err)) return false;
        }

        // Compare 1-by-1 token decode on Vulkan (slot 1) against chunked prefill (proves SWA ring wrap has zero causal leak!)
        for (int i = 0; i < 20; ++i) {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {1};
            sb.pos = {i};
            sb.token_ids = {prompt[i]};
            sb.img_embed_idx = {-1};
            sb.want_logits = {static_cast<uint8_t>(i == 19 ? 1 : 0)};
            if (!vk->forward_batch(sb, i == 19 ? lg_vk.data() : nullptr, nullptr, err)) return false;
        }
        // Re-check pos=20 against lg_dec0_vk
        {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {1};
            sb.pos = {20};
            sb.token_ids = {5 % V};
            sb.img_embed_idx = {-1};
            sb.want_logits = {1};
            if (!vk->forward_batch(sb, lg_vk.data(), nullptr, err)) return false;
            if (!check_logits_close("e2e_chunked_vs_1by1_swa_ring", lg_dec0_vk, lg_vk, 2e-3f, err)) return false;
        }

        // Multi-slot interleaved batch + Vision image embedding bypass vs CPU
        cpu->reset_slot(0); cpu->reset_slot(1);
        vk->reset_slot(0); vk->reset_slot(1);
        std::vector<float> img_emb(D);
        for (int d = 0; d < D; ++d) img_emb[d] = std::sin(d * 0.05f) * 0.5f;
        StepBatch mb;
        mb.n_tokens = 5;
        mb.slot_ids = {0, 1, 0, 1, 0};
        mb.pos = {0, 0, 1, 1, 2};
        mb.token_ids = {2, 9, 4, 12, 6};
        mb.img_embed_idx = {-1, -1, 0, -1, -1};  // slot 0 pos 1 uses vision embedding!
        mb.img_embeds = img_emb.data();
        mb.want_logits = {0, 0, 0, 1, 1};
        std::vector<float> ml_cpu(2 * V), ml_vk(2 * V);
        if (!cpu->forward_batch(mb, ml_cpu.data(), nullptr, err)) return false;
        if (!vk->forward_batch(mb, ml_vk.data(), nullptr, err)) return false;
        if (!check_logits_close("e2e_multislot_vision", ml_cpu, ml_vk, 8e-3f, err)) return false;
    }

    // 2. Hybrid VRAM + CPU MoE parity (STRATA_VK_HOST_BDA=0) AND Zero-Copy Host BDA parity (STRATA_VK_HOST_BDA=1)
    for (int host_bda : {0, 1}) {
        ::setenv("STRATA_VK_HOST_BDA", host_bda ? "1" : "0", 1);
        for (double vram_gb : {0.0, 0.0015}) {
            BackendOpts cpu_opts;
            cpu_opts.max_ctx = 64;
            cpu_opts.parallel = 1;
            cpu_opts.chunk = 8;
            cpu_opts.kv_dtype = KvDtype::FP8_E4M3;
            cpu_opts.kv_dtype_auto = false;
            cpu_opts.enable_dspark = false;

            BackendOpts vk_opts = cpu_opts;
            vk_opts.gpu_index = gpu_index;
            vk_opts.vram_experts_gb = vram_gb;

            auto cpu = make_cpu_backend();
            auto vk = make_vulkan_backend(&vk_opts);
            if (!cpu->init(mf, cpu_opts, err) || !vk->init(mf, vk_opts, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
            if (!cpu->alloc_slot(0, 64, KvDtype::FP8_E4M3, err) || !vk->alloc_slot(0, 64, KvDtype::FP8_E4M3, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }

            StepBatch sb;
            sb.n_tokens = 6;
            sb.slot_ids.assign(6, 0);
            sb.pos = {0, 1, 2, 3, 4, 5};
            sb.token_ids = {1, 5, 13, 21, 34, 42};
            sb.img_embed_idx.assign(6, -1);
            sb.want_logits = {0, 0, 0, 0, 0, 1};
            std::vector<float> lg_cpu(V), lg_vk(V);
            if (!cpu->forward_batch(sb, lg_cpu.data(), nullptr, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
            if (!vk->forward_batch(sb, lg_vk.data(), nullptr, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
            const char* tag = host_bda ? (vram_gb == 0.0 ? "e2e_hostbda_0vram_fp8" : "e2e_hostbda_split_fp8")
                                       : (vram_gb == 0.0 ? "e2e_hybrid_0vram_fp8" : "e2e_hybrid_split_fp8");
            if (!check_logits_close(tag, lg_cpu, lg_vk, 1.5e-2f, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
            // Also verify 1-token decode (exercises reusable cmd_decode when Host BDA makes all_layers_vram_ == true!)
            StepBatch d1;
            d1.n_tokens = 1; d1.slot_ids = {0}; d1.pos = {6}; d1.token_ids = {7};
            d1.img_embed_idx = {-1}; d1.want_logits = {1};
            if (!cpu->forward_batch(d1, lg_cpu.data(), nullptr, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
            if (!vk->forward_batch(d1, lg_vk.data(), nullptr, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
            if (!check_logits_close((std::string(tag) + "_dec1").c_str(), lg_cpu, lg_vk, 1.5e-2f, err)) { ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
        }
    }
    ::unsetenv("STRATA_VK_HOST_BDA");

    // 3. True physical SWA ring wrap (max_ctx=192 > swa_ring=128): chunked prefill [0..143] vs 1-by-1 decode
    {
        BackendOpts vk_opts;
        vk_opts.gpu_index = gpu_index;
        vk_opts.max_ctx = 192;
        vk_opts.parallel = 2;
        vk_opts.chunk = 16;
        vk_opts.kv_dtype = KvDtype::FP16;
        vk_opts.kv_dtype_auto = false;
        vk_opts.enable_dspark = false;

        auto vk = make_vulkan_backend(&vk_opts);
        if (!vk->init(mf, vk_opts, err)) return false;
        if (!vk->alloc_slot(0, 192, KvDtype::FP16, err) || !vk->alloc_slot(1, 192, KvDtype::FP16, err)) return false;

        constexpr int N = 144;  // crosses physical swa_ring=128 inside a 16-token chunk!
        std::vector<int32_t> seq(N);
        for (int i = 0; i < N; ++i) seq[i] = (i * 13 + 7) % V;

        std::vector<float> lg_chunked(V), lg_onebyone(V);
        for (int off = 0; off < N; off += 16) {
            const int n = std::min(16, N - off);
            StepBatch sb;
            sb.n_tokens = n;
            sb.slot_ids.assign(n, 0);
            sb.pos.resize(n);
            sb.token_ids.resize(n);
            sb.img_embed_idx.assign(n, -1);
            sb.want_logits.assign(n, 0);
            for (int i = 0; i < n; ++i) { sb.pos[i] = off + i; sb.token_ids[i] = seq[off + i]; }
            const bool want = (off + n == N);
            if (want) sb.want_logits.back() = 1;
            if (!vk->forward_batch(sb, want ? lg_chunked.data() : nullptr, nullptr, err)) return false;
        }
        for (int i = 0; i < N; ++i) {
            StepBatch sb;
            sb.n_tokens = 1;
            sb.slot_ids = {1};
            sb.pos = {i};
            sb.token_ids = {seq[i]};
            sb.img_embed_idx = {-1};
            sb.want_logits = {static_cast<uint8_t>(i == N - 1 ? 1 : 0)};
            if (!vk->forward_batch(sb, i == N - 1 ? lg_onebyone.data() : nullptr, nullptr, err)) return false;
        }
        if (!check_logits_close("e2e_physical_swa_ring_wrap", lg_onebyone, lg_chunked, 2e-3f, err)) return false;
    }

    return true;
}

bool run_mgpu_parity(int primary_gpu, int peer_gpu, const ink2::InkModelFile& mf, std::string& err) {
    using namespace ink2;
    const int V = mf.m.c.vocab_unpadded;

    BackendOpts cpu_opts;
    cpu_opts.max_ctx = 64;
    cpu_opts.parallel = 1;
    cpu_opts.chunk = 8;
    cpu_opts.kv_dtype = KvDtype::FP16;
    cpu_opts.kv_dtype_auto = false;
    cpu_opts.enable_dspark = false;

    auto cpu = make_cpu_backend();
    if (!cpu->init(mf, cpu_opts, err) || !cpu->alloc_slot(0, 64, KvDtype::FP16, err)) return false;

    // 6-token prefill + 2 single-token decode steps (exercises both B > 1 and B == 1 on Primary + Peer + CPU!)
    StepBatch prefill;
    prefill.n_tokens = 6;
    prefill.slot_ids.assign(6, 0);
    prefill.pos = {0, 1, 2, 3, 4, 5};
    prefill.token_ids = {1, 5, 13, 21, 34, 42};
    prefill.img_embed_idx.assign(6, -1);
    prefill.want_logits = {0, 0, 0, 0, 0, 1};

    std::vector<float> cpu_pre(V), cpu_d0(V), cpu_d1(V);
    if (!cpu->forward_batch(prefill, cpu_pre.data(), nullptr, err)) return false;
    for (int step = 0; step < 2; ++step) {
        StepBatch dec;
        dec.n_tokens = 1;
        dec.slot_ids = {0};
        dec.pos = {6 + step};
        dec.token_ids = {(step * 17 + 9) % V};
        dec.img_embed_idx = {-1};
        dec.want_logits = {1};
        if (!cpu->forward_batch(dec, step == 0 ? cpu_d0.data() : cpu_d1.data(), nullptr, err)) return false;
    }

    // Mode A: 2-way split (Primary VRAM ~half + Peer VRAM ~half + 0 RAM)
    // Mode B: 3-way split (Primary VRAM ~third + Peer VRAM ~third + CPU RAM ~third)
    // Mode C: 3-way split (Primary VRAM ~third + Peer VRAM ~third + Zero-Copy Host BDA ~third)
    // Mode D: 0 Primary VRAM + 100% Peer VRAM (exercises n_vram_u == 0 fast direct reduce path with Peer!)
    struct Case {
        const char* label;
        double prim_gb;
        int peer_max;
        int host_bda;
        bool expect_ram_zero;
    };
    const Case cases[4] = {
        {"mgpu_2way_prim_peer", 0.0015, -1, 0, true},
        {"mgpu_3way_prim_peer_cpu", 0.0012, 20, 0, false},
        {"mgpu_3way_prim_peer_hostbda", 0.0012, 20, 1, false},
        {"mgpu_peer_only_0prim", 0.0, -1, 0, true},
    };
    for (const auto& cs : cases) {
        ::setenv("STRATA_VK_HOST_BDA", cs.host_bda ? "1" : "0", 1);
        if (cs.peer_max >= 0) {
            std::string v = std::to_string(cs.peer_max);
            ::setenv("STRATA_VK_PEER_MAX_EXPERTS", v.c_str(), 1);
        } else {
            ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
        }
        BackendOpts vk_opts = cpu_opts;
        vk_opts.gpu_index = primary_gpu;
        vk_opts.gpus = 2;
        vk_opts.gpu_ids = {primary_gpu, peer_gpu};
        vk_opts.vram_experts_gb = cs.prim_gb;

        auto vk = make_vulkan_backend(&vk_opts);
        if (!vk->init(mf, vk_opts, err) || !vk->alloc_slot(0, 64, KvDtype::FP16, err)) {
            ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
            ::unsetenv("STRATA_VK_HOST_BDA");
            return false;
        }
        const auto st = vk->stats();
        if (std::strcmp(vk->backend_name(), "vulkan-mgpu") != 0) {
            ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
            ::unsetenv("STRATA_VK_HOST_BDA");
            err = std::string(cs.label) + ": expected backend_name vulkan-mgpu";
            return false;
        }
        if (cs.expect_ram_zero && st.ram_experts_loaded != 0) {
            ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
            ::unsetenv("STRATA_VK_HOST_BDA");
            err = std::string(cs.label) + ": expected 0 RAM experts, got " + std::to_string(st.ram_experts_loaded);
            return false;
        }
        if (!cs.expect_ram_zero && st.ram_experts_loaded == 0) {
            ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
            ::unsetenv("STRATA_VK_HOST_BDA");
            err = std::string(cs.label) + ": expected >0 RAM experts for 3-way split";
            return false;
        }

        std::vector<float> vk_pre(V), vk_d0(V), vk_d1(V);
        if (!vk->forward_batch(prefill, vk_pre.data(), nullptr, err)) { ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS"); ::unsetenv("STRATA_VK_HOST_BDA"); return false; }
        for (int step = 0; step < 2; ++step) {
            StepBatch dec;
            dec.n_tokens = 1;
            dec.slot_ids = {0};
            dec.pos = {6 + step};
            dec.token_ids = {(step * 17 + 9) % V};
            dec.img_embed_idx = {-1};
            dec.want_logits = {1};
            if (!vk->forward_batch(dec, step == 0 ? vk_d0.data() : vk_d1.data(), nullptr, err)) {
                ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
                ::unsetenv("STRATA_VK_HOST_BDA");
                return false;
            }
        }
        ::unsetenv("STRATA_VK_PEER_MAX_EXPERTS");
        ::unsetenv("STRATA_VK_HOST_BDA");
        if (!check_logits_close((std::string(cs.label) + "_prefill").c_str(), cpu_pre, vk_pre, 8e-3f, err)) return false;
        if (!check_logits_close((std::string(cs.label) + "_dec0").c_str(), cpu_d0, vk_d0, 8e-3f, err)) return false;
        if (!check_logits_close((std::string(cs.label) + "_dec1").c_str(), cpu_d1, vk_d1, 8e-3f, err)) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int only_gpu = -1;
    int peer_gpu = -1;
    std::string check_model;
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--gpu") == 0 || std::strcmp(argv[i], "-g") == 0) && i + 1 < argc) {
            only_gpu = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--peer-gpu") == 0 && i + 1 < argc) {
            peer_gpu = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--check-model") == 0 && i + 1 < argc) {
            check_model = argv[++i];
        }
    }

    if (!check_model.empty()) {
        std::string err;
        ink2::InkModelFile mf;
        if (!mf.open(check_model, err)) {
            std::fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        const int g = (only_gpu >= 0) ? only_gpu : 0;
        const int V = mf.m.c.vocab_unpadded;
        ink2::BackendOpts bo;
        bo.max_ctx = 512;
        bo.parallel = 1;
        bo.chunk = 64;
        bo.kv_dtype = ink2::KvDtype::FP16;
        bo.kv_dtype_auto = false;
        bo.enable_dspark = false;
        bo.gpu_index = g;

        auto cpu = ink2::make_cpu_backend();
        if (!cpu->init(mf, bo, err) || !cpu->alloc_slot(0, 512, bo.kv_dtype, err)) { std::fprintf(stderr, "cpu: %s\n", err.c_str()); return 1; }

        ink2::StepBatch sb;
        sb.push(0, 0, 200028, false);
        sb.push(0, 1, 200000, false);
        sb.push(0, 2, 200004, false);
        sb.push(0, 3, 3711, true);
        std::vector<float> lc(V), l0(V), l1(V);
        ink2::TapCapture tc, t0, t1;
        if (!cpu->forward_batch(sb, lc.data(), &tc, err)) { std::fprintf(stderr, "cpu fwd: %s\n", err.c_str()); return 1; }
        cpu.reset();

        {
            ink2::BackendOpts bo0 = bo;
            bo0.vram_experts_gb = 0.0;
            auto vk0 = ink2::make_vulkan_backend(&bo0);
            if (!vk0->init(mf, bo0, err) || !vk0->alloc_slot(0, 512, bo.kv_dtype, err)) { std::fprintf(stderr, "vk0: %s\n", err.c_str()); return 1; }
            if (!vk0->forward_batch(sb, l0.data(), &t0, err)) { std::fprintf(stderr, "vk0 fwd: %s\n", err.c_str()); return 1; }
        }
        {
            auto vk1 = ink2::make_vulkan_backend(&bo);
            if (!vk1->init(mf, bo, err) || !vk1->alloc_slot(0, 512, bo.kv_dtype, err)) { std::fprintf(stderr, "vk1: %s\n", err.c_str()); return 1; }
            if (!vk1->forward_batch(sb, l1.data(), &t1, err)) { std::fprintf(stderr, "vk1 fwd: %s\n", err.c_str()); return 1; }
        }

        auto report = [&](const char* label, const std::vector<float>& a, const std::vector<float>& b) {
            double ma = 0.0, mr = 0.0, s2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double d = std::fabs(double(a[i]) - double(b[i]));
                ma = std::max(ma, d);
                mr = std::max(mr, d / std::max(1.0, std::fabs(double(a[i]))));
                s2 += d * d;
                ref2 += double(a[i]) * double(a[i]);
            }
            std::printf("  %-26s max_abs=%.6f max_rel=%.6f rel_l2=%.6f\n",
                        label, ma, mr, std::sqrt(s2 / std::max(1e-30, ref2)));
        };

        // Direct single-expert check on real SQ-10 experts: L00 E0 (SF4) and L06 E0 (gu=S3_K, dn=S2_K)
        // Compare: (1) CPU eval_inkling2_expert_batch (Q8_1 for S_K, F32 for SF4) vs CPU exact FP32,
        //          (2) Vulkan GPU shader vs CPU exact FP32!
        {
            using namespace strata::quant::sk;
            ink_vk::VkContext ctx;
            ink_vk::InkVkPipelines pipes;
            if (!ctx.init(g, err) || !pipes.init(ctx, err)) { std::fprintf(stderr, "vk ctx: %s\n", err.c_str()); return 1; }
            const int D = mf.m.c.hidden, I = mf.m.c.inter;
            std::vector<float> x(D);
            for (int i = 0; i < D; ++i) x[i] = std::sin(i * 0.071f) * (1.0f + 0.5f * ((i % 17) == 0 ? 10.0f : 0.0f));

            auto check_expert = [&](int il, int e, const char* tag) {
                const int di = mf.dir_index_of[il * mf.m.c.n_experts + e];
                const auto& ent = mf.expert_directory()[di];
                std::vector<uint8_t> body;
                mf.read_expert_body(di, body, err);
                const auto gu_c = static_cast<SkCode>(ent.gu_code_id);
                const auto dn_c = static_cast<SkCode>(ent.dn_code_id);

                std::vector<float> y_cpu(D, 0.0f), y_fp32(D, 0.0f), y_vk(D, 0.0f);
                strata::inkling2::eval_inkling2_expert_batch(
                    body.data(), gu_c, dn_c, ent.dn_offset, x.data(), 1, D, I, y_cpu.data());

                // Exact CPU FP32 reference
                if (gu_c == SkCode::SF4 && dn_c == SkCode::SF4) {
                    y_fp32 = y_cpu; // CPU SF4 already uses exact FP32 dot_sf4_f32_row
                } else {
                    const size_t sq_b = static_cast<size_t>(I) * 2;
                    const size_t gu_rb = (D / 256) * superblock_bytes(gu_c);
                    const size_t dn_pb = ((2 * I) / 256) * superblock_bytes(dn_c);
                    std::vector<float> wg(D), wu(D), wp(2 * I), h_act(I);
                    for (int r = 0; r < I; ++r) {
                        uint16_t sq = 0; std::memcpy(&sq, body.data() + 2 * r, 2);
                        const float inv_sq = 1.0f / ink2::fp16_to_f32(sq);
                        dequant_sk_row(body.data() + sq_b + static_cast<size_t>(2 * r) * gu_rb, gu_c, wg.data(), D);
                        dequant_sk_row(body.data() + sq_b + static_cast<size_t>(2 * r + 1) * gu_rb, gu_c, wu.data(), D);
                        double gv = 0.0, uv = 0.0;
                        for (int k = 0; k < D; ++k) { gv += double(wg[k]) * x[k]; uv += double(wu[k]) * x[k]; }
                        h_act[r] = strata::inkling2::situ_scalar(float(gv), float(uv)) * inv_sq;
                    }
                    for (int rp = 0; rp < D / 2; ++rp) {
                        dequant_sk_row(body.data() + ent.dn_offset + static_cast<size_t>(rp) * dn_pb, dn_c, wp.data(), 2 * I);
                        double s0 = 0.0, s1 = 0.0;
                        for (int k = 0; k < I; ++k) { s0 += double(wp[k]) * h_act[k]; s1 += double(wp[I + k]) * h_act[k]; }
                        y_fp32[2 * rp] = float(s0);
                        y_fp32[2 * rp + 1] = float(s1);
                    }
                }

                // Vulkan GPU shader evaluation of the exact same expert body
                ink_vk::VkBuf b_body, b_desc, b_x, b_h, b_y, b_w, b_uexp, b_uoff, b_ucnt, b_plist, b_meta;
                ctx.alloc_device(body.size(), b_body, err);
                ctx.alloc_device(sizeof(ink_vk::InkVkExpertDev), b_desc, err);
                ctx.alloc_device(D * sizeof(float), b_x, err);
                ctx.alloc_device(I * sizeof(float), b_h, err);
                ctx.alloc_device(D * sizeof(float), b_y, err);
                ctx.alloc_device(sizeof(float), b_w, err);
                ctx.alloc_device(sizeof(int32_t), b_uexp, err);
                ctx.alloc_device(sizeof(int32_t), b_uoff, err);
                ctx.alloc_device(sizeof(int32_t), b_ucnt, err);
                ctx.alloc_device(sizeof(int32_t), b_plist, err);
                ctx.alloc_device(4 * sizeof(uint32_t), b_meta, err);
                ctx.upload(b_body, body.data(), body.size(), err);
                ink_vk::InkVkExpertDev desc{};
                desc.body_bda = b_body.bda;
                desc.dn_off = ent.dn_offset;
                desc.gu_code = ent.gu_code_id;
                desc.dn_code = ent.dn_code_id;
                ctx.upload(b_desc, &desc, sizeof(desc), err);
                ctx.upload(b_x, x.data(), D * sizeof(float), err);
                float w1 = 1.0f;
                int32_t z = 0, one = 1;
                uint32_t meta[4] = {1u, 0u, 0u, 0u};
                ctx.upload(b_w, &w1, 4, err);
                ctx.upload(b_uexp, &z, 4, err);
                ctx.upload(b_uoff, &z, 4, err);
                ctx.upload(b_ucnt, &one, 4, err);
                ctx.upload(b_plist, &z, 4, err);
                ctx.upload(b_meta, meta, sizeof(meta), err);
                ctx.begin_cmd(err);
                ink_vk::PcMoeGuSitu pcgu{b_desc.bda, b_x.bda, b_uexp.bda, b_uoff.bda, b_ucnt.bda, b_plist.bda, b_meta.bda, b_h.bda, D, I, 1};
                ctx.dispatch(pipes.moe_gu_situ, static_cast<uint32_t>((I + 3) / 4), 1, 1, &pcgu, sizeof(pcgu));
                ctx.barrier();
                ink_vk::PcMoeDn pcdn{b_desc.bda, b_w.bda, b_uexp.bda, b_uoff.bda, b_ucnt.bda, b_plist.bda, b_meta.bda, b_h.bda, b_y.bda, D, I};
                ctx.dispatch(pipes.moe_dn, static_cast<uint32_t>((D / 2 + 3) / 4), 1, 1, &pcdn, sizeof(pcdn));
                ctx.submit_and_wait(err);
                ctx.download(y_vk.data(), b_y, D * sizeof(float), err);
                ctx.free_buf(b_body); ctx.free_buf(b_desc); ctx.free_buf(b_x); ctx.free_buf(b_h);
                ctx.free_buf(b_y); ctx.free_buf(b_w); ctx.free_buf(b_uexp); ctx.free_buf(b_uoff);
                ctx.free_buf(b_ucnt); ctx.free_buf(b_plist); ctx.free_buf(b_meta);

                std::printf("[check-model] Real expert %s (gu=%u, dn=%u):\n", tag, unsigned(ent.gu_code_id), unsigned(ent.dn_code_id));
                report("  CPU_EVAL vs CPU_FP32", y_cpu, y_fp32);
                report("  VK_GPU   vs CPU_FP32", y_vk, y_fp32);
                report("  VK_GPU   vs CPU_EVAL", y_vk, y_cpu);
            };
            check_expert(0, 0, "L00 E0 (S2_K/S2_K)");
            check_expert(6, 0, "L06 E0 (S3_K/S2_K)");
            // Also find first SF4 expert in the model directory
            for (int il = 0; il < mf.m.c.n_phys; ++il) {
                const int di = mf.dir_index_of[il * mf.m.c.n_experts + 0];
                if (di >= 0 && mf.expert_directory()[di].gu_code_id == 15) {
                    char lb[48]; std::snprintf(lb, sizeof(lb), "L%02d E0 (SF4)", il);
                    check_expert(il, 0, lb);
                    break;
                }
            }

            // Check sensitivity of CPU Q8_1 expert to 1e-5 perturbation (simulating FMA rounding)
            {
                const int di = mf.dir_index_of[0 * mf.m.c.n_experts + 0];
                const auto& ent = mf.expert_directory()[di];
                std::vector<uint8_t> body;
                mf.read_expert_body(di, body, err);
                std::vector<float> x2 = x, y1(D), y2(D);
                for (int i = 0; i < D; ++i) x2[i] += 1e-5f * std::cos(i * 1.37f);
                strata::inkling2::eval_inkling2_expert_batch(
                    body.data(), static_cast<SkCode>(ent.gu_code_id), static_cast<SkCode>(ent.dn_code_id),
                    ent.dn_offset, x.data(), 1, D, I, y1.data());
                strata::inkling2::eval_inkling2_expert_batch(
                    body.data(), static_cast<SkCode>(ent.gu_code_id), static_cast<SkCode>(ent.dn_code_id),
                    ent.dn_offset, x2.data(), 1, D, I, y2.data());
                std::printf("[check-model] CPU Q8_1 sensitivity to 1e-5 input jitter (L00 E0):\n");
                report("  y(x) vs y(x+1e-5)", y1, y2);
            }

            // Check S6_K unembed kernel parity (first 256 rows of real model.llm.unembed.weight)
            {
                std::vector<uint8_t> sec1;
                if (mf.read_section1(sec1, err)) {
                    const auto& ut = mf.m.trunk.at("model.llm.unembed.weight");
                    const int M_chk = 256;
                    const auto sc = static_cast<SkCode>(ut.fmt);
                    const size_t row_b = (D / 256) * superblock_bytes(sc);
                    const uint8_t* raw = sec1.data() + ut.off;
                    const size_t raw_bytes = static_cast<size_t>(M_chk) * row_b;
                    std::vector<float> y_ref(M_chk, 0.0f), y_vk(M_chk, 0.0f), wrow(D);
                    for (int r = 0; r < M_chk; ++r) {
                        dequant_sk_row(raw + static_cast<size_t>(r) * row_b, sc, wrow.data(), D);
                        double s = 0.0;
                        for (int k = 0; k < D; ++k) s += double(wrow[k]) * x[k];
                        y_ref[r] = float(s);
                    }
                    ink_vk::VkBuf bw{}, bx{}, by{};
                    ctx.alloc_device(raw_bytes, bw, err);
                    ctx.alloc_device(D * sizeof(float), bx, err);
                    ctx.alloc_device(M_chk * sizeof(float), by, err);
                    ctx.upload(bw, raw, raw_bytes, err);
                    ctx.upload(bx, x.data(), D * sizeof(float), err);
                    ctx.begin_cmd(err);
                    ink_vk::PcLinearSk pcs{bx.bda, bw.bda, by.bda, 0ULL, 1, M_chk, D, ut.fmt, 0, M_chk};
                    ctx.dispatch(pipes.linear_sk_b1, static_cast<uint32_t>((M_chk + 3) / 4), 1, 1, &pcs, sizeof(pcs));
                    ctx.submit_and_wait(err);
                    ctx.download(y_vk.data(), by, M_chk * sizeof(float), err);
                    ctx.free_buf(bw); ctx.free_buf(bx); ctx.free_buf(by);
                    std::printf("[check-model] Real unembed S6_K (fmt=%d, 256 rows):\n", ut.fmt);
                    report("  VK_S6K   vs CPU_FP32", y_vk, y_ref);
                }
            }
            ctx.shutdown();
        }

        std::printf("[check-model] CPU vs Vulkan-0VRAM (trunk isolation, B=4):\n");
        for (int k = 0; k < 4; ++k) {
            char lb[32]; std::snprintf(lb, sizeof(lb), "tap[%d] (v=%d)", k, mf.m.dspark.target_visits[k]);
            report(lb, tc.taps[k], t0.taps[k]);
        }
        report("logits", lc, l0);
        std::printf("[check-model] CPU vs Vulkan-FullVRAM (FP32 vs Q8_1 S_K experts, B=4):\n");
        for (int k = 0; k < 4; ++k) {
            char lb[32]; std::snprintf(lb, sizeof(lb), "tap[%d] (v=%d)", k, mf.m.dspark.target_visits[k]);
            report(lb, tc.taps[k], t1.taps[k]);
        }
        report("logits", lc, l1);
        return 0;
    }

    // Probe available Vulkan devices
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ink_vk_test";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        std::printf("SKIPPED: no Vulkan loader/instance available\n");
        return 77;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, nullptr);
    vkDestroyInstance(inst, nullptr);
    if (count == 0) {
        std::printf("SKIPPED: no Vulkan GPU devices found\n");
        return 77;
    }

    // Build synthetic .strata v1.1 model once in /tmp for full E2E CPU-vs-Vulkan parity
    const std::string tmp_model = "/tmp/ink_vk_synth_" + std::to_string(static_cast<long>(::getpid())) + ".strata";
    std::string err;
    if (!build_synthetic_strata_model(tmp_model, err)) {
        std::fprintf(stderr, "[ink_vk_test] FAIL build synthetic model: %s\n", err.c_str());
        return 1;
    }
    struct TmpCleanup {
        std::string p;
        ~TmpCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp_model};

    ink2::InkModelFile mf;
    if (!mf.open(tmp_model, err)) {
        std::fprintf(stderr, "[ink_vk_test] FAIL open synthetic model: %s\n", err.c_str());
        return 1;
    }

    const int start = (only_gpu >= 0) ? only_gpu : 0;
    const int end   = (only_gpu >= 0) ? (only_gpu + 1) : static_cast<int>(count);
    for (int g = start; g < end; ++g) {
        ink2::BackendOpts opts;
        opts.gpu_index = g;
        auto be = ink2::make_vulkan_backend(&opts);
        if (!be->selfcheck(err)) {
            std::fprintf(stderr, "[ink_vk_test] FAIL kernel selfcheck GPU %d (%s): %s\n", g, be->device_info().c_str(), err.c_str());
            return 1;
        }
        if (!run_e2e_parity(g, mf, err)) {
            std::fprintf(stderr, "[ink_vk_test] FAIL E2E parity GPU %d (%s): %s\n", g, be->device_info().c_str(), err.c_str());
            return 1;
        }
        std::printf("[ink_vk_test] PASS GPU %d (kernels + 16-visit E2E + SWA wrap + hybrid + FP8 + ckpt): %s\n",
                    g, be->device_info().c_str());
    }

    // Heterogeneous dual-GPU MoE parity test (automatically runs when >=2 GPUs exist, or when --peer-gpu is given)
    if (peer_gpu >= 0 || (only_gpu < 0 && count >= 2)) {
        const int p0 = (only_gpu >= 0) ? only_gpu : static_cast<int>(count - 1);
        const int p1 = (peer_gpu >= 0) ? peer_gpu : (p0 == 0 ? 1 : 0);
        if (p0 != p1 && p0 < static_cast<int>(count) && p1 < static_cast<int>(count)) {
            if (!run_mgpu_parity(p0, p1, mf, err)) {
                std::fprintf(stderr, "[ink_vk_test] FAIL dual-GPU parity (%d+%d): %s\n", p0, p1, err.c_str());
                return 1;
            }
            std::printf("[ink_vk_test] PASS dual-GPU heterogeneous MoE (%d + Peer %d: 2-way, 3-way, peer-only)\n", p0, p1);
        }
    }
    return 0;
}
