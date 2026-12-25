// A single-context backend for Strata's Engine protocol. The Dory2 fork
// evaluates recurrent layers. Strata's native sampler selects every token.
#include "llama.h"
#include "ggml-backend.h"
#include "dory_sampling.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#define DORY_API extern "C" __declspec(dllexport)
#else
#define DORY_API extern "C" __attribute__((visibility("default")))
#endif

// The pinned fork plus dory_loops.patch. This call requires exclusive
// ownership of the model and absolutely no live contexts on that model.
extern "C" LLAMA_API bool llama_dory2_set_active_loops(llama_model *, uint32_t);

namespace {
using namespace strata::nemochonk;

// The library's default includes per-tensor and per-layer traces. Keep
// startup placement and allocation evidence, warnings and failures only.
void runtime_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR ||
        (level == GGML_LOG_LEVEL_INFO && (std::strstr(text, "buffer size") ||
         std::strstr(text, "offloaded") || std::strstr(text, "using device")))) {
        std::fputs(text, stderr);
    }
}

struct Session {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_context * ctx = nullptr;
    llama_context_params cp = {};
    llama_batch_ext * batch = nullptr;
    llama_model_kv_override overrides[3] = {};
    ggml_backend_dev_t devices[2] = {};
    int32_t size = 0, position = 0, loops = 0, max_loops = 0;
    std::mt19937_64 rng;
    NcSamplingParams params;
    NcSamplingDist dist;
    pandora_dory::Workspace sampling_buffers;

    void discard_context() {
        if (ctx) llama_synchronize(ctx);
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        batch = nullptr;
        ctx = nullptr;
        loops = position = 0;
    }

    void configure(int requested) {
        if (requested < 1 || requested > max_loops)
            throw std::invalid_argument("Invalid active Dory loop count");
        if (loops == requested) return;
        discard_context();
        if (!llama_dory2_set_active_loops(model, requested))
            throw std::runtime_error("Cannot select Dory loops");
        ctx = llama_init_from_model(model, cp);
        if (!ctx || llama_n_ctx(ctx) < cp.n_ctx)
            throw std::runtime_error("Failed to allocate requested Dory context");
        batch = llama_batch_ext_init(ctx);
        if (!batch) throw std::runtime_error("Failed to allocate Dory batch");
        loops = requested;
    }

    ~Session() {
        discard_context();
        if (model) llama_model_free(model);
    }
};

thread_local std::string error;
template<typename F>
int32_t guarded(F fn) noexcept {
    try { return fn(); }
    catch (const std::exception & e) { error = e.what(); }
    catch (...) { error = "Unexpected Dory inference error"; }
    return -1;
}
}

DORY_API const char * ds_error() { return error.c_str(); }

DORY_API Session * ds_open(const char * path, int loops, int capacity, int threads, int batch_threads,
                           bool cpu, bool last_loop, bool quant_kv) {
    std::unique_ptr<Session> session;
    int ok = guarded([&]() {
        if (loops < 1 || loops > 4 || capacity < 512 || capacity > 262144 || threads < 1 || batch_threads < 1)
            throw std::invalid_argument("Invalid Dory runtime settings");
        llama_log_set(runtime_log, nullptr);
        llama_backend_init();
        session = std::make_unique<Session>();
        auto & s = *session;
        auto mp = llama_model_default_params();
        if (!cpu) {
            s.devices[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!s.devices[0]) throw std::runtime_error("No visible GPU for the Dory backend");
        }
        mp.devices = s.devices;
        mp.n_gpu_layers = cpu ? 0 : 999;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        s.overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::strcpy(s.overrides[0].key, "dory2.num_loops");
        s.overrides[0].val_i64 = loops;
        s.overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::strcpy(s.overrides[1].key, "dory2.recurrent_kv_cache_mode");
        std::strcpy(s.overrides[1].val_str, last_loop ? "last_loop" : "per_loop");
        mp.kv_overrides = s.overrides;
        s.model = llama_model_load_from_file(path, mp);
        if (!s.model) throw std::runtime_error("Failed to load Dory GGUF");
        char arch[64] = {};
        if (llama_model_meta_val_str(s.model, "general.architecture", arch, sizeof arch) != 5 ||
            std::strcmp(arch, "dory2") != 0)
            throw std::runtime_error("Expected a Dory2 GGUF");
        s.vocab = llama_model_get_vocab(s.model);
        s.size = llama_vocab_n_tokens(s.vocab);
        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_batch = cp.n_ubatch = 512;
        // Only the last position in any batch supplies logits to Strata.
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
        cp.n_threads = threads;
        cp.n_threads_batch = batch_threads;
        cp.n_seq_max = 1;
        cp.type_k = cp.type_v = quant_kv ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        cp.offload_kqv = !cpu;
        cp.flash_attn_type = cpu && !quant_kv ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        s.cp = cp;
        s.max_loops = loops;
        s.configure(loops);
        return 0;
    });
    return ok == 0 ? session.release() : nullptr;
}

DORY_API void ds_close(Session * s) { delete s; llama_backend_free(); }
DORY_API int ds_size(Session * s) { return s->size; }
DORY_API int ds_eos(Session * s) { return llama_vocab_eos(s->vocab); }
DORY_API int ds_controls(Session * s, int32_t * out, int cap) {
    int count = 0;
    for (int id = 0; id < s->size; ++id) {
        if (llama_vocab_is_control(s->vocab, id)) {
            if (count >= cap) return -1;
            out[count++] = id;
        }
    }
    return count;
}
DORY_API const char * ds_template(Session * s) { return llama_model_chat_template(s->model, nullptr); }
DORY_API int ds_encode(Session * s, const char * text, int n, bool special, int32_t * out, int cap) {
    return llama_tokenize(s->vocab, text, n, out, cap, false, special);
}
DORY_API int ds_piece(Session * s, int token, char * out, int cap) {
    if (token < 0 || token >= s->size) return 0;
    return llama_token_to_piece(s->vocab, token, out, cap, 0, true);
}
DORY_API int ds_reset(Session * s, uint64_t seed, float temperature, float p, float min_p, int k,
                      int loops, int resume) {
    return guarded([&]() {
        if (s->ctx) llama_synchronize(s->ctx);
        if (resume == 0) {
            s->configure(loops);
            // Recurrent GDP state must never leak into another conversation.
            llama_memory_clear(llama_get_memory(s->ctx), true);
            s->position = 0;
        } else if (s->loops != loops || s->position != resume) {
            throw std::runtime_error("Unexpected Dory continuation position");
        }
        s->rng.seed(seed);
        s->params = {temperature, p, min_p, k};
        return 0;
    });
}
// A checkpoint contains only GDP/convolution state. Its attention keys and
// values must still be present in this exact context, for the same tokens.
// Buffers are process-local and never accepted over the HTTP interface.
DORY_API int ds_checkpoint(Session * s, uint8_t * dst, int capacity) {
    return guarded([&]() {
        llama_synchronize(s->ctx);
        constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        const size_t bytes = llama_state_seq_get_size_ext(s->ctx, 0, flags);
        if (!bytes || bytes > 128u * 1024 * 1024) return 0;
        if (!dst) return int(bytes);
        if (int(bytes) != capacity) return 0;
        return llama_state_seq_get_data_ext(s->ctx, dst, bytes, 0, flags) == bytes ? int(bytes) : 0;
    });
}
DORY_API int ds_restore(Session * s, const uint8_t * src, int size, int keep) {
    return guarded([&]() {
        if (!src || size <= 0 || keep <= 0 || keep > s->position) return 0;
        llama_synchronize(s->ctx);
        auto mem = llama_get_memory(s->ctx);
        if (llama_memory_seq_pos_max(mem, 0) < keep - 1) return 0;
        // Hybrid memory cannot drop the suffix until its recurrent state is
        // back at the boundary. A failure always causes a full reset.
        if (llama_state_seq_set_data_ext(s->ctx, src, size, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size_t(size)
                || !llama_memory_seq_rm(mem, 0, keep, -1)
                || llama_memory_seq_pos_max(mem, 0) != keep - 1) return 0;
        s->position = keep;
        return keep;
    });
}
DORY_API void ds_sync(Session * s) { llama_synchronize(s->ctx); }
DORY_API int ds_eval(Session * s, const int32_t * ids, int n) {
    return guarded([&]() {
        if (n < 1 || n > 512 || uint32_t(n + s->position) > llama_n_ctx(s->ctx))
            throw std::invalid_argument("Dory batch exceeds context");
        llama_batch_ext_clear(s->batch);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= s->size) throw std::invalid_argument("Invalid Dory token");
            const int index = llama_batch_ext_add_token(s->batch, 0, ids[i]);
            const llama_pos pos = s->position + i;
            if (index < 0) throw std::runtime_error("Cannot append Dory token");
            llama_batch_ext_set_pos(s->batch, index, &pos);
        }
        llama_batch_ext_set_output_logits(s->batch, n - 1, true);
        if (llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch))
            throw std::runtime_error("Dory batch evaluation failed");
        s->position += n;
        return 0;
    });
}
DORY_API int ds_sample(Session * s) {
    return guarded([&]() {
        const float * logits = llama_get_logits_ith(s->ctx, -1);
        if (!logits) throw std::runtime_error("Missing Dory logits");
        for (int i = 0; i < s->size; ++i) {
            if (std::isnan(logits[i]) || logits[i] == INFINITY)
                throw std::runtime_error("Invalid Dory logits");
        }
        pandora_dory::distribution(logits, s->size, s->params, s->dist, s->sampling_buffers);
        if (s->dist.ids.empty() || !std::isfinite(logits[s->dist.ids.front()]))
            throw std::runtime_error("No finite Dory logits");
        int id = nc_sample_dist(s->dist, s->rng);
        return llama_vocab_is_eog(s->vocab, id) ? int(llama_vocab_eos(s->vocab)) : id;
    });
}
