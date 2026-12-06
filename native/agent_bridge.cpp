// Pandora-owned bridge to the exact cached llama.cpp C ABI. No model downloads.
// All inference calls are serialized by the Python worker; cancel is atomic.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "llama.h"
#include <atomic>
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef PANDORA_PREFILL_BATCH
#define PANDORA_PREFILL_BATCH 256
#endif
#ifndef PANDORA_PREFILL_UBATCH
#define PANDORA_PREFILL_UBATCH 128
#endif
static constexpr int prefill_batch = PANDORA_PREFILL_BATCH;
static constexpr int prefill_ubatch = PANDORA_PREFILL_UBATCH;
static_assert(prefill_batch >= 1 && prefill_batch <= 4096, "Invalid prefill batch size.");
static_assert(prefill_ubatch >= 1 && prefill_ubatch <= prefill_batch, "Invalid physical prefill batch size.");

#define API extern "C" __declspec(dllexport)
API int pa_prefill_batch() { return prefill_batch; }
API int pa_prefill_ubatch() { return prefill_ubatch; }
#define SYMBOL(name) decltype(&name) p_##name = nullptr
SYMBOL(llama_backend_init);
SYMBOL(llama_backend_free);
SYMBOL(llama_model_default_params);
SYMBOL(llama_context_default_params);
SYMBOL(llama_model_load_from_file);
SYMBOL(llama_model_free);
SYMBOL(llama_init_from_model);
SYMBOL(llama_free);
SYMBOL(llama_model_get_vocab);
SYMBOL(llama_model_n_layer);
SYMBOL(llama_model_n_embd);
SYMBOL(llama_model_meta_val_str);
SYMBOL(llama_tokenize);
SYMBOL(llama_token_to_piece);
SYMBOL(llama_vocab_is_eog);
SYMBOL(llama_vocab_n_tokens);
SYMBOL(llama_get_logits_ith);
SYMBOL(llama_decode);
SYMBOL(llama_set_n_threads);
SYMBOL(llama_batch_get_one);
SYMBOL(llama_get_memory);
SYMBOL(llama_memory_clear);
SYMBOL(llama_set_adapter_cvec);
SYMBOL(llama_state_get_size);
SYMBOL(llama_state_get_data);
SYMBOL(llama_state_set_data);
SYMBOL(llama_sampler_chain_default_params);
SYMBOL(llama_sampler_chain_init);
SYMBOL(llama_sampler_chain_add);
SYMBOL(llama_sampler_init_top_k);
SYMBOL(llama_sampler_init_top_p);
SYMBOL(llama_sampler_init_temp);
SYMBOL(llama_sampler_init_dist);
SYMBOL(llama_sampler_init_greedy);
SYMBOL(llama_sampler_init_grammar);
SYMBOL(llama_sampler_sample);
SYMBOL(llama_sampler_apply);
SYMBOL(llama_sampler_accept);
SYMBOL(llama_sampler_free);
SYMBOL(ggml_backend_load_all_from_path);
SYMBOL(ggml_backend_dev_count);
SYMBOL(ggml_backend_dev_get);
SYMBOL(ggml_backend_dev_type);
SYMBOL(ggml_backend_dev_name);

static llama_model * model = nullptr;
static llama_context * context = nullptr;
static const llama_vocab * vocab = nullptr;
static llama_sampler * sampler = nullptr;
static llama_sampler * greedy_grammar = nullptr;
static std::atomic<bool> cancelled{false};
static std::string error_text;
static int context_size = 4096;
static int n_past = 0;
static int reused_tokens = 0;
static std::vector<llama_token> cached_tokens;
struct PrefixSnapshot {
    std::vector<llama_token> tokens;
    std::vector<uint8_t> state;
    uint64_t age = 0;
};
// Chat system, reflection system, stable history, then eight selector/argument
// variants. The shared byte budget is unchanged. Snapshots include recurrent
// state as well as KV; arbitrary KV truncation is unsafe for Qwen3.5.
static std::array<PrefixSnapshot, 11> prefixes;
static uint64_t snapshot_age = 0;
#ifndef PANDORA_PREFIX_BUDGET
#define PANDORA_PREFIX_BUDGET (512ULL * 1024 * 1024)
#endif
static constexpr size_t snapshot_budget = PANDORA_PREFIX_BUDGET;
static void clear_prefixes() { for (auto & item : prefixes) item = {}; }
static bool abort_decode(void *) { return cancelled.load(); }

template<class T> void symbol(HMODULE module, T & target, const char * name) {
    target = reinterpret_cast<T>(GetProcAddress(module, name));
    if (!target) throw std::runtime_error(std::string("Missing native runtime symbol: ") + name);
}

API const char * pa_error() { return error_text.c_str(); }
API void pa_cancel() { cancelled.store(true); }
API void pa_reset_cancel() { cancelled.store(false); }
API int pa_layers() { return model ? p_llama_model_n_layer(model) : 0; }
API int pa_hidden() { return model ? p_llama_model_n_embd(model) : 0; }
API int pa_reused_tokens() { return reused_tokens; }
API int pa_prefix_cache_slots() { return static_cast<int>(prefixes.size()); }
API int pa_prefix_slot_tokens(int slot) {
    if (slot < 0 || slot >= static_cast<int>(prefixes.size())) return 0;
    return prefixes[slot].state.empty() ? 0 : static_cast<int>(prefixes[slot].tokens.size());
}
API size_t pa_prefix_cache_bytes() {
    size_t bytes = 0;
    for (const auto & item : prefixes) bytes += item.state.size() + item.tokens.size() * sizeof(llama_token);
    return bytes;
}

API void pa_close() {
    if (greedy_grammar) { p_llama_sampler_free(greedy_grammar); greedy_grammar = nullptr; }
    if (sampler) { p_llama_sampler_free(sampler); sampler = nullptr; }
    if (context) { p_llama_free(context); context = nullptr; }
    if (model) { p_llama_model_free(model); model = nullptr; }
    vocab = nullptr;
    cached_tokens.clear(); clear_prefixes();
}

API int pa_open(const wchar_t * runtime, const char * path, int gpu_layers, int threads, int n_ctx) {
    try {
        if (model) throw std::runtime_error("A model is already resident in this worker.");
        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
        AddDllDirectory(runtime);
        std::wstring dll = std::wstring(runtime) + L"\\llama.dll";
        auto lib = LoadLibraryExW(dll.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
        if (!lib) throw std::runtime_error("Cannot load the cached llama.dll or its dependencies.");
        auto ggml = GetModuleHandleW(L"ggml.dll");
        if (!ggml) throw std::runtime_error("The native ggml dependency is not loaded.");
#define LOAD(name) symbol(lib, p_##name, #name)
        LOAD(llama_backend_init); LOAD(llama_backend_free);
        LOAD(llama_model_default_params); LOAD(llama_context_default_params);
        LOAD(llama_model_load_from_file); LOAD(llama_model_free); LOAD(llama_init_from_model);
        LOAD(llama_free); LOAD(llama_model_get_vocab); LOAD(llama_model_n_layer); LOAD(llama_model_n_embd);
        LOAD(llama_model_meta_val_str); LOAD(llama_tokenize); LOAD(llama_token_to_piece);
        LOAD(llama_vocab_is_eog); LOAD(llama_decode); LOAD(llama_batch_get_one);
        LOAD(llama_set_n_threads);
        LOAD(llama_get_memory); LOAD(llama_memory_clear); LOAD(llama_set_adapter_cvec);
        LOAD(llama_state_get_size); LOAD(llama_state_get_data); LOAD(llama_state_set_data);
        LOAD(llama_sampler_chain_default_params); LOAD(llama_sampler_chain_init);
        LOAD(llama_sampler_chain_add); LOAD(llama_sampler_init_top_k); LOAD(llama_sampler_init_top_p);
        LOAD(llama_sampler_init_temp); LOAD(llama_sampler_init_dist); LOAD(llama_sampler_init_greedy);
        LOAD(llama_sampler_init_grammar); LOAD(llama_sampler_sample); LOAD(llama_sampler_free);
        LOAD(llama_sampler_apply); LOAD(llama_sampler_accept);
        LOAD(llama_vocab_n_tokens); LOAD(llama_get_logits_ith);
#undef LOAD
        symbol(ggml, p_ggml_backend_load_all_from_path, "ggml_backend_load_all_from_path");
        if (gpu_layers > 0) {
            auto ggml_base = GetModuleHandleW(L"ggml-base.dll");
            if (!ggml_base) throw std::runtime_error("The native ggml-base dependency is not loaded.");
            symbol(ggml, p_ggml_backend_dev_count, "ggml_backend_dev_count");
            symbol(ggml, p_ggml_backend_dev_get, "ggml_backend_dev_get");
            symbol(ggml_base, p_ggml_backend_dev_type, "ggml_backend_dev_type");
            symbol(ggml_base, p_ggml_backend_dev_name, "ggml_backend_dev_name");
        }
        std::wstring backend_path = std::wstring(runtime) + (gpu_layers == 0 ? L"\\cpu-backends" : L"");
        int bytes = WideCharToMultiByte(CP_UTF8, 0, backend_path.c_str(), -1, nullptr, 0, nullptr, nullptr);
        std::vector<char> utf8(bytes);
        WideCharToMultiByte(CP_UTF8, 0, backend_path.c_str(), -1, utf8.data(), bytes, nullptr, nullptr);
        p_ggml_backend_load_all_from_path(utf8.data());
        p_llama_backend_init();
        auto mp = p_llama_model_default_params();
        mp.n_gpu_layers = gpu_layers;
        ggml_backend_dev_t devices[] = {nullptr, nullptr};
        if (gpu_layers > 0) {
            // Match the GPU-0 dedicated-memory probe. Never accept a fallback
            // CPU/RPC device when the caller explicitly requested CUDA.
            for (size_t i = 0; i < p_ggml_backend_dev_count(); ++i) {
                auto device = p_ggml_backend_dev_get(i);
                if (p_ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                        std::string(p_ggml_backend_dev_name(device)) == "CUDA0") {
                    devices[0] = device;
                    break;
                }
            }
            if (!devices[0]) throw std::runtime_error("CUDA GPU 0 is unavailable in the cached runtime; choose zero GPU layers.");
        }
        mp.devices = devices;
        model = p_llama_model_load_from_file(path, mp);
        if (!model) throw std::runtime_error("Native runtime could not load the selected local GGUF.");
        auto cp = p_llama_context_default_params();
        cp.n_ctx = n_ctx; cp.n_batch = prefill_batch; cp.n_ubatch = prefill_ubatch;
        cp.n_seq_max = 1; cp.n_threads = threads; cp.n_threads_batch = threads;
        cp.offload_kqv = gpu_layers != 0;
        cp.op_offload = gpu_layers != 0;
        cp.abort_callback = abort_decode;
        cp.abort_callback_data = nullptr;
        context = p_llama_init_from_model(model, cp);
        if (!context) throw std::runtime_error("Native runtime could not allocate the model context.");
        vocab = p_llama_model_get_vocab(model);
        context_size = n_ctx; cancelled.store(false); n_past = 0;
        return 0;
    } catch (const std::exception & e) { error_text = e.what(); pa_close(); return -1; }
}

API int pa_metadata(const char * key, char * output, int capacity) {
    if (!model) return -1;
    return p_llama_model_meta_val_str(model, key, output, capacity);
}

API int pa_vector(const float * data, int count, int first, int last) {
    if (!context) { error_text = "No resident model."; return -1; }
    if (data && (count != (pa_layers() - 1) * pa_hidden() || first < 1 || last >= pa_layers() || first > last)) {
        error_text = "Vector shape or layer indices do not match the resident model."; return -1;
    }
    int status = p_llama_set_adapter_cvec(context, data, count, pa_hidden(), first, last);
    if (status) { error_text = "Native control-vector update failed."; return -1; }
    p_llama_memory_clear(p_llama_get_memory(context), true);
    n_past = 0;
    cached_tokens.clear(); clear_prefixes();
    return 0;
}

API int pa_set_threads(int decode_threads, int batch_threads) {
    if (!context || decode_threads < 1 || decode_threads > 256 || batch_threads < 1 || batch_threads > 256) {
        error_text = "Invalid native thread configuration."; return -1;
    }
    p_llama_set_n_threads(context, decode_threads, batch_threads);
    return 0;
}

API int pa_save_prefix_slot(int slot) {
    if (slot < 0 || slot >= static_cast<int>(prefixes.size())) { error_text = "Invalid prefix cache slot."; return -1; }
    if (!context || cached_tokens.empty()) return 0;
    if (cancelled.load()) return -2;
    size_t size = p_llama_state_get_size(context);
    const size_t required = size + cached_tokens.size() * sizeof(llama_token);
    if (required > snapshot_budget) return 0;
    auto & target = prefixes[slot];
    if (target.tokens == cached_tokens && !target.state.empty()) { target.age = ++snapshot_age; return 1; }
    target = {};
    while (pa_prefix_cache_bytes() + required > snapshot_budget) {
        auto oldest = prefixes.end();
        for (auto item = prefixes.begin(); item != prefixes.end(); ++item)
            if (!item->state.empty() && (oldest == prefixes.end() || item->age < oldest->age)) oldest = item;
        if (oldest == prefixes.end()) break;
        *oldest = {};
    }
    target.state.resize(size);
    if (p_llama_state_get_data(context, target.state.data(), size) != size) {
        target = {}; error_text = "Could not snapshot the exact prompt state."; return -1;
    }
    if (cancelled.load()) { target = {}; return -2; }
    target.tokens = cached_tokens;
    target.age = ++snapshot_age;
    return 1;
}

API int pa_save_prefix() { return pa_save_prefix_slot(0); }

static int begin(const char * prompt, int length, float temperature, float top_p, int top_k, unsigned int seed, const char * grammar) {
    try {
        if (!context) throw std::runtime_error("No resident model.");
        int count = -p_llama_tokenize(vocab, prompt, length, nullptr, 0, true, true);
        if (count < 1 || count >= context_size - 1) throw std::runtime_error("Prompt exceeds the local context window; clear or shorten the conversation.");
        std::vector<llama_token> tokens(count);
        if (p_llama_tokenize(vocab, prompt, length, tokens.data(), count, true, true) != count)
            throw std::runtime_error("Native prompt tokenization failed.");
        auto matches = [&](const std::vector<llama_token> & prefix) {
            return !prefix.empty() && prefix.size() <= tokens.size()
                   && std::equal(prefix.begin(), prefix.end(), tokens.begin());
        };
        PrefixSnapshot * best = nullptr;
        for (auto & item : prefixes)
            if (!item.state.empty() && matches(item.tokens) && (!best || item.tokens.size() > best->tokens.size())) best = &item;
        if (!matches(cached_tokens) || (best && best->tokens.size() > cached_tokens.size())) {
            if (best) {
                if (p_llama_state_set_data(context, best->state.data(), best->state.size()) != best->state.size()) {
                    cached_tokens.clear(); clear_prefixes();
                    p_llama_memory_clear(p_llama_get_memory(context), true);
                    throw std::runtime_error("Could not restore the exact prompt state.");
                }
                cached_tokens = best->tokens;
                best->age = ++snapshot_age;
            } else {
                p_llama_memory_clear(p_llama_get_memory(context), true);
                cached_tokens.clear();
            }
        }
        n_past = static_cast<int>(cached_tokens.size());
        reused_tokens = n_past;
        if (sampler) p_llama_sampler_free(sampler);
        if (greedy_grammar) { p_llama_sampler_free(greedy_grammar); greedy_grammar = nullptr; }
        sampler = p_llama_sampler_chain_init(p_llama_sampler_chain_default_params());
        if (grammar && *grammar) {
            auto constrained = p_llama_sampler_init_grammar(vocab, grammar, "root");
            if (!constrained) throw std::runtime_error("The fixed planner grammar could not be initialized.");
            // Filter illegal tokens before greedy/probability selection. The
            // chain accepts each sampled token, advancing its grammar state.
            if (temperature <= 0) greedy_grammar = constrained;
            else p_llama_sampler_chain_add(sampler, constrained);
        }
        if (temperature <= 0) p_llama_sampler_chain_add(sampler, p_llama_sampler_init_greedy());
        else {
            p_llama_sampler_chain_add(sampler, p_llama_sampler_init_top_k(top_k));
            p_llama_sampler_chain_add(sampler, p_llama_sampler_init_top_p(top_p, 1));
            p_llama_sampler_chain_add(sampler, p_llama_sampler_init_temp(temperature));
            p_llama_sampler_chain_add(sampler, p_llama_sampler_init_dist(seed));
        }
        for (int offset = n_past; offset < count; offset += prefill_batch) {
            if (cancelled.load()) { cached_tokens.clear(); return -2; }
            int size = (count - offset < prefill_batch) ? count - offset : prefill_batch;
            auto batch = p_llama_batch_get_one(tokens.data() + offset, size);
            int status = p_llama_decode(context, batch);
            if (cancelled.load()) { cached_tokens.clear(); return -2; }
            if (status) { cached_tokens.clear(); throw std::runtime_error("Native prompt evaluation failed (code " + std::to_string(status) + ")."); }
            n_past += size;
        }
        cached_tokens = tokens;
        return count;
    } catch (const std::exception & e) { error_text = e.what(); return -1; }
}

API int pa_begin(const char * prompt, int length, float temperature, float top_p, int top_k, unsigned int seed) {
    return begin(prompt, length, temperature, top_p, top_k, seed, nullptr);
}

API int pa_begin_grammar(const char * prompt, int length, float temperature, float top_p, int top_k, unsigned int seed, const char * grammar) {
    if (!grammar || !*grammar) { error_text = "Planner grammar is required."; return -1; }
    return begin(prompt, length, temperature, top_p, top_k, seed, grammar);
}

// Exact greedy constrained sampling. Any valid token in the sorted highest-k
// logits dominates every excluded token. If none is valid, expand up to the full
// vocabulary. apply() filters candidates; only accept() advances grammar state.
// Ties retain the full-vocabulary greedy sampler's lowest-token-ID behavior.
static llama_token sample_greedy_grammar() {
    const float * logits = p_llama_get_logits_ith(context, -1);
    const int count = p_llama_vocab_n_tokens(vocab);
    if (!logits || count <= 0) { error_text = "No logits available for constrained sampling."; return -1; }
    std::vector<llama_token_data> candidates(count);
    for (int i = 0; i < count; ++i) candidates[i] = {i, logits[i], 0.0f};
    auto order = [](const llama_token_data & a, const llama_token_data & b) {
        // Invalid logits cannot win. Keep ordering total even with NaNs.
        if (std::isnan(a.logit)) return !std::isnan(b.logit) ? false : a.id < b.id;
        if (std::isnan(b.logit)) return true;
        return a.logit == b.logit ? a.id < b.id : a.logit > b.logit;
    };
    for (int k = std::min(64, count);; k = std::min(k * 4, count)) {
        if (cancelled.load()) return -2;
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(), order);
        std::vector<llama_token_data> shortlist(candidates.begin(), candidates.begin() + k);
        llama_token_data_array data = {shortlist.data(), shortlist.size(), -1, true};
        p_llama_sampler_apply(greedy_grammar, &data);
        for (size_t i = 0; i < data.size; ++i) {
            if (!std::isfinite(data.data[i].logit)) continue;
            const auto token = data.data[i].id;
            p_llama_sampler_accept(greedy_grammar, token);
            p_llama_sampler_accept(sampler, token);
            return token;
        }
        if (k == count) { error_text = "No token satisfies the fixed grammar."; return -1; }
    }
}

// Returns byte count, 0 at end of generation, -2 if cancelled, -3 at context limit.
API int pa_next(char * output, int capacity) {
    if (cancelled.load()) return -2;
    if (n_past >= context_size - 1) return -3;
    llama_token token;
    try {
        token = greedy_grammar ? sample_greedy_grammar() : p_llama_sampler_sample(sampler, context, -1);
    } catch (const std::exception & e) { error_text = e.what(); return -1; }
    if (token < 0) return token;
    if (p_llama_vocab_is_eog(vocab, token)) return 0;
    int count = p_llama_token_to_piece(vocab, token, output, capacity, 0, true);
    if (count < 0) { error_text = "Native token exceeded the output buffer."; return -1; }
    auto batch = p_llama_batch_get_one(&token, 1);
    int status = p_llama_decode(context, batch);
    if (cancelled.load()) { cached_tokens.clear(); return -2; }
    if (status) { cached_tokens.clear(); error_text = "Native token decode failed (code " + std::to_string(status) + ")."; return -1; }
    ++n_past;
    cached_tokens.push_back(token);
    return count;
}
