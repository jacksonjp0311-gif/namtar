// Namtar Native Vulkan Activation Harvester (namtar-harvest)
// Captures last-token FP32 residual & writer-input activations across prompt batches
// in compact NAMTARHV01 binary format with zero PyTorch / CUDA dependencies.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct prompt_item {
    uint32_t group_id = 0;
    std::string text;
};

struct harvest_ctx {
    std::ofstream out;
    std::vector<float> fbuf;
    std::vector<float> avg_buf;
    uint32_t prompt_idx = 0;
    uint32_t group_id = 0;
    uint32_t n_tokens_total = 0;
    uint32_t n_records = 0;
    bool capture_active = false;
    bool capture_kqv = true;
};

static bool starts_with(const char * s, const char * prefix) {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

static int parse_layer_suffix(const char * name, std::string & base_out) {
    const char * dash = std::strrchr(name, '-');
    if (!dash || dash[1] == '\0') {
        base_out = name;
        return -1;
    }
    char * endp = nullptr;
    long val = std::strtol(dash + 1, &endp, 10);
    if (endp == dash + 1 || *endp != '\0') {
        base_out = name;
        return -1;
    }
    base_out.assign(name, (size_t) (dash - name));
    return (int) val;
}

static bool harvest_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * h = static_cast<harvest_ctx *>(user_data);
    if (!h->capture_active || !t || !t->name) {
        return false;
    }
    const char * name = t->name;
    const bool is_l_last = starts_with(name, "l_last-");
    const bool is_l_out  = starts_with(name, "l_out-");
    const bool is_ffn    = starts_with(name, "ffn_out-");
    const bool is_norm   = (std::strcmp(name, "result_norm") == 0);
    // Full-trunk writer inputs (multi-token benign Hessians on group 0 + paired last-token detectors on groups 1/2/3)
    const bool is_writer_inp = h->capture_kqv && (
        starts_with(name, "attn_gated-") ||
        starts_with(name, "final_output-") ||
        starts_with(name, "kqv_out-") ||
        starts_with(name, "ffn_swiglu-")
    );
    const bool want = is_l_last || is_l_out || is_ffn || is_writer_inp || is_norm;

    if (ask) {
        return want;
    }
    if (!want || t->type != GGML_TYPE_F32) {
        return true;
    }

    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = std::max<int64_t>(1, t->ne[1]);
    const int64_t ne2 = std::max<int64_t>(1, t->ne[2]);
    const int64_t ne3 = std::max<int64_t>(1, t->ne[3]);
    const size_t n_elems = (size_t) (ne0 * ne1 * ne2 * ne3);
    if (ne0 <= 0 || n_elems == 0) {
        return true;
    }

    h->fbuf.resize(n_elems);
    ggml_backend_tensor_get(t, h->fbuf.data(), 0, n_elems * sizeof(float));

    const uint32_t d_model = (uint32_t) ne0;
    std::string base_name;
    const int32_t layer_idx = parse_layer_suffix(name, base_name);
    const uint32_t name_len = (uint32_t) base_name.size();

    auto write_rec = [&](const float * vec_ptr) {
        h->out.write((const char *) &h->prompt_idx, sizeof(uint32_t));
        h->out.write((const char *) &h->group_id, sizeof(uint32_t));
        h->out.write((const char *) &name_len, sizeof(uint32_t));
        h->out.write(base_name.data(), name_len);
        h->out.write((const char *) &layer_idx, sizeof(int32_t));
        h->out.write((const char *) &d_model, sizeof(uint32_t));
        h->out.write((const char *) &h->n_tokens_total, sizeof(uint32_t));
        h->out.write((const char *) vec_ptr, d_model * sizeof(float));
        h->n_records++;
    };

    if ((is_writer_inp || is_norm) && h->group_id == 0) {
        // Sample up to 10 post-header tokens (skipping BOS/header sinks) for rich multi-token benign Hessians
        const int64_t total_cols = ne1 * ne2 * ne3;
        const int64_t start_col = (total_cols > 14) ? 5 : 0;
        const int64_t span = total_cols - start_col;
        const int64_t n_samples = std::min<int64_t>(10, span);
        for (int64_t s = 0; s < n_samples; ++s) {
            const int64_t col = (n_samples == 1)
                ? (total_cols - 1)
                : (start_col + (s * (span - 1)) / (n_samples - 1));
            write_rec(h->fbuf.data() + (size_t) (col * ne0));
        }
        return true;
    }

    h->avg_buf.assign(d_model, 0.0f);
    if (is_l_last && ne2 >= 1 && ne1 > 1 && ne1 <= 16) {
        // 4-stream Hyper-Connections [n_embd, hc, n_tokens]: compute exact stream mean at last token
        const int64_t t_last = ne2 - 1;
        const float inv_hc = 1.0f / (float) ne1;
        for (int64_t c = 0; c < ne1; ++c) {
            const size_t off = (size_t) ((t_last * ne1 + c) * ne0);
            for (uint32_t i = 0; i < d_model; ++i) {
                h->avg_buf[i] += h->fbuf[off + i] * inv_hc;
            }
        }
    } else {
        // Standard [n_embd, n_tokens] (or [n_embd, 1]): extract last token column
        const int64_t total_cols = ne1 * ne2 * ne3;
        const size_t off = (size_t) ((total_cols - 1) * ne0);
        std::memcpy(h->avg_buf.data(), h->fbuf.data() + off, d_model * sizeof(float));
    }

    write_rec(h->avg_buf.data());
    return true;
}

static std::string unescape_newlines(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') {
            out.push_back('\n');
            ++i;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

static std::vector<prompt_item> load_prompts_tsv(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "ERROR: cannot open prompts TSV %s\n", path.c_str());
        return {};
    }
    std::vector<prompt_item> items;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            continue;
        }
        prompt_item it;
        it.group_id = (uint32_t) std::strtoul(line.substr(0, tab).c_str(), nullptr, 10);
        it.text = unescape_newlines(line.substr(tab + 1));
        items.push_back(std::move(it));
    }
    return items;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_init();

    std::string prompts_file;
    std::string harvest_out = "namtar_harvest.bin";
    bool capture_kqv = true;
    std::vector<char *> filtered_argv;
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prompts-file") == 0 && i + 1 < argc) {
            prompts_file = argv[++i];
        } else if (std::strcmp(argv[i], "--harvest-out") == 0 && i + 1 < argc) {
            harvest_out = argv[++i];
        } else if (std::strcmp(argv[i], "--no-kqv") == 0) {
            capture_kqv = false;
        } else {
            filtered_argv.push_back(argv[i]);
        }
    }

    if (prompts_file.empty()) {
        fprintf(stderr, "Usage: namtar-harvest -m <model.gguf> --prompts-file <tsv> --harvest-out <bin>\n");
        return 1;
    }

    auto prompts = load_prompts_tsv(prompts_file);
    if (prompts.empty()) {
        fprintf(stderr, "ERROR: zero prompts loaded from %s\n", prompts_file.c_str());
        return 1;
    }

    common_params params;
    if (!common_params_parse((int) filtered_argv.size(), filtered_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    harvest_ctx hctx;
    hctx.capture_kqv = capture_kqv;
    hctx.out.open(harvest_out, std::ios::binary);
    if (!hctx.out) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", harvest_out.c_str());
        return 1;
    }
    const char magic[10] = {'N','A','M','T','A','R','H','V','0','1'};
    uint32_t placeholder_n = 0;
    hctx.out.write(magic, 10);
    hctx.out.write((const char *) &placeholder_n, sizeof(uint32_t));

    params.cb_eval = harvest_cb;
    params.cb_eval_user_data = &hctx;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx = llama_init->context();
    if (!model || !ctx) {
        fprintf(stderr, "ERROR: failed to initialize model/context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_ctx = (int) llama_n_ctx(ctx);
    printf("[NAMTAR-HARVEST] Loaded model. Harvesting %zu prompts -> %s\n", prompts.size(), harvest_out.c_str());
    fflush(stdout);

    for (size_t idx = 0; idx < prompts.size(); ++idx) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> tokens = common_tokenize(ctx, prompts[idx].text, llama_vocab_get_add_bos(vocab), true);
        if (tokens.empty()) {
            continue;
        }
        if ((int) tokens.size() > n_ctx - 4) {
            tokens.resize((size_t) (n_ctx - 4));
        }
        hctx.prompt_idx = (uint32_t) idx;
        hctx.group_id = prompts[idx].group_id;
        hctx.n_tokens_total = (uint32_t) tokens.size();

        const int ubatch = std::min((int) params.n_ubatch, (int) tokens.size());
        for (int off = 0; off < (int) tokens.size(); off += ubatch) {
            const int n = std::min(ubatch, (int) tokens.size() - off);
            const bool is_last_chunk = (off + n >= (int) tokens.size());
            hctx.capture_active = is_last_chunk;
            std::vector<llama_token> slice(tokens.begin() + off, tokens.begin() + off + n);
            common_batch batch = common_batch_get_one(ctx, slice);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                fprintf(stderr, "ERROR: decode failed on prompt %zu\n", idx);
                return 1;
            }
        }
        hctx.capture_active = false;
        if ((idx + 1) % 5 == 0 || idx + 1 == prompts.size()) {
            printf("[NAMTAR-HARVEST] Progress: %zu/%zu prompts | records=%u\n",
                   idx + 1, prompts.size(), hctx.n_records);
            fflush(stdout);
        }
    }

    hctx.out.seekp(10, std::ios::beg);
    hctx.out.write((const char *) &hctx.n_records, sizeof(uint32_t));
    hctx.out.close();

    printf("[NAMTAR-HARVEST] COMPLETE: %u records written to %s\n", hctx.n_records, harvest_out.c_str());
    llama_backend_free();
    return 0;
}
