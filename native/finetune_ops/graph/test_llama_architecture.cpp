// SPDX-License-Identifier: Apache-2.0
// Self-contained unit test for LlamaConfig, LlamaModel (untied & tied),
// LlamaKeyMapper, ModelFamily::Llama registry dispatch, and 9-arg Llama-3 RoPE.

#include "llama_model.h"
#include "model_family_adapter.h"
#include "model_registry.h"
#include "safetensors_loader.h"
#include "../core/autograd_engine.h"
#include "../core/lm_loss.h"
#include "../core/ops.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void write_file(const fs::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open test file: " + path.string());
    }
    out << content;
    out.close();
    require(out.good(), "Failed to write test file: " + path.string());
}

fs::path make_temp_dir(const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / ("localtune_llama_arch_" + name);
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    return dir;
}

class TempDirGuard {
public:
    explicit TempDirGuard(std::string name) : path_(make_temp_dir(name)) {}
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

void fill_deterministic(const std::vector<ops::TensorPtr>& params) {
    for (size_t p_idx = 0; p_idx < params.size(); ++p_idx) {
        const auto& param = params[p_idx];
        require(param != nullptr && param->dtype() == ops::kFloat32,
                "Expected non-null float32 Llama parameter");
        float* data = param->data<float>();
        const int64_t n = param->numel();
        if (param->ndim() == 1) {
            for (int64_t i = 0; i < n; ++i) {
                data[i] = 1.0f;
            }
        } else {
            for (int64_t i = 0; i < n; ++i) {
                const float phase = static_cast<float>(p_idx * 19 + i + 1);
                data[i] = 0.04f * std::sin(phase * 0.37f);
            }
        }
    }
}

void check_all_finite(const ops::TensorPtr& tensor, const std::string& label) {
    require(tensor != nullptr, label + " is null");
    const float* data = tensor->data<float>();
    for (int64_t i = 0; i < tensor->numel(); ++i) {
        if (!std::isfinite(data[i])) {
            throw std::runtime_error(label + " has non-finite value at index " +
                                     std::to_string(i));
        }
    }
}

std::vector<std::vector<float>> snapshot_params(const std::vector<ops::TensorPtr>& params) {
    std::vector<std::vector<float>> snaps;
    snaps.reserve(params.size());
    for (const auto& p : params) {
        const float* data = p->data<float>();
        snaps.emplace_back(data, data + p->numel());
    }
    return snaps;
}

void verify_base_invariant(const std::vector<ops::TensorPtr>& params,
                           const std::vector<std::vector<float>>& before,
                           const std::string& label) {
    require(params.size() == before.size(), label + ": parameter count changed");
    for (size_t i = 0; i < params.size(); ++i) {
        require(!params[i]->requires_grad(), label + ": frozen base param requires_grad");
        require(params[i]->grad() == nullptr, label + ": frozen base param received gradient");
        const float* data = params[i]->data<float>();
        for (int64_t j = 0; j < params[i]->numel(); ++j) {
            if (data[j] != before[i][static_cast<size_t>(j)]) {
                throw std::runtime_error(label + ": frozen base param modified");
            }
        }
    }
}

void test_configs_key_mapper_and_registry() {
    TempDirGuard std_dir("std_cfg");
    const fs::path std_cfg_path = std_dir.path() / "config.json";
    write_file(std_cfg_path, R"({
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": true,
        "attention_bias": false
    })");

    const auto std_cfg = ops::LlamaConfig::from_pretrained(std_cfg_path.string());
    require(std_cfg.vocab_size == 64, "std vocab_size mismatch");
    require(std_cfg.hidden_size == 16, "std hidden_size mismatch");
    require(std_cfg.intermediate_size == 32, "std intermediate_size mismatch");
    require(std_cfg.num_hidden_layers == 2, "std num_hidden_layers mismatch");
    require(std_cfg.num_attention_heads == 4, "std num_attention_heads mismatch");
    require(std_cfg.num_key_value_heads == 2, "std num_key_value_heads mismatch");
    require(std_cfg.effective_head_dim() == 4, "std effective_head_dim mismatch");
    require(std_cfg.tie_word_embeddings, "std tie_word_embeddings should be true");
    require(!std_cfg.attention_bias, "std attention_bias should be false");
    require(!std_cfg.has_rope_scaling, "std config should not have rope_scaling");
    require(!std_cfg.uses_llama3_rope_scaling(), "std config should not use llama3 scaling");

    TempDirGuard l3_dir("llama3_cfg");
    const fs::path l3_cfg_path = l3_dir.path() / "config.json";
    write_file(l3_cfg_path, R"({
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_act": "silu",
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    })");

    const auto l3_cfg = ops::LlamaConfig::from_pretrained(l3_cfg_path.string());
    require(!l3_cfg.tie_word_embeddings, "llama3 tie_word_embeddings default should be false");
    require(!l3_cfg.attention_bias, "llama3 attention_bias default should be false");
    require(l3_cfg.has_rope_scaling, "llama3 has_rope_scaling should be true");
    require(l3_cfg.uses_llama3_rope_scaling(), "llama3 uses_llama3_rope_scaling should be true");
    require(std::fabs(l3_cfg.rope_scaling_factor - 8.0f) < 1e-6f, "llama3 factor mismatch");
    require(std::fabs(l3_cfg.rope_low_freq_factor - 1.0f) < 1e-6f, "llama3 low_freq mismatch");
    require(std::fabs(l3_cfg.rope_high_freq_factor - 4.0f) < 1e-6f, "llama3 high_freq mismatch");
    require(l3_cfg.rope_original_max_position_embeddings == 8192,
            "llama3 original_max_position_embeddings mismatch");

    // KeyMapper checks: untied no-bias and tied with-bias.
    const auto untied_nobias = ops::LlamaKeyMapper::generate_llama_mapping(2, false, false);
    require(untied_nobias.size() == 3 + 2 * 9, "untied no-bias mapping size mismatch");
    require(untied_nobias.at("embed_tokens.weight") == "model.embed_tokens.weight",
            "embed_tokens mapping mismatch");
    require(untied_nobias.at("final_norm.weight") == "model.norm.weight",
            "final_norm mapping mismatch");
    require(untied_nobias.at("lm_head.weight") == "lm_head.weight",
            "untied lm_head mapping mismatch");
    require(untied_nobias.at("layers.1.input_norm.weight") == "model.layers.1.input_layernorm.weight",
            "input_norm mapping mismatch");
    require(untied_nobias.find("layers.0.self_attn.q_proj.bias") == untied_nobias.end(),
            "no-bias mapping unexpectedly included q_proj.bias");

    const auto tied_bias = ops::LlamaKeyMapper::generate_llama_mapping(2, true, true);
    require(tied_bias.size() == 2 + 2 * 13, "tied with-bias mapping size mismatch");
    require(tied_bias.find("lm_head.weight") == tied_bias.end(),
            "tied mapping unexpectedly included lm_head.weight");
    require(tied_bias.at("layers.0.self_attn.q_proj.bias") ==
                "model.layers.0.self_attn.q_proj.bias",
            "with-bias mapping missing q_proj.bias");
    require(tied_bias.at("layers.1.self_attn.o_proj.bias") ==
                "model.layers.1.self_attn.o_proj.bias",
            "with-bias mapping missing o_proj.bias");

    // Registry lookup checks.
    const auto spec = ops::ModelRegistry::inspect_pretrained(l3_dir.path().string());
    require(spec.family == ops::ModelFamily::Llama, "registry family mismatch");
    require(ops::ModelRegistry::infer_family(l3_dir.path().string()) == ops::ModelFamily::Llama,
            "infer_family mismatch");
    require(ops::to_string(spec.family) == "llama", "to_string(Llama) mismatch");
    require(!spec.tie_word_embeddings, "registry tie_word_embeddings default mismatch");
    require(spec.default_lora_targets ==
                std::vector<std::string>({"q_proj", "k_proj", "v_proj", "o_proj"}),
            "registry default_lora_targets mismatch");
    require(spec.capabilities.causal_lm_lora, "llama causal_lm_lora should be true");
    require(!spec.capabilities.standard_peft_adapter_io,
            "llama standard_peft_adapter_io should be false");
    require(!spec.capabilities.streamed_attention, "llama streamed_attention should be false");
    require(!spec.capabilities.activation_checkpointing,
            "llama activation_checkpointing should be false");
    require(!spec.capabilities.frozen_parameter_offload,
            "llama frozen_parameter_offload should be false");

    // Adapter load options must transpose HF weights without injecting low-precision substrings.
    ops::SafeTensorsLoadOptions base_opts;
    base_opts.preserve_low_precision_key_substrings.clear();
    const auto llama_opts = ops::load_options_for_family(ops::ModelFamily::Llama, base_opts, false);
    require(llama_opts.transpose_linear, "Llama load options must enable transpose_linear");
    require(llama_opts.preserve_low_precision_key_substrings.empty(),
            "Llama load options must not silently inject preserve_low_precision_key_substrings");
}

void exercise_llama_model(const ops::LlamaConfig& cfg, bool qv_only, const std::string& label) {
    ops::LlamaModel model(cfg);
    auto base_params = model.parameters();
    const size_t expected_base_count =
        (cfg.tie_word_embeddings ? 2u : 3u) +
        static_cast<size_t>(cfg.num_hidden_layers) * (cfg.attention_bias ? 13u : 9u);
    require(base_params.size() == expected_base_count, label + ": base parameter count mismatch");
    fill_deterministic(base_params);

    const auto lm_head_w = model.lm_head_weight_for_loss();
    require(lm_head_w->shape() == std::vector<int64_t>({cfg.vocab_size, cfg.hidden_size}),
            label + ": lm_head_weight_for_loss shape must be [V, H]");
    check_all_finite(lm_head_w, label + " lm_head_weight_for_loss");
    if (cfg.tie_word_embeddings) {
        require(lm_head_w.get() == model.embedding_weight().get(),
                label + ": tied lm_head_weight_for_loss must alias embedding weight");
        bool rejected = false;
        try {
            model.assign_weight("lm_head.weight", ops::zeros({cfg.hidden_size, cfg.vocab_size}));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, label + ": tied model must reject lm_head.weight assignment");
    }

    int32_t ids[] = {1, 4, 9, 15};
    float mask[] = {1.0f, 1.0f, 1.0f, 1.0f};
    int32_t labels[] = {-100, 4, 9, 15};
    auto input_ids = std::make_shared<ops::Tensor>(
        std::vector<int64_t>{1, 4}, ids, ops::kInt32, ops::kCPU);
    auto attention_mask = std::make_shared<ops::Tensor>(
        std::vector<int64_t>{1, 4}, mask, ops::kFloat32, ops::kCPU);
    auto label_tensor = std::make_shared<ops::Tensor>(
        std::vector<int64_t>{1, 4}, labels, ops::kInt32, ops::kCPU);

    auto hidden = model.forward_hidden(input_ids, attention_mask);
    require(hidden->shape() == std::vector<int64_t>({1, 4, cfg.hidden_size}),
            label + ": forward_hidden shape mismatch");
    check_all_finite(hidden, label + " forward_hidden");

    auto logits = model.forward(input_ids, attention_mask);
    require(logits->shape() == std::vector<int64_t>({1, 4, cfg.vocab_size}),
            label + ": forward logits shape mismatch");
    check_all_finite(logits, label + " forward logits");

    const auto head_from_hidden = model.lm_head(hidden);
    for (int64_t i = 0; i < logits->numel(); ++i) {
        require(std::fabs(logits->data<float>()[i] - head_from_hidden->data<float>()[i]) < 1e-5f,
                label + ": forward must match lm_head(forward_hidden)");
    }

#ifdef USE_NEW_AUTOGRAD_ENGINE
    ops::autograd::Engine::instance().clear_graph();
#endif

    model.init_lora(/*rank=*/2, /*alpha=*/4.0f, /*dropout=*/0.0f, qv_only, /*seed=*/11);
    model.freeze_base();
    const auto base_snapshot = snapshot_params(base_params);

    const size_t expected_lora =
        static_cast<size_t>(cfg.num_hidden_layers) * (qv_only ? 4u : 8u);
    auto lora_params = model.get_lora_parameters();
    auto named_lora = model.named_lora_parameters();
    require(lora_params.size() == expected_lora, label + ": LoRA tensor count mismatch");
    require(named_lora.size() == expected_lora, label + ": named LoRA count mismatch");

    auto lora_logits = model.forward(input_ids, attention_mask);
    check_all_finite(lora_logits, label + " lora_logits");
    auto loss = ops::lm_cross_entropy(lora_logits, label_tensor, -100, "mean");
    check_all_finite(loss, label + " loss");

#ifdef USE_NEW_AUTOGRAD_ENGINE
    loss->backward();
    verify_base_invariant(base_params, base_snapshot, label);

    double total_grad_abs = 0.0;
    double b_grad_abs = 0.0;
    for (const auto& [name, param] : named_lora) {
        const auto grad = param->grad();
        require(grad != nullptr, label + ": missing grad for " + name);
        require(grad->shape() == param->shape(), label + ": grad shape mismatch for " + name);
        check_all_finite(grad, label + " grad " + name);
        const float* g = grad->data<float>();
        double local_abs = 0.0;
        for (int64_t i = 0; i < grad->numel(); ++i) {
            local_abs += std::fabs(static_cast<double>(g[i]));
        }
        total_grad_abs += local_abs;
        if (name.find("lora_B") != std::string::npos) {
            b_grad_abs += local_abs;
        }
    }
    require(total_grad_abs > 0.0 && b_grad_abs > 0.0,
            label + ": expected non-zero LoRA gradients");
    ops::autograd::Engine::instance().clear_graph();
#else
    verify_base_invariant(base_params, base_snapshot, label);
#endif
}

void test_models() {
    ops::LlamaConfig untied_cfg;
    untied_cfg.vocab_size = 32;
    untied_cfg.hidden_size = 8;
    untied_cfg.intermediate_size = 12;
    untied_cfg.num_hidden_layers = 1;
    untied_cfg.num_attention_heads = 2;
    untied_cfg.num_key_value_heads = 1;
    untied_cfg.head_dim = 4;
    untied_cfg.max_position_embeddings = 64;
    untied_cfg.rms_norm_eps = 1e-5f;
    untied_cfg.rope_theta = 500000.0f;
    untied_cfg.hidden_act = "silu";
    untied_cfg.tie_word_embeddings = false;
    untied_cfg.attention_bias = false;
    untied_cfg.has_rope_scaling = true;
    untied_cfg.rope_scaling_type = "llama3";
    untied_cfg.rope_scaling_factor = 8.0f;
    untied_cfg.rope_low_freq_factor = 1.0f;
    untied_cfg.rope_high_freq_factor = 4.0f;
    untied_cfg.rope_original_max_position_embeddings = 8192;
    exercise_llama_model(untied_cfg, /*qv_only=*/false, "untied_llama3");

    ops::LlamaConfig tied_cfg = untied_cfg;
    tied_cfg.tie_word_embeddings = true;
    tied_cfg.attention_bias = true;
    tied_cfg.has_rope_scaling = false;
    tied_cfg.rope_scaling_type.clear();
    tied_cfg.rope_theta = 10000.0f;
    exercise_llama_model(tied_cfg, /*qv_only=*/true, "tied_bias_qv_only");
}

void test_rope_llama3_scaling() {
    constexpr int B = 1;
    constexpr int H = 2;
    constexpr int S = 4;
    constexpr int D = 8;
    constexpr float theta = 500000.0f;

    auto x = ops::zeros({B, H, S, D}, ops::kFloat32, ops::kCPU);
    float* x_data = x->data<float>();
    for (int64_t i = 0; i < x->numel(); ++i) {
        x_data[i] = 0.25f * std::sin(static_cast<float>(i + 1) * 0.43f) + 0.5f;
    }

    auto y_4arg = ops::apply_rope(x, S, D, theta);
    auto y_9arg_unscaled =
        ops::apply_rope(x, S, D, theta, false, 1.0f, 1.0f, 4.0f, 0);
    auto y_9arg_llama3 =
        ops::apply_rope(x, S, D, theta, true, 8.0f, 1.0f, 4.0f, 8192);

    check_all_finite(y_4arg, "rope 4-arg");
    check_all_finite(y_9arg_unscaled, "rope 9-arg unscaled");
    check_all_finite(y_9arg_llama3, "rope 9-arg llama3");

    // 4-arg overload and unscaled 9-arg overload must match identically.
    for (int64_t i = 0; i < y_4arg->numel(); ++i) {
        require(std::fabs(y_4arg->data<float>()[i] - y_9arg_unscaled->data<float>()[i]) < 1e-6f,
                "4-arg and unscaled 9-arg apply_rope diverged");
    }

    // For d=0, wavelen=2*pi < 8192/4=2048 so high-freq pair stays unscaled.
    // For d=3, wavelen=2*pi*500000^(6/8) > 8192 so low-freq pair is scaled and differs.
    const int64_t half_dim = D / 2;
    double low_freq_max_diff = 0.0;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int pos = 0; pos < S; ++pos) {
                const int64_t base =
                    (static_cast<int64_t>(b) * H * S + static_cast<int64_t>(h) * S + pos) * D;
                const float hi_diff =
                    std::fabs(y_9arg_llama3->data<float>()[base + 0] - y_4arg->data<float>()[base + 0]);
                const float hi_diff2 =
                    std::fabs(y_9arg_llama3->data<float>()[base + half_dim] -
                              y_4arg->data<float>()[base + half_dim]);
                require(hi_diff < 1e-5f && hi_diff2 < 1e-5f,
                        "Llama-3 RoPE unexpectedly altered high-frequency pair");
                if (pos > 0) {
                    const double lo_diff =
                        std::fabs(y_9arg_llama3->data<float>()[base + 3] -
                                  y_4arg->data<float>()[base + 3]);
                    if (lo_diff > low_freq_max_diff) {
                        low_freq_max_diff = lo_diff;
                    }
                }
            }
        }
    }
    require(low_freq_max_diff > 1e-4,
            "Llama-3 scaled RoPE did not differ from unscaled RoPE on low-frequency band");

    bool rejected = false;
    try {
        (void)ops::apply_rope(x, S, D, theta, true, 8.0f, 1.0f, 4.0f, 0);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "Invalid Llama-3 RoPE parameters were accepted");
}

}  // namespace

int main() {
    test_configs_key_mapper_and_registry();
    test_models();
    test_rope_llama3_scaling();
    std::cout << "PASS: test_llama_architecture\n";
    return 0;
}
