// SPDX-License-Identifier: Apache-2.0
// LocalTune synthetic smoke test (2026-12-30) for LlamaConfig, LlamaKeyMapper,
// LlamaModel forward/backward with Llama-3 RoPE scaling, untied lm_head, and LoRA.

#include "llama_model.h"
#include "safetensors_loader.h"
#include "../core/lm_loss.h"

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
    std::ofstream f(path);
    if (!f.is_open()) {
        throw std::runtime_error("Failed to open test file: " + path.string());
    }
    f << content;
}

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
                const float phase = static_cast<float>((p_idx * 17 + i) + 1);
                data[i] = 0.05f * std::sin(phase * 0.37f);
            }
        }
    }
}

void check_all_finite(const ops::TensorPtr& tensor, const std::string& label) {
    require(tensor != nullptr, label + " is null");
    const float* data = tensor->data<float>();
    for (int64_t i = 0; i < tensor->numel(); ++i) {
        if (!std::isfinite(data[i])) {
            throw std::runtime_error(label + " contains non-finite value at index " +
                                     std::to_string(i));
        }
    }
}

void test_config_and_key_mapper() {
    const fs::path root = fs::temp_directory_path() / "localtune_llama_smoke";
    fs::remove_all(root);
    fs::create_directories(root);
    const fs::path cfg_path = root / "config.json";
    write_file(cfg_path, R"({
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
        "tie_word_embeddings": false,
        "attention_bias": false,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    })");

    const auto cfg = ops::LlamaConfig::from_pretrained(cfg_path.string());
    fs::remove_all(root);

    require(cfg.vocab_size == 32, "vocab_size mismatch");
    require(cfg.hidden_size == 8, "hidden_size mismatch");
    require(cfg.intermediate_size == 12, "intermediate_size mismatch");
    require(cfg.num_hidden_layers == 2, "num_hidden_layers mismatch");
    require(cfg.num_attention_heads == 2, "num_attention_heads mismatch");
    require(cfg.num_key_value_heads == 1, "num_key_value_heads mismatch");
    require(cfg.effective_head_dim() == 4, "effective_head_dim mismatch");
    require(!cfg.tie_word_embeddings, "tie_word_embeddings should be false");
    require(!cfg.attention_bias, "attention_bias should be false");
    require(cfg.uses_llama3_rope_scaling(), "Llama-3 rope scaling not enabled");
    require(cfg.rope_original_max_position_embeddings == 8192,
            "rope_original_max_position_embeddings mismatch");

    const auto untied_nobias =
        ops::LlamaKeyMapper::generate_llama_mapping(cfg.num_hidden_layers, false, false);
    require(untied_nobias.size() == 3 + 2 * 9, "untied no-bias Llama mapping size mismatch");
    require(untied_nobias.at("lm_head.weight") == "lm_head.weight",
            "untied Llama mapping missing lm_head.weight");
    require(untied_nobias.find("layers.0.self_attn.q_proj.bias") == untied_nobias.end(),
            "no-bias Llama mapping should omit q_proj.bias");

    const auto tied_bias =
        ops::LlamaKeyMapper::generate_llama_mapping(cfg.num_hidden_layers, true, true);
    require(tied_bias.size() == 2 + 2 * 13, "tied with-bias Llama mapping size mismatch");
    require(tied_bias.find("lm_head.weight") == tied_bias.end(),
            "tied Llama mapping should omit lm_head.weight");
    require(tied_bias.at("layers.0.self_attn.q_proj.bias") ==
                "model.layers.0.self_attn.q_proj.bias",
            "with-bias Llama mapping missing q_proj.bias");
}

void test_tiny_llama_forward_backward_and_lora() {
    ops::LlamaConfig cfg;
    cfg.vocab_size = 32;
    cfg.hidden_size = 8;
    cfg.intermediate_size = 12;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 64;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 500000.0f;
    cfg.hidden_act = "silu";
    cfg.tie_word_embeddings = false;
    cfg.attention_bias = false;
    cfg.has_rope_scaling = true;
    cfg.rope_scaling_type = "llama3";
    cfg.rope_scaling_factor = 8.0f;
    cfg.rope_low_freq_factor = 1.0f;
    cfg.rope_high_freq_factor = 4.0f;
    cfg.rope_original_max_position_embeddings = 8192;

    ops::LlamaModel model(cfg);
    auto base_params = model.parameters();
    // embed_tokens + final_norm + untied lm_head + 9 layer weights (no q/k/v/o bias)
    require(base_params.size() == 3 + 9, "unexpected tiny Llama base parameter count");
    fill_deterministic(base_params);

    const auto lm_head_for_loss = model.lm_head_weight_for_loss();
    require(lm_head_for_loss->shape() == std::vector<int64_t>({cfg.vocab_size, cfg.hidden_size}),
            "lm_head_weight_for_loss must have shape [V, H]");
    check_all_finite(lm_head_for_loss, "lm_head_weight_for_loss");

    int32_t ids[] = {1, 5, 11, 17};
    float mask[] = {1.0f, 1.0f, 1.0f, 1.0f};
    int32_t labels[] = {-100, 5, 11, 17};
    auto input_ids = std::make_shared<ops::Tensor>(
        std::vector<int64_t>{1, 4}, ids, ops::kInt32, ops::kCPU);
    auto attention_mask = std::make_shared<ops::Tensor>(
        std::vector<int64_t>{1, 4}, mask, ops::kFloat32, ops::kCPU);
    auto label_tensor = std::make_shared<ops::Tensor>(
        std::vector<int64_t>{1, 4}, labels, ops::kInt32, ops::kCPU);

    auto base_logits = model.forward(input_ids, attention_mask);
    require(base_logits->shape() == std::vector<int64_t>({1, 4, cfg.vocab_size}),
            "base logits shape mismatch");
    check_all_finite(base_logits, "base logits");

    model.init_lora(/*rank=*/2, /*alpha=*/4.0f, /*dropout=*/0.0f, /*qv_only=*/false, /*seed=*/7);
    model.freeze_base();

    for (const auto& p : base_params) {
        require(!p->requires_grad(), "frozen base parameter still requires_grad");
    }

    auto lora_params = model.get_lora_parameters();
    auto named_lora = model.named_lora_parameters();
    require(lora_params.size() == 8, "expected 8 LoRA tensors for 1 layer q/k/v/o");
    require(named_lora.size() == 8, "expected 8 named LoRA tensors for 1 layer q/k/v/o");

    auto lora_logits = model.forward(input_ids, attention_mask);
    check_all_finite(lora_logits, "lora logits");
    auto loss = ops::lm_cross_entropy(lora_logits, label_tensor, -100, "mean");
    check_all_finite(loss, "loss");

#ifdef USE_NEW_AUTOGRAD_ENGINE
    loss->backward();
    double grad_abs_sum = 0.0;
    for (const auto& p : lora_params) {
        const auto grad = p->grad();
        require(grad != nullptr, "missing gradient on Llama LoRA parameter");
        require(grad->shape() == p->shape(), "Llama LoRA gradient shape mismatch");
        check_all_finite(grad, "lora grad");
        const float* g = grad->data<float>();
        for (int64_t i = 0; i < grad->numel(); ++i) {
            grad_abs_sum += std::fabs(static_cast<double>(g[i]));
        }
    }
    require(grad_abs_sum > 0.0, "expected non-zero gradient on Llama LoRA parameters");
#endif
}

}  // namespace

int main() {
    test_config_and_key_mapper();
    test_tiny_llama_forward_backward_and_lora();
    std::cout << "Llama smoke test passed\n";
    return 0;
}
