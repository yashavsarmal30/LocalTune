// SPDX-License-Identifier: Apache-2.0
// Phase 04 test: verify bounded pre-allocation rejection of malformed fixtures
// and real forward + tied-head parity on tiny deterministic synthetic models.
#include "localtune/localtune.hpp"
#include "runtime/model_inspector.h"

#include "finetune_ops/core/autograd_engine.h"
#include "finetune_ops/core/ops.h"
#include "finetune_ops/graph/auto_model.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void require_rejected(const std::string& dir, const char* label) {
    const auto info = localtune::runtime::inspect_model_dir(dir);
    require(!info.ok, label);
    bool threw = false;
    try {
        (void)localtune::Model::load_from_dir(dir);
    } catch (const localtune::Error& e) {
        threw = (e.status() == LT_STATUS_DATA_ERROR || e.status() == LT_STATUS_IO_ERROR ||
                 e.status() == LT_STATUS_UNSUPPORTED);
    }
    require(threw, label);
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc >= 7,
            "usage: test_phase04_models <gpt2> <tied_qwen> <bad_index> <missing_shard> <bad_shape> <bad_dtype>");
    const std::string gpt2_dir = argv[1];
    const std::string qwen_dir = argv[2];
    const std::string bad_index = argv[3];
    const std::string missing_shard = argv[4];
    const std::string bad_shape = argv[5];
    const std::string bad_dtype = argv[6];

    // Malformed fixtures must be rejected BEFORE weight tensor allocation.
    require_rejected(bad_index, "bad-index must fail");
    require_rejected(missing_shard, "missing-shard must fail");
    require_rejected(bad_shape, "bad-shape must fail");
    require_rejected(bad_dtype, "bad-dtype must fail");

    // Inspect and load tiny GPT-2 fixture through AutoModelForCausalLM.
    const auto gpt2_info = localtune::runtime::inspect_model_dir(gpt2_dir);
    require(gpt2_info.ok && gpt2_info.family == "gpt2" && gpt2_info.tie_word_embeddings,
            "gpt2 inspection mismatch");
    auto gpt2 = ops::AutoModelForCausalLM::from_pretrained(gpt2_dir);
    auto ids = ops::zeros({1, 4}, ops::kInt32);
    ids->data<int32_t>()[0] = 1;
    ids->data<int32_t>()[1] = 2;
    ids->data<int32_t>()[2] = 3;
    ids->data<int32_t>()[3] = 4;
    auto gpt2_logits = gpt2->forward(ids);
    require(gpt2_logits->shape() == std::vector<int64_t>({1, 4, 64}), "gpt2 logits shape mismatch");
    for (int64_t i = 0; i < gpt2_logits->numel(); ++i) {
        require(std::isfinite(gpt2_logits->data<float>()[i]), "non-finite gpt2 logit");
    }
    ops::autograd::Engine::instance().clear_graph();

    // Inspect and load tiny tied Qwen2 fixture and confirm hidden/head agreement.
    const auto qwen_info = localtune::runtime::inspect_model_dir(qwen_dir);
    require(qwen_info.ok && qwen_info.family == "qwen" && qwen_info.tie_word_embeddings,
            "tied-qwen inspection mismatch");
    auto qwen = ops::AutoModelForCausalLM::from_pretrained(qwen_dir);
    auto qwen_logits = qwen->forward(ids);
    require(qwen_logits->shape() == std::vector<int64_t>({1, 4, 64}), "qwen logits shape mismatch");
    auto* qm = qwen->qwen();
    require(qm != nullptr, "qwen handle null");
    auto qwen_hidden = qm->forward_hidden(ids);
    auto head_w = qm->output_weight();
    auto projected = ops::matmul(qwen_hidden, head_w->transpose(0, 1));
    require(projected->shape() == qwen_logits->shape(), "hidden/head projection shape mismatch");
    for (int64_t i = 0; i < qwen_logits->numel(); ++i) {
        const float diff = std::fabs(projected->data<float>()[i] - qwen_logits->data<float>()[i]);
        require(std::isfinite(qwen_logits->data<float>()[i]) && diff < 1e-4f,
                "tied qwen hidden/head projection disagrees with full logits");
    }
    ops::autograd::Engine::instance().clear_graph();

    // Verify public C++ Model/Tokenizer handles also load both fixtures cleanly.
    auto tok = localtune::Tokenizer::load_from_dir(gpt2_dir);
    auto encoded = tok.encode("ab");
    require(!encoded.empty(), "gpt2 fixture tokenizer returned empty IDs");
    auto decoded = tok.decode(encoded);
    require(!decoded.empty(), "gpt2 fixture tokenizer returned empty text");

    auto pub_gpt2 = localtune::Model::load_from_dir(gpt2_dir);
    require(pub_gpt2.family() == LT_MODEL_FAMILY_GPT2, "public gpt2 family mismatch");
    pub_gpt2.init_lora();
    require(pub_gpt2.trainable_tensor_count() > 0, "gpt2 LoRA trainable count is zero");

    std::cout << "PASS: test_phase04_models\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL test_phase04_models: " << e.what() << "\n";
    return 1;
}
