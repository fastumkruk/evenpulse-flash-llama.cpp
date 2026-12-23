#include "models.h"

// EvenPulse-Flash: nanochat-derived MoE with relu^2 experts, sigmoid router with
// aux-loss-free selection bias, value embeddings (ResFormer), input smear,
// per-layer residual scalars, mid-trunk backout and logit softcap.

void llama_model_evenpulse_flash::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    const int n_layer = hparams.n_layer_all;

    resid_lambdas.fill(1.0f);
    x0_lambdas.fill(0.0f);
    ml.get_key_or_arr(LLM_KV_EVENPULSE_RESID_LAMBDAS, resid_lambdas, n_layer, true);
    ml.get_key_or_arr(LLM_KV_EVENPULSE_X0_LAMBDAS,    x0_lambdas,    n_layer, true);
    ml.get_key(LLM_KV_EVENPULSE_SMEAR_LAMBDA,   smear_lambda);
    ml.get_key(LLM_KV_EVENPULSE_BACKOUT_LAMBDA, backout_lambda);
    ml.get_key(LLM_KV_EVENPULSE_BACKOUT_LAYER, (uint32_t &) backout_layer);

    hparams.relu_clamp = 250.0f;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_evenpulse_flash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, 0);

    smear_gate = create_tensor(tn(LLM_TENSOR_SMEAR_GATE, "weight"), {24, 1}, 0);

    const int64_t n_ff_exp = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT_EP, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.ffn_gate_inp   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,   "weight", i), {n_embd,  n_expert},        0);
        layer.ffn_up_exps    = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,    "weight", i), {n_embd,  n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,  "weight", i), {n_ff_exp, n_embd,  n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "weight", i), {n_expert}, 0);

        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff,   n_embd}, 0);

        if (has_ve(i)) {
            layer.attn_ve      = create_tensor(tn(LLM_TENSOR_ATTN_VE,      "weight", i), {n_embd, n_vocab}, 0);
            layer.attn_ve_gate = create_tensor(tn(LLM_TENSOR_ATTN_VE_GATE, "weight", i), {12, n_head}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_evenpulse_flash::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_evenpulse_flash::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & evenpulse = static_cast<const llama_model_evenpulse_flash &>(model);

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    const float qk_scale = 1.44f / sqrtf(float(n_embd_head)); // two 1.2 factors folded into the score scale

    // token input (embeddings input is not supported)
    GGML_ASSERT(ubatch.token != nullptr && "evenpulse-flash requires token input");

    ggml_tensor * cur;

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    ggml_tensor * tokens = res->t_inp_tokens;

    cur = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "embd_norm", -1);

    // smear: mix the previous token's normalized embedding into the current one
    if (n_tokens > 1 && evenpulse.smear_lambda != 0.0f) {
        ggml_tensor * gate = ggml_mul_mat(ctx0, evenpulse.smear_gate,
                ggml_view_2d(ctx0, cur, 24, n_tokens, cur->nb[1], 0)); // [1, n_tokens]
        gate = ggml_sigmoid(ctx0, gate);
        gate = ggml_scale(ctx0, gate, evenpulse.smear_lambda);

        ggml_tensor * zeros = ggml_scale(ctx0, ggml_view_2d(ctx0, cur, n_embd, 1, cur->nb[1], 0), 0.0f);
        ggml_tensor * prev  = ggml_concat(ctx0, zeros, ggml_view_2d(ctx0, cur, n_embd, n_tokens - 1, cur->nb[1], 0), 1);

        cur = ggml_add(ctx0, cur, ggml_mul(ctx0, prev, gate));
        cb(cur, "smear", -1);
    }

    ggml_tensor * x0        = cur;
    ggml_tensor * x_backout = nullptr;

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        cur = ggml_add(ctx0,
                ggml_scale(ctx0, cur, evenpulse.resid_lambdas[il]),
                ggml_scale(ctx0, x0,  evenpulse.x0_lambdas[il]));

        res->t_layer_inp[il] = cur;

        ggml_tensor * inpSA = cur;

        cur = build_norm(cur, nullptr, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * gate12 = ggml_view_2d(ctx0, cur, 12, n_tokens, cur->nb[1], 0);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);

            // value embeddings: mix into V with an input-dependent gate per head
            if (evenpulse.has_ve(il)) {
                ggml_tensor * ve = ggml_get_rows(ctx0, model.layers[il].attn_ve, tokens);
                ve = ggml_reshape_3d(ctx0, ve, n_embd_head, n_head, n_tokens);

                ggml_tensor * ve_gate = ggml_mul_mat(ctx0, model.layers[il].attn_ve_gate, gate12); // [n_head, n_tokens]
                ve_gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, ve_gate), 3.0f);
                ve_gate = ggml_reshape_3d(ctx0, ve_gate, 1, n_head, n_tokens);

                Vcur = ggml_add(ctx0, Vcur, ggml_mul(ctx0, ve, ve_gate));
            }

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            Qcur = build_norm(Qcur, nullptr, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, nullptr, nullptr, LLM_NORM_RMS, il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, qk_scale, il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, nullptr, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // router: clamp the logits before the sigmoid, bias selects, gates are normalized sigmoid scores
        ggml_tensor * logits = ggml_clamp(ctx0, build_lora_mm(model.layers[il].ffn_gate_inp, cur), -10.0f, 10.0f);
        cb(logits, "ffn_moe_logits_clamped", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                nullptr,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_RELU_SQR, true, 1.0f,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                il, logits);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * shared = build_ffn(cur,
                model.layers[il].ffn_up_shexp,   NULL,
                NULL,                            NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
        cb(shared, "ffn_shared_out", il);

        cur = ggml_clamp(ctx0, ggml_add(ctx0, moe_out, shared), -60000.0f, 60000.0f);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        if (il == evenpulse.backout_layer) {
            x_backout = cur;
        }

        inpL = cur;
    }
    cur = inpL;

    if (x_backout != nullptr) {
        if (cur->ne[1] != x_backout->ne[1] && inp_out_ids != nullptr) {
            x_backout = ggml_get_rows(ctx0, x_backout, inp_out_ids);
        }
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x_backout, -evenpulse.backout_lambda));
    }

    cur = build_norm(cur, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    // logit softcap
    cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f / 15.0f)), 15.0f);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
