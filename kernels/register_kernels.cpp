// kernels/register_kernels.cpp
// ============================================================================
// KERNEL REGISTRATION - Connects kernels to Engine
// ============================================================================
// Diseño polimórfico: kernels seleccionados según dtype de tensores
//

#include "register_common.hpp"
#include "optype.hpp"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>

// Cada familia se registra en su fichero: memoria y MoE en register_memory_kernels.cpp,
// atención en register_attention_kernels.cpp, Qwen3.5/Qwen4 en register_qwen_kernels.cpp
// y FLUX.2 en register_flux2_kernels.cpp.

namespace helios {
namespace kernels {

// ============================================================================
// ELEMENTWISE KERNEL REGISTRATION
// ============================================================================

void register_elementwise_kernels(Engine& engine) {
    
    // ADD
    engine.register_kernel(op::ADD(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* a = ctx.in(0);
        TensorInfo* b = ctx.in(1);
        TensorInfo* c = ctx.output;
        
        if (!a || !b || !c) {
            throw std::runtime_error("ADD: missing tensors");
        }
        
        launch_add_fp16(
            as_fp16_const(a), as_fp16_const(b), as_fp16(c),
            a->numel(),
            ctx.stream
        );
    });
    
    // ADD_BIAS (broadcast 1D bias to 2D/3D tensor)
    engine.register_kernel(op::ADD_BIAS(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* bias = ctx.in(1);
        TensorInfo* output = ctx.output;
        
        if (!input || !bias || !output) {
            throw std::runtime_error("ADD_BIAS: missing tensors");
        }
        
        if (!input->ptr || !bias->ptr || !output->ptr) {
            throw std::runtime_error("ADD_BIAS: null GPU pointer");
        }
        
        size_t dim = bias->numel();
        size_t total = input->numel();
        size_t input_last_dim = input->shape.back();
        
        if (dim != input_last_dim) {
            throw std::runtime_error("ADD_BIAS: dim mismatch - bias=" + 
                std::to_string(dim) + " input_last_dim=" + std::to_string(input_last_dim));
        }
        
        launch_add_bias_fp16(
            as_fp16_const(input), as_fp16_const(bias), as_fp16(output),
            total, dim,
            ctx.stream
        );
    });
    
    // MUL
    engine.register_kernel(op::MUL(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* a = ctx.in(0);
        TensorInfo* b = ctx.in(1);
        TensorInfo* c = ctx.output;
        
        if (!a || !b || !c) {
            throw std::runtime_error("MUL: missing tensors");
        }
        
        launch_mul_fp16(
            as_fp16_const(a), as_fp16_const(b), as_fp16(c),
            a->numel(),
            ctx.stream
        );
    });

    // MUL_SCALAR_TENSOR — broadcast a learned [1] tensor over an activation.
    engine.register_kernel(op::MUL_SCALAR_TENSOR(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* scalar = ctx.in(1);
        TensorInfo* output = ctx.output;
        if (!input || !scalar || !output || scalar->numel() != 1) {
            throw std::runtime_error("MUL_SCALAR_TENSOR: expected input and scalar [1]");
        }
        launch_mul_scalar_tensor_fp16(
            as_fp16_const(input), as_fp16_const(scalar), as_fp16(output),
            input->numel(), ctx.stream
        );
    });
    
    // SCALE
    engine.register_kernel(op::SCALE(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* output = ctx.output;
        float scalar = cmd.get<float>("scalar", 1.0f);
        
        if (!input || !output) {
            throw std::runtime_error("SCALE: missing tensors");
        }
        
        launch_scale_fp16(
            as_fp16_const(input), as_fp16(output),
            scalar,
            input->numel(),
            ctx.stream
        );
    });
    
    // COPY
    engine.register_kernel(op::COPY(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* src = ctx.in(0);
        TensorInfo* dst = ctx.output;
        
        if (!src || !dst) {
            throw std::runtime_error("COPY: missing tensors");
        }
        
        launch_copy_fp16(
            as_fp16_const(src), as_fp16(dst),
            src->numel(),
            ctx.stream
        );
    });
}

// ============================================================================
// ACTIVATION KERNEL REGISTRATION
// ============================================================================

void register_activation_kernels(Engine& engine) {
    
    // SILU
    engine.register_kernel(op::SILU(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* output = ctx.output;
        
        if (!input || !output) {
            throw std::runtime_error("SILU: missing tensors");
        }
        
        launch_silu_fp16(
            as_fp16_const(input), as_fp16(output),
            input->numel(),
            ctx.stream
        );
    });
    
    // GELU
    engine.register_kernel(op::GELU(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* output = ctx.output;
        
        if (!input || !output) {
            throw std::runtime_error("GELU: missing tensors");
        }
        
        launch_gelu_fp16(
            as_fp16_const(input), as_fp16(output),
            input->numel(),
            ctx.stream
        );
    });

    engine.register_kernel(op::SOFTCAP(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* output = ctx.output;
        float cap = cmd.get<float>("cap", 0.0f);
        if (!input || !output || cap <= 0.0f) {
            throw std::runtime_error("SOFTCAP: missing tensors or non-positive cap");
        }
        launch_softcap_fp16(
            as_fp16_const(input), as_fp16(output), cap,
            input->numel(), ctx.stream
        );
    });
    
    // SILU_MUL — fused silu(gate) * up
    {
        engine.register_kernel(op::SILU_MUL(), [](ExecContext& ctx, const Command& cmd) {
            TensorInfo* gate = ctx.in(0);
            TensorInfo* up = ctx.in(1);
            TensorInfo* output = ctx.output;
            if (!gate || !up || !output) {
                throw std::runtime_error("SILU_MUL: missing tensors");
            }
            launch_silu_mul_fp16(
                as_fp16_const(gate), as_fp16_const(up), as_fp16(output),
                gate->numel(), ctx.stream
            );
        });
    }
    
    // GELU_MUL — fused gelu(gate) * up
    {
        engine.register_kernel(op::GELU_MUL(), [](ExecContext& ctx, const Command& cmd) {
            TensorInfo* gate = ctx.in(0);
            TensorInfo* up = ctx.in(1);
            TensorInfo* output = ctx.output;
            if (!gate || !up || !output) {
                throw std::runtime_error("GELU_MUL: missing tensors");
            }
            launch_gelu_mul_fp16(
                as_fp16_const(gate), as_fp16_const(up), as_fp16(output),
                gate->numel(), ctx.stream
            );
        });
    }
    
    // GELU_MUL_ROUNDED — gelu(gate) rounded to fp16, times up (or one packed segment of it)
    engine.register_kernel(op::GELU_MUL_ROUNDED(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* gate = ctx.in(0);
        TensorInfo* up = ctx.in(1);
        TensorInfo* output = ctx.output;
        const uint32_t dim = cmd.get<uint32_t>("dim", 0) ? cmd.get<uint32_t>("dim", 0)
                                                           : (gate ? uint32_t(gate->shape.back()) : 0u);
        const uint32_t layers = cmd.get<uint32_t>("layers", 1);
        const uint32_t layer = cmd.get<uint32_t>("layer", 0);
        if (!gate || !up || !output || dim == 0 || layers == 0 || layer >= layers ||
            gate->numel() % dim != 0 || output->numel() != gate->numel() ||
            up->numel() != gate->numel() * layers)
            throw std::runtime_error("GELU_MUL_ROUNDED: invalid tensors or dimensions");
        launch_gelu_mul_rounded_fp16(
            as_fp16_const(gate), as_fp16_const(up), as_fp16(output),
            int(gate->numel() / dim), int(dim), int(dim * layers), int(dim * layer), ctx.stream);
    });

    // SOFTMAX
    engine.register_kernel(op::SOFTMAX(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* output = ctx.output;
        
        if (!input || !output) {
            throw std::runtime_error("SOFTMAX: missing tensors");
        }
        
        int batch = 1;
        for (size_t i = 0; i < input->shape.size() - 1; i++) {
            batch *= input->shape[i];
        }
        int seq_len = input->shape.back();
        
        launch_softmax_fp16(
            as_fp16_const(input), as_fp16(output),
            batch, seq_len,
            ctx.stream
        );
    });
}

// ============================================================================
// NORMALIZATION KERNEL REGISTRATION
// ============================================================================

void register_norm_kernels(Engine& engine) {
    
    // RMSNORM
    engine.register_kernel(op::RMSNORM(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        const bool no_weight = cmd.get<bool>("no_weight", false);
        TensorInfo* weight = no_weight ? nullptr : ctx.in(1);
        TensorInfo* output = ctx.output;
        float eps = cmd.get<float>("eps", 1e-5f);
        
        if (!input || (!no_weight && !weight) || !output) {
            throw std::runtime_error("RMSNORM: missing tensors");
        }

        // "dim" explícito permite normalizar sub-filas (p.ej. QK-norm por-head:
        // tensor [1, H*HD] con peso [HD] → H filas de HD)
        int dim = (int)cmd.get<uint32_t>("dim", 0);
        if (dim == 0) dim = input->shape.back();
        int batch = input->numel() / dim;
        if (no_weight) {
            launch_rmsnorm_no_weight_fp16(
                as_fp16_const(input), as_fp16(output), batch, dim, eps,
                ctx.stream);
        } else {
            launch_rmsnorm_fp16(
                as_fp16_const(input), as_fp16_const(weight), as_fp16(output),
                batch, dim, eps, ctx.stream);
        }
    });
    

    // RMSNORM_RESIDUAL — post-norm + residual [+ layer_scalar] [+ next norm]
    engine.register_kernel(op::RMSNORM_RESIDUAL(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0);
        TensorInfo* w1 = ctx.in(1);
        TensorInfo* hidden = ctx.output;
        const float eps = cmd.get<float>("eps", 1e-5f);
        auto named = [&](const char* key) -> TensorInfo* {
            const std::string name = cmd.get<std::string>(key, "");
            if (name.empty()) return nullptr;
            TensorInfo* t = ctx.registry->get(name);
            if (!t) throw std::runtime_error(std::string("RMSNORM_RESIDUAL: missing ") + key + " " + name);
            return t;
        };
        TensorInfo* scalar = named("scalar");
        TensorInfo* normed = named("normed");
        TensorInfo* w2 = normed ? named("norm2_weight") : nullptr;
        if (!x || !w1 || !hidden || (normed && !w2)) throw std::runtime_error("RMSNORM_RESIDUAL: missing tensors");
        const int dim = int(hidden->shape.back());
        if (x->numel() != hidden->numel() || w1->numel() != size_t(dim) ||
            (scalar && scalar->numel() != 1) ||
            (normed && (normed->numel() != hidden->numel() || w2->numel() != size_t(dim))))
            throw std::runtime_error("RMSNORM_RESIDUAL: shape mismatch");
        launch_rmsnorm_residual_fp16(
            as_fp16(x), as_fp16_const(w1), as_fp16(hidden),
            scalar ? as_fp16_const(scalar) : nullptr, w2 ? as_fp16_const(w2) : nullptr,
            normed ? as_fp16(normed) : nullptr,
            int(hidden->numel() / dim), dim, eps, ctx.stream);
    });

    // ADD_RMSNORM — fused add + rmsnorm
    {
        engine.register_kernel(op::ADD_RMSNORM(), [](ExecContext& ctx, const Command& cmd) {
            TensorInfo* a = ctx.in(0);
            TensorInfo* b = ctx.in(1);
            TensorInfo* weight = ctx.in(2);
            TensorInfo* normed = ctx.output;
            float eps = cmd.get<float>("eps", 1e-5f);
            std::string res_name = cmd.get<std::string>("output_residual", "");
            TensorInfo* residual = ctx.registry->get(res_name);
            if (!a || !b || !weight || !normed || !residual)
                throw std::runtime_error("ADD_RMSNORM: missing tensors");
            int dim = a->shape.back();
            int batch = a->numel() / dim;
            launch_fused_add_rmsnorm_fp16(
                as_fp16_const(a), as_fp16_const(b), as_fp16_const(weight),
                as_fp16(residual), as_fp16(normed),
                batch, dim, eps, ctx.stream);
        });
    }

    // LAYERNORM
    engine.register_kernel(op::LAYERNORM(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* weight = ctx.in(1);
        TensorInfo* bias = ctx.num_inputs() > 2 ? ctx.in(2) : nullptr;
        TensorInfo* output = ctx.output;
        float eps = cmd.get<float>("eps", 1e-5f);
        
        if (!input || !weight || !output) {
            throw std::runtime_error("LAYERNORM: missing tensors");
        }
        
        int dim = input->shape.back();
        int batch = input->numel() / dim;
        
        launch_layernorm_fp16(
            as_fp16_const(input), as_fp16_const(weight),
            bias ? as_fp16_const(bias) : nullptr,
            as_fp16(output),
            batch, dim, eps,
            ctx.stream
        );
    });
}

// ============================================================================
// LINEAR (MATMUL) KERNEL REGISTRATION
// ============================================================================

void register_linear_kernels(Engine& engine) {
    
    // MATMUL - polymorphic based on weight dtype
    // Standard transformer convention: weight is [out_features, in_features] = [N, K]
    // So: input [M, K] @ weight.T [K, N] = output [M, N]
    engine.register_kernel(op::MATMUL(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* weight = ctx.in(1);
        TensorInfo* output = ctx.output;
        
        if (!input || !weight || !output) {
            throw std::runtime_error("MATMUL: missing tensors");
        }
        
        // Deduce dimensions
        int N = weight->shape[0];
        int K_weight = weight->shape.size() > 1 ? weight->shape[1] : weight->shape[0];
        
        int M, K_input;
        if (input->shape.size() <= 2) {
            M = input->shape[0];
            K_input = input->shape.size() > 1 ? input->shape[1] : 1;
        } else {
            M = 1;
            for (size_t i = 0; i < input->shape.size() - 1; i++) {
                M *= input->shape[i];
            }
            K_input = input->shape.back();
        }
        
        // Override M with actual seq_len if provided (scratch tensors have max shape)
        uint32_t seq_len = cmd.get<uint32_t>("seq_len", 0);
        if (seq_len > 0) {
            M = static_cast<int>(seq_len);
        }

        int K = K_input;

        // row_offset: procesar solo desde esa fila del input. Lo usa el
        // lm_head en prefill — de S posiciones solo importa la última, y
        // calcular vocab×S logits para tirar S-1 es el mayor desperdicio del
        // prefill (además obliga a descuantizar la matriz entera a un búfer
        // temporal enorme). Con esto, el lm_head del prefill es un GEMV.
        const half* in_ptr = as_fp16_const(input);
        uint32_t row_offset = cmd.get<uint32_t>("row_offset", 0);
        if (row_offset > 0) in_ptr += (size_t)row_offset * K;

        // Select kernel based on weight dtype
        if (weight->dtype == dtype::HQ31()) {
            launch_matmul_hq31(
                in_ptr, as_u8_const(weight), as_fp16(output),
                M, K, N,
                ctx.stream
            );
        } else if (weight->dtype == dtype::HQ31G16()) {
            launch_matmul_hq31_g16(in_ptr, as_u8_const(weight), as_fp16(output), M, K, N, ctx.stream);
        } else if (weight->dtype == dtype::HQ41()) {
            launch_matmul_hq41(
                in_ptr, as_u8_const(weight), as_fp16(output),
                M, K, N,
                ctx.stream
            );
        } else if (weight->dtype == dtype::HQ51()) {
            launch_matmul_hq51(
                in_ptr, as_u8_const(weight), as_fp16(output),
                M, K, N,
                ctx.stream
            );
        } else if (weight->dtype == dtype::HQ42()) {
            launch_matmul_hq42(
                in_ptr, as_u8_const(weight), as_fp16(output),
                M, K, N, ctx.stream
            );
        } else if (weight->dtype == dtype::HQ52()) {
            launch_matmul_hq52(
                in_ptr, as_u8_const(weight), as_fp16(output),
                M, K, N, ctx.stream
            );
        } else if (weight->dtype == dtype::HQ44()) {
            launch_matmul_hq44(in_ptr, as_u8_const(weight), as_fp16(output), M, K, N, ctx.stream);
        } else if (weight->dtype == dtype::HQ8()) {
            launch_matmul_hq8(in_ptr, as_u8_const(weight), as_fp16(output), M, K, N, ctx.stream);
        } else if (const auto* format = dtype::hqs_v3(weight->dtype)) {
            launch_matmul_hqs_v3(in_ptr, as_u8_const(weight), as_fp16(output),
                                M, K, N, format->bits, format->group, ctx.stream);
        } else if (weight->dtype == dtype::FP16()) {
            launch_matmul_fp16(
                in_ptr, as_fp16_const(weight), as_fp16(output),
                M, K, N,
                ctx.stream
            );
        } else {
            throw std::runtime_error("MATMUL: unsupported weight dtype " +
                                     std::string(dtype_name(weight->dtype)));
        }
    });
}

// ============================================================================
// REGISTER ALL
// ============================================================================

void register_all_kernels(Engine& engine) {
    register_elementwise_kernels(engine);
    register_activation_kernels(engine);
    register_norm_kernels(engine);
    register_linear_kernels(engine);
    register_memory_kernels(engine);
    register_attention_kernels(engine);
    register_qwen35_kernels(engine);
    register_qwen4_kernels(engine);
    register_flux2_kernels(engine);
    register_inkling2_kernels(engine);
}

} // namespace kernels
} // namespace helios
