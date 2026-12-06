// kernels/register_kernels.cpp
// ============================================================================
// KERNEL REGISTRATION - Connects kernels to Engine
// ============================================================================
// Diseño polimórfico: kernels seleccionados según dtype de tensores
//

#include "kernels.hpp"
#include "dtype.hpp"
#include "optype.hpp"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>

namespace helios {
namespace kernels {

// ============================================================================
// HELPER: Get tensor as typed pointer WITH VALIDATION
// ============================================================================

inline half* as_fp16(TensorInfo* t) {
    if (!t) return nullptr;
    if (t->dtype != dtype::FP16()) {
        throw std::runtime_error(
            "Expected FP16 tensor but got " + std::string(dtype_name(t->dtype)) +
            " — check model dtype vs kernel dispatch"
        );
    }
    return static_cast<half*>(t->ptr);
}

inline const half* as_fp16_const(TensorInfo* t) {
    if (!t) return nullptr;
    if (t->dtype != dtype::FP16()) {
        throw std::runtime_error(
            "Expected FP16 tensor but got " + std::string(dtype_name(t->dtype)) +
            " — check model dtype vs kernel dispatch"
        );
    }
    return static_cast<const half*>(t->ptr);
}

// Quantized tensors: no dtype check (handled by matmul dispatch)
inline uint8_t* as_u8(TensorInfo* t) {
    if (!t) return nullptr;
    return static_cast<uint8_t*>(t->ptr);
}

inline const uint8_t* as_u8_const(TensorInfo* t) {
    if (!t) return nullptr;
    return static_cast<const uint8_t*>(t->ptr);
}

inline int32_t* as_i32(TensorInfo* t) {
    if (!t) return nullptr;
    return static_cast<int32_t*>(t->ptr);
}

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
// MEMORY KERNEL REGISTRATION
// ============================================================================

static bool moe_expert_dtype(const TensorInfo& tensor) {
    return tensor.dtype == dtype::FP16() || tensor.dtype == dtype::HQ44();
}

// La caché de expertos, si la orden la trae: a partir de `first`, los expertos de la
// caché (gate_up y down), el mapa y, en decode, el registro del token.
static bool moe_cache(const ExecContext& ctx, size_t first, bool with_record, MoeExpertCache& cache) {
    if (ctx.num_inputs() <= first) return false;
    TensorInfo* gate_up = ctx.in(first); TensorInfo* down = ctx.in(first + 1); TensorInfo* map = ctx.in(first + 2);
    TensorInfo* record = with_record ? ctx.in(first + 3) : nullptr;
    if (!gate_up || !down || !map || (with_record && !record)) throw std::runtime_error("MOE_EXPERTS: caché incompleta");
    cache.gate_up = gate_up->ptr;
    cache.down = down->ptr;
    cache.slot_map = static_cast<const int32_t*>(map->ptr);
    cache.record = record ? static_cast<int32_t*>(record->ptr) : nullptr;
    return true;
}

struct MoeExpertShape {
    uint32_t experts, hidden, inner, physical;
};

// I sale de gate_up y P de down: con padding GM4X v2 son distintas.
static MoeExpertShape moe_expert_shape(const TensorInfo& input, const TensorInfo& gate_up,
                                       const TensorInfo& down, const TensorInfo& output) {
    if (gate_up.shape.size() != 3 || down.shape.size() != 3 ||
        gate_up.shape[0] != down.shape[0]) {
        throw std::runtime_error("MOE_EXPERTS: experts must be rank 3 with equal E");
    }
    const uint32_t hidden = gate_up.shape[2];
    const uint32_t inner = gate_up.shape[1] / 2;
    const uint32_t physical = down.shape[2];
    if (gate_up.shape[1] % 2 != 0 || down.shape[1] != hidden ||
        (physical != inner && physical != (inner + 255) / 256 * 256) ||
        input.shape.back() != hidden || input.numel() != output.numel()) {
        throw std::runtime_error("MOE_EXPERTS: incompatible expert shapes");
    }
    return {gate_up.shape[0], hidden, inner, physical};
}

void register_memory_kernels(Engine& engine) {
    
    // EMBEDDING
    engine.register_kernel(op::EMBEDDING(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* indices = ctx.in(0);
        TensorInfo* table = ctx.in(1);
        TensorInfo* output = ctx.output;
        
        if (!indices || !table || !output) {
            throw std::runtime_error("EMBEDDING: missing tensors");
        }
        
        int batch = indices->shape[0];
        int seq = indices->shape.size() > 1 ? indices->shape[1] : 1;
        int vocab = table->shape[0];
        int dim = table->shape[1];
        
        if (table->dtype == dtype::FP16()) {
            launch_embedding_fp16(
                as_i32(indices), as_fp16_const(table), as_fp16(output),
                batch, seq, vocab, dim, ctx.stream
            );
        } else if (table->dtype == dtype::HQ51()) {
            launch_embedding_hq51(
                as_i32(indices), as_u8_const(table), as_fp16(output),
                batch, seq, vocab, dim, ctx.stream
            );
        } else if (table->dtype == dtype::HQ42()) {
            launch_embedding_hq42(
                as_i32(indices), as_u8_const(table), as_fp16(output),
                batch, seq, vocab, dim, ctx.stream
            );
        } else if (table->dtype == dtype::HQ52()) {
            launch_embedding_hq52(
                as_i32(indices), as_u8_const(table), as_fp16(output),
                batch, seq, vocab, dim, ctx.stream
            );
        } else if (const auto* format = dtype::hqs_v3(table->dtype)) {
            launch_embedding_hqs_v3(as_i32(indices), as_u8_const(table), as_fp16(output),
                                   batch, seq, vocab, dim, format->bits, format->group, ctx.stream);
        } else if (table->dtype == dtype::HQ8()) {
            launch_embedding_hq8(as_i32(indices), as_u8_const(table), as_fp16(output),
                                  batch, seq, vocab, dim, ctx.stream);
        } else if (table->dtype == dtype::HQ44()) {
            launch_embedding_hq44(as_i32(indices), as_u8_const(table), as_fp16(output),
                                   batch, seq, vocab, dim, ctx.stream);
        } else if (table->dtype == dtype::HQ62()) {
            launch_embedding_hq62(
                as_i32(indices), as_u8_const(table), as_fp16(output),
                batch, seq, vocab, dim, ctx.stream
            );
        } else {
            throw std::runtime_error("EMBEDDING: unsupported table dtype " +
                                     std::string(dtype_name(table->dtype)));
        }
    });

    engine.register_kernel(op::SCATTER_ROWS(), [](ExecContext& ctx, const Command&) {
        TensorInfo* rows = ctx.in(0);
        TensorInfo* indices = ctx.in(1);
        TensorInfo* output = ctx.output;
        if (!rows || !indices || !output || rows->shape.size() != 2 ||
            indices->shape.size() != 1 || output->shape.empty()) {
            throw std::runtime_error("SCATTER_ROWS: invalid tensor contract");
        }
        if (indices->dtype != dtype::INT32()) {
            throw std::runtime_error("SCATTER_ROWS: indices must be INT32");
        }
        const uint32_t row_count = rows->shape[0];
        const uint32_t row_width = rows->shape[1];
        if (indices->numel() != row_count || output->shape.back() != row_width ||
            output->numel() % row_width != 0 ||
            row_count > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            row_width > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            output->numel() / row_width >
                static_cast<size_t>(std::numeric_limits<int>::max()) ||
            size_t(row_count) * row_width >
                static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("SCATTER_ROWS: incompatible shapes");
        }
        launch_scatter_rows_fp16(
            as_fp16_const(rows), as_i32(indices), as_fp16(output),
            static_cast<int>(row_count), static_cast<int>(row_width),
            static_cast<int>(output->numel() / row_width), ctx.stream);
    });

    engine.register_kernel(op::MOE_ROUTER_INPUT(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* hidden = ctx.in(0);
        TensorInfo* scale = ctx.in(1);
        TensorInfo* output = ctx.output;
        if (!hidden || !scale || !output || output->dtype != dtype::FP32() ||
            scale->numel() != hidden->shape.back() || output->numel() != hidden->numel()) {
            throw std::runtime_error("MOE_ROUTER_INPUT: invalid tensors");
        }
        const uint32_t width = hidden->shape.back();
        launch_moe_router_input(as_fp16_const(hidden), as_fp16_const(scale),
                                static_cast<float*>(output->ptr),
                                static_cast<int>(hidden->numel() / width), static_cast<int>(width),
                                cmd.get<float>("eps", 1e-6f), cmd.get<float>("factor", 1.0f), ctx.stream);
    });

    engine.register_kernel(op::MOE_LOGITS(), [](ExecContext& ctx, const Command&) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* router = ctx.in(1);
        TensorInfo* logits = ctx.output;
        if (!input || !router || !logits) throw std::runtime_error("MOE_LOGITS: missing tensors");
        if (input->dtype != dtype::FP32() || router->dtype != dtype::FP16() ||
            logits->dtype != dtype::FP32()) {
            throw std::runtime_error("MOE_LOGITS: needs an FP16 router, FP32 input and logits");
        }
        if (router->shape.size() != 2 || input->shape.back() != router->shape[1] ||
            logits->numel() != input->numel() / router->shape[1] * router->shape[0]) {
            throw std::runtime_error("MOE_LOGITS: incompatible shapes");
        }
        const uint32_t experts = router->shape[0], hidden = router->shape[1];
        launch_moe_logits(static_cast<const float*>(input->ptr), as_fp16_const(router),
                          static_cast<float*>(logits->ptr),
                          static_cast<int>(input->numel() / hidden), static_cast<int>(experts),
                          static_cast<int>(hidden), ctx.stream);
    });

    engine.register_kernel(op::MOE_ROUTE(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* logits = ctx.in(0);
        TensorInfo* expert_scale = ctx.in(1);
        TensorInfo* weights = ctx.in(2);
        TensorInfo* indices = ctx.output;
        const uint32_t top_k = cmd.get<uint32_t>("top_k", 0);
        if (!logits || !expert_scale || !weights || !indices || top_k == 0) {
            throw std::runtime_error("MOE_ROUTE: missing tensors or top_k");
        }
        if (indices->dtype != dtype::INT32() || weights->dtype != dtype::FP32() ||
            logits->dtype != dtype::FP32()) {
            throw std::runtime_error("MOE_ROUTE: indices must be INT32, logits and weights FP32");
        }
        const size_t experts = expert_scale->numel();
        if (experts == 0 || logits->numel() % experts != 0) {
            throw std::runtime_error("MOE_ROUTE: logits do not match the expert count");
        }
        const size_t tokens = logits->numel() / experts;
        if (indices->numel() != tokens * top_k || weights->numel() != tokens * top_k) {
            throw std::runtime_error("MOE_ROUTE: outputs must be [tokens, top_k]");
        }
        launch_moe_route(
            static_cast<const float*>(logits->ptr), as_fp16_const(expert_scale), as_i32(indices),
            static_cast<float*>(weights->ptr), static_cast<int>(tokens),
            static_cast<int>(experts), static_cast<int>(top_k), ctx.stream);
    });

    engine.register_kernel(op::MOE_EXPERTS(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* indices = ctx.in(1);
        TensorInfo* weights = ctx.in(2);
        TensorInfo* gate_up = ctx.in(3);
        TensorInfo* down = ctx.in(4);
        TensorInfo* output = ctx.output;
        if (!input || !indices || !weights || !gate_up || !down || !output) {
            throw std::runtime_error("MOE_EXPERTS: missing tensors");
        }
        if (!moe_expert_dtype(*gate_up) || !moe_expert_dtype(*down)) {
            throw std::runtime_error("MOE_EXPERTS: experts must be FP16 or HQ44");
        }
        const MoeExpertShape shape = moe_expert_shape(*input, *gate_up, *down, *output);
        MoeExpertCache cache;
        const uint32_t hidden = shape.hidden;
        const size_t tokens = input->numel() / hidden;
        if (tokens == 0 || indices->numel() % tokens != 0 ||
            indices->numel() != weights->numel()) {
            throw std::runtime_error("MOE_EXPERTS: indices and weights must be [tokens, top_k]");
        }
        run_moe_experts_reference(
            as_fp16_const(input), as_i32(indices), static_cast<const float*>(weights->ptr),
            gate_up->ptr, gate_up->dtype == dtype::HQ44(), down->ptr, down->dtype == dtype::HQ44(),
            as_fp16(output), static_cast<int>(tokens), static_cast<int>(shape.experts),
            static_cast<int>(indices->numel() / tokens), static_cast<int>(hidden),
            static_cast<int>(shape.inner), static_cast<int>(shape.physical), ctx.stream,
            cmd.get<uint32_t>("silu", 0) != 0, moe_cache(ctx, 5, false, cache) ? &cache : nullptr);
    });

    engine.register_kernel(op::MOE_EXPERTS_DECODE(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* indices = ctx.in(1);
        TensorInfo* weights = ctx.in(2);
        TensorInfo* gate_up = ctx.in(3);
        TensorInfo* down = ctx.in(4);
        TensorInfo* gate_up_scratch = ctx.in(5);
        TensorInfo* hidden_scratch = ctx.in(6);
        TensorInfo* rows_scratch = ctx.in(7);
        TensorInfo* output = ctx.output;
        if (!input || !indices || !weights || !gate_up || !down || !gate_up_scratch ||
            !hidden_scratch || !rows_scratch || !output) {
            throw std::runtime_error("MOE_EXPERTS_DECODE: missing tensors");
        }
        if (!moe_expert_dtype(*gate_up) || !moe_expert_dtype(*down)) {
            throw std::runtime_error("MOE_EXPERTS_DECODE: experts must be FP16 or HQ44");
        }
        const MoeExpertShape shape = moe_expert_shape(*input, *gate_up, *down, *output);
        MoeExpertCache cache;
        const size_t top_k = indices->numel();
        if (input->numel() != shape.hidden || top_k == 0 || weights->numel() != top_k) {
            throw std::runtime_error("MOE_EXPERTS_DECODE: expects one token");
        }
        if (gate_up_scratch->numel() < top_k * 2 * shape.inner ||
            hidden_scratch->numel() < top_k * shape.physical ||
            rows_scratch->numel() < top_k * shape.hidden) {
            throw std::runtime_error("MOE_EXPERTS_DECODE: scratch too small");
        }
        launch_moe_experts_decode(
            as_fp16_const(input), as_i32(indices), static_cast<const float*>(weights->ptr),
            gate_up->ptr, gate_up->dtype == dtype::HQ44(), down->ptr, down->dtype == dtype::HQ44(),
            as_fp16(gate_up_scratch), as_fp16(hidden_scratch), as_fp16(rows_scratch), as_fp16(output),
            static_cast<int>(top_k), static_cast<int>(shape.hidden), static_cast<int>(shape.inner),
            static_cast<int>(shape.physical), ctx.stream, cmd.get<uint32_t>("silu", 0) != 0,
            moe_cache(ctx, 8, true, cache) ? &cache : nullptr);
    });

    engine.register_kernel(op::PAD_COLUMNS(), [](ExecContext& ctx, const Command&) {
        TensorInfo* input = ctx.in(0);
        TensorInfo* output = ctx.output;
        if (!input || !output || input->shape.empty() || output->shape.empty() ||
            input->shape.back() > output->shape.back() ||
            input->numel() / input->shape.back() != output->numel() / output->shape.back()) {
            throw std::runtime_error("PAD_COLUMNS: incompatible shapes");
        }
        const uint32_t logical = input->shape.back();
        launch_pad_columns_fp16(as_fp16_const(input), as_fp16(output),
                                static_cast<int>(input->numel() / logical),
                                static_cast<int>(logical),
                                static_cast<int>(output->shape.back()), ctx.stream);
    });

    engine.register_kernel(op::PLE_SLICE(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* packed = ctx.in(0);
        TensorInfo* output = ctx.output;
        const uint32_t layer = cmd.get<uint32_t>("layer", 0);
        const uint32_t layers = cmd.get<uint32_t>("layers", 0);
        const uint32_t dim = cmd.get<uint32_t>("dim", 0);
        if (!packed || !output || layers == 0 || dim == 0 || layer >= layers) {
            throw std::runtime_error("PLE_SLICE: invalid tensors or dimensions");
        }
        const size_t packed_width = size_t(layers) * dim;
        if (packed->numel() % packed_width != 0 ||
            output->numel() != packed->numel() / layers) {
            throw std::runtime_error("PLE_SLICE: incompatible packed/output shapes");
        }
        launch_ple_slice_fp16(
            as_fp16_const(packed), as_fp16(output),
            int(packed->numel() / packed_width), int(layers), int(dim), int(layer),
            ctx.stream);
    });
    
    // Devuelve un tensor a su reserva original.
    //
    // El camino zero-copy de los SPLIT redirige el puntero del destino DENTRO
    // del buffer fusionado, y esa redireccion es permanente. Si despues llega
    // un prefill (seq>1), el split real leeria del fusionado y escribiria en
    // punteros que ya apuntan a ese mismo fusionado: se pisa a si mismo. Pasa
    // en cualquier chat multi-turno, donde cada turno prefillea despues de
    // haber decodificado. Restaurar antes de decidir el camino lo evita.
    static const auto restaurar = [](TensorInfo* t) {
        if (t && t->allocation_ptr && t->ptr != t->allocation_ptr) {
            t->ptr = t->allocation_ptr;
        }
    };

    // SPLIT_QKV - Zero-copy for decode (batch_seq=1), kernel for prefill
    engine.register_kernel(op::SPLIT_QKV(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* qkv_fused = ctx.in(0);
        TensorInfo* q_out = ctx.output;
        
        if (!qkv_fused || !q_out) {
            throw std::runtime_error("SPLIT_QKV: missing tensors");
        }
        
        std::string k_name = cmd.get<std::string>("output_k", "");
        std::string v_name = cmd.get<std::string>("output_v", "");
        uint32_t q_size = cmd.get<uint32_t>("q_size", 0);
        uint32_t k_size = cmd.get<uint32_t>("k_size", 0);
        uint32_t v_size = cmd.get<uint32_t>("v_size", 0);
        
        TensorInfo* k_out = ctx.registry->get(k_name);
        TensorInfo* v_out = ctx.registry->get(v_name);
        
        if (!k_out || !v_out) {
            throw std::runtime_error("SPLIT_QKV: missing output tensors k=" + k_name + " v=" + v_name);
        }
        
        restaurar(q_out); restaurar(k_out); restaurar(v_out);

        size_t fused_dim = q_size + k_size + v_size;
        uint32_t sl = cmd.get<uint32_t>("seq_len", 0);
        int batch_seq = (sl > 0) ? static_cast<int>(sl) : static_cast<int>(qkv_fused->numel() / fused_dim);
        
        if (batch_seq == 1) {
            // Zero-copy: point outputs into fused tensor
            half* base = as_fp16(qkv_fused);
            q_out->ptr = base;
            k_out->ptr = base + q_size;
            v_out->ptr = base + q_size + k_size;
        } else {
            // Prefill: need actual copy due to interleaved layout
            launch_split_3way(
                as_fp16_const(qkv_fused),
                as_fp16(q_out), as_fp16(k_out), as_fp16(v_out),
                batch_seq, q_size, k_size, v_size,
                ctx.stream
            );
        }
    });
    
    // SPLIT_HALF - Zero-copy for decode (batch_seq=1), kernel for prefill
    engine.register_kernel(op::SPLIT_HALF(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* fused = ctx.in(0);
        TensorInfo* first = ctx.output;
        
        if (!fused || !first) {
            throw std::runtime_error("SPLIT_HALF: missing tensors");
        }
        
        std::string second_name = cmd.get<std::string>("output_second", "");
        uint32_t split_size = cmd.get<uint32_t>("split_size", 0);
        
        TensorInfo* second = ctx.registry->get(second_name);
        
        if (!second) {
            throw std::runtime_error("SPLIT_HALF: missing second output tensor: " + second_name);
        }
        
        restaurar(first); restaurar(second);

        size_t fused_dim = 2 * split_size;
        uint32_t sl = cmd.get<uint32_t>("seq_len", 0);
        int batch_seq = (sl > 0) ? static_cast<int>(sl) : static_cast<int>(fused->numel() / fused_dim);
        
        if (batch_seq == 1) {
            // Zero-copy: point outputs into fused tensor
            half* base = as_fp16(fused);
            first->ptr = base;
            second->ptr = base + split_size;
        } else {
            // Prefill: need actual copy
            launch_split_2way(
                as_fp16_const(fused),
                as_fp16(first), as_fp16(second),
                batch_seq, split_size, split_size,
                ctx.stream
            );
        }
    });
}

// ============================================================================
// ATTENTION KERNEL REGISTRATION
// ============================================================================

void register_attention_kernels(Engine& engine) {
    
    // ATTENTION - Full attention (prefill)
    engine.register_kernel(op::ATTENTION(), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0);
        TensorInfo* k = ctx.in(1);
        TensorInfo* v = ctx.in(2);
        TensorInfo* output = ctx.output;
        
        if (!q || !k || !v || !output) {
            throw std::runtime_error("ATTENTION: missing tensors");
        }
        
        uint32_t num_heads = cmd.get<uint32_t>("num_heads", 32);
        uint32_t num_kv_heads = cmd.get<uint32_t>("num_kv_heads", num_heads);
        uint32_t head_dim = cmd.get<uint32_t>("head_dim", 128);
        float scale = cmd.get<float>("scale", 1.0f / std::sqrt(float(head_dim)));
        bool causal = cmd.get<bool>("causal", true);
        uint32_t window_size = cmd.get<uint32_t>("window_size", 0);
        
        int batch = q->shape[0];
        int seq_q = cmd.get<uint32_t>("seq_q", 0);
        int seq_kv = cmd.get<uint32_t>("seq_kv", 0);
        
        if (seq_q == 0) seq_q = q->shape.size() > 1 ? q->shape[1] : 1;
        if (seq_kv == 0) seq_kv = k->shape.size() > 1 ? k->shape[1] : seq_q;
        
        launch_attention_fp16(
            as_fp16_const(q), as_fp16_const(k), as_fp16_const(v),
            as_fp16(output),
            batch, seq_q, seq_kv,
            num_heads, num_kv_heads, head_dim,
            scale, causal, window_size,
            ctx.stream
        );
    });
    
    // ROPE - Rotary Position Embedding
    engine.register_kernel(op::ROPE(), [&engine](ExecContext& ctx, const Command& cmd) {
        TensorInfo* qk = ctx.in(0);
        TensorInfo* output = ctx.output;
        
        if (!qk || !output) {
            throw std::runtime_error("ROPE: missing tensors");
        }
        
        float theta = cmd.get<float>("theta", 10000.0f);
        uint32_t head_dim = cmd.get<uint32_t>("dim", 128);
        uint32_t offset = cmd.get<uint32_t>("offset", 0);
        float partial_rotary = cmd.get<float>("partial_rotary", 1.0f);
        float scaling_factor = cmd.get<float>("rope_scaling_factor", 1.0f);
        bool proportional = cmd.get<uint32_t>("proportional", 0) != 0;
        
        int rotary_dim = (int)(head_dim * partial_rotary);
        rotary_dim = (rotary_dim / 2) * 2;
        if (rotary_dim <= 0) rotary_dim = head_dim;
        
        // Copy input to output if different pointers
        if (qk->ptr != output->ptr) {
            cudaMemcpyAsync(output->ptr, qk->ptr, qk->size_bytes, 
                           cudaMemcpyDeviceToDevice, ctx.stream);
        }
        
        // Prefer explicit params over shape-deduction (scratch shapes may be oversized)
        uint32_t explicit_heads = cmd.get<uint32_t>("num_heads", (uint32_t)0);
        uint32_t explicit_seq = cmd.get<uint32_t>("seq_len", (uint32_t)0);
        
        int batch = 1;
        int seq = 1;
        int num_heads;
        
        if (explicit_heads > 0) {
            num_heads = explicit_heads;
            if (explicit_seq > 0) {
                seq = explicit_seq;
            } else if (qk->shape.size() >= 3) {
                seq = qk->shape[1];
            } else if (qk->shape.size() == 2) {
                seq = qk->shape[0];
            }
            if (qk->shape.size() >= 3) batch = qk->shape[0];
        } else {
            if (qk->shape.size() >= 3) {
                batch = qk->shape[0];
                seq = qk->shape[1];
                num_heads = qk->shape[2] / head_dim;
            } else if (qk->shape.size() == 2) {
                batch = 1;
                num_heads = qk->shape[1] / head_dim;
                seq = qk->shape[0];
            } else {
                int total_elements = qk->size_bytes / sizeof(half);
                num_heads = total_elements / head_dim;
            }
        }
        
        // device_pos: offset leído de device (permite CUDA Graph capture-once)
        if (cmd.get<uint32_t>("device_pos", 0) && engine.has_device_cache_pos()) {
            if (proportional) {
                launch_rope_proportional_inplace_fp16_dp(
                    as_fp16(output), batch, seq, num_heads, head_dim,
                    partial_rotary, engine.device_cache_pos(), theta,
                    scaling_factor, ctx.stream
                );
            } else launch_rope_inplace_fp16_dp(
                    as_fp16(output),
                    batch, seq, num_heads, head_dim,
                    rotary_dim,
                    engine.device_cache_pos(), theta,
                    scaling_factor,
                    ctx.stream
                );
        } else {
            if (proportional) {
                launch_rope_proportional_inplace_fp16(
                    as_fp16(output), batch, seq, num_heads, head_dim,
                    partial_rotary, offset, theta, scaling_factor, ctx.stream
                );
            } else launch_rope_inplace_fp16(
                    as_fp16(output),
                    batch, seq, num_heads, head_dim,
                    rotary_dim,
                    offset, theta,
                    scaling_factor,
                    ctx.stream
                );
        }
    });
    
    // QK_NORM_ROPE — fusión Qwen3: rmsnorm por-head (q,k) + rope (q,k) en 1 kernel
    {
        engine.register_kernel(op::QK_NORM_ROPE(), [&engine](ExecContext& ctx, const Command& cmd) {
            TensorInfo* q = ctx.in(0);
            TensorInfo* k = ctx.in(1);
            TensorInfo* qw = ctx.in(2);
            TensorInfo* kw = ctx.in(3);
            if (!q || !k || !qw || !kw) {
                throw std::runtime_error("QK_NORM_ROPE: missing tensors");
            }

            uint32_t H = cmd.get<uint32_t>("num_heads", 32);
            uint32_t KVH = cmd.get<uint32_t>("num_kv_heads", H);
            uint32_t HD = cmd.get<uint32_t>("dim", 128);
            uint32_t seq_len = cmd.get<uint32_t>("seq_len", 1);
            uint32_t offset = cmd.get<uint32_t>("offset", 0);
            float eps = cmd.get<float>("eps", 1e-6f);
            float theta = cmd.get<float>("theta", 10000.0f);
            float partial_rotary = cmd.get<float>("partial_rotary", 1.0f);
            float scaling_factor = cmd.get<float>("rope_scaling_factor", 1.0f);

            int rotary_dim = (int)(HD * partial_rotary);
            rotary_dim = (rotary_dim / 2) * 2;
            if (rotary_dim <= 0) rotary_dim = HD;

            const bool dev_pos = cmd.get<uint32_t>("device_pos", 0) &&
                                 engine.has_device_cache_pos();
            // Posiciones en tres ejes: las deja la sesión en _s.rope3 antes de cada pasada.
            const int32_t* positions3 = nullptr;
            if (cmd.get<uint32_t>("axes3", 0)) {
                TensorInfo* table = engine.tensors().get("_s.rope3");
                if (!table || table->numel() < size_t(seq_len) * 3) {
                    throw std::runtime_error("QK_NORM_ROPE: falta la tabla de posiciones en tres ejes");
                }
                positions3 = static_cast<const int32_t*>(table->ptr);
            }
            const int axes3_limit = int(cmd.get<uint32_t>("axes3_limit", 1u << 30));

            // Variante fusionada: si el comando trae v/k_cache/v_cache como
            // entradas extra, esta op escribe tambien el cache y el grafo se
            // ahorra el KV_CACHE_UPDATE de esa capa.
            if (cmd.inputs.size() >= 7) {
                TensorInfo* v  = ctx.in(4);
                TensorInfo* kc = ctx.in(5);
                TensorInfo* vc = ctx.in(6);
                if (!v || !kc || !vc) {
                    throw std::runtime_error("QK_NORM_ROPE: missing kv cache tensors");
                }
                launch_qk_norm_rope_kv_fp16(
                    as_fp16(q), as_fp16(k), as_fp16_const(v),
                    as_fp16_const(qw), as_fp16_const(kw),
                    as_fp16(kc), as_fp16(vc),
                    1, seq_len, H, KVH, HD, rotary_dim,
                    offset, dev_pos ? engine.device_cache_pos() : nullptr,
                    (int)cmd.get<uint32_t>("max_seq_len", 4096),
                    eps, theta, scaling_factor, ctx.stream, positions3, axes3_limit);
            } else if (dev_pos) {
                launch_qk_norm_rope_fp16_dp(
                    as_fp16(q), as_fp16(k), as_fp16_const(qw), as_fp16_const(kw),
                    1, seq_len, H, KVH, HD, rotary_dim,
                    engine.device_cache_pos(), eps, theta, scaling_factor,
                    ctx.stream, positions3, axes3_limit);
            } else {
                launch_qk_norm_rope_fp16(
                    as_fp16(q), as_fp16(k), as_fp16_const(qw), as_fp16_const(kw),
                    1, seq_len, H, KVH, HD, rotary_dim,
                    offset, eps, theta, scaling_factor,
                    ctx.stream, positions3, axes3_limit);
            }
        });
    }

    // ATTENTION_CACHED - Attention using KV cache (decode)
    engine.register_kernel(op::ATTENTION_CACHED(), [&engine](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0);
        TensorInfo* k_cache = ctx.in(1);
        TensorInfo* v_cache = ctx.in(2);
        TensorInfo* output = ctx.output;
        
        if (!q || !k_cache || !v_cache || !output) {
            throw std::runtime_error("ATTENTION_CACHED: missing tensors");
        }
        
        uint32_t num_heads = cmd.get<uint32_t>("num_heads", 32);
        uint32_t num_kv_heads = cmd.get<uint32_t>("num_kv_heads", num_heads);
        uint32_t head_dim = cmd.get<uint32_t>("head_dim", 128);
        float scale = cmd.get<float>("scale", 1.0f / std::sqrt(float(head_dim)));
        uint32_t seq_len = cmd.get<uint32_t>("seq_len", 1);
        uint32_t max_seq_len = cmd.get<uint32_t>("max_seq_len", 2048);
        uint32_t window_size = cmd.get<uint32_t>("window_size", 0);
        uint32_t cache_slots = cmd.get<uint32_t>("cache_slots", 0);
        if (head_dim == 0 || head_dim > 512 || num_kv_heads == 0 ||
            num_heads == 0 || num_heads % num_kv_heads != 0) {
            throw std::runtime_error("ATTENTION_CACHED: unsupported head geometry");
        }
        
        // device_pos: total_seq leído de device (permite CUDA Graph capture-once)
        if (cmd.get<uint32_t>("device_pos", 0) && engine.has_device_cache_pos()) {
            if (const uint32_t splits = cmd.get<uint32_t>("flash_splits", 0)) {
                auto* partials = ctx.in(3);
                if (!partials || partials->dtype != dtype::FP32() ||
                    partials->size_bytes < attention_flash_decode_workspace_bytes(num_heads, head_dim, splits)) {
                    throw std::runtime_error("ATTENTION_CACHED: invalid flash decode workspace");
                }
                // Grouped decode uses a linear cache; retain the generic path
                // for other geometries or an explicitly smaller ring allocation.
                const uint32_t slots = cache_slots ? cache_slots : max_seq_len;
                if (cmd.get<uint32_t>("flash_grouped", 0) && device_has_m16n8k16() &&
                    num_heads == 16 && num_kv_heads == 1 && head_dim == 512 && window_size == 0 &&
                    slots >= max_seq_len) {
                    launch_attention_global_grouped_dp(
                        as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache),
                        as_fp16(output), static_cast<float*>(partials->ptr), engine.device_total_seq(),
                        scale, static_cast<int>(splits),
                        static_cast<int>(cmd.get<uint32_t>("flash_min_chunk", 64)), ctx.stream);
                    return;
                }
                launch_attention_flash_decode_dp(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache),
                    as_fp16(output), static_cast<float*>(partials->ptr), engine.device_total_seq(),
                    num_heads, num_kv_heads, head_dim, scale, window_size,
                    cache_slots ? static_cast<int>(cache_slots) : static_cast<int>(max_seq_len),
                    static_cast<int>(splits), static_cast<int>(cmd.get<uint32_t>("flash_min_chunk", 64)),
                    ctx.stream);
                return;
            }
            if (auto* partials = ctx.in(3)) {
                if (partials->dtype != dtype::FP32() ||
                    partials->size_bytes < attention_cached_split_workspace_bytes(1, num_heads)) {
                    throw std::runtime_error("ATTENTION_CACHED: invalid split workspace");
                }
                launch_attention_cached_fp16_split_dp(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache),
                    as_fp16(output), static_cast<float*>(partials->ptr),
                    1, engine.device_total_seq(), num_heads, num_kv_heads, head_dim,
                    max_seq_len, scale, window_size, ctx.stream, static_cast<int>(cache_slots));
                return;
            }
            launch_attention_cached_fp16_dp(
                    as_fp16_const(q),
                    as_fp16_const(k_cache),
                    as_fp16_const(v_cache),
                    as_fp16(output),
                    1, engine.device_total_seq(),
                    num_heads, num_kv_heads, head_dim,
                    max_seq_len, scale, window_size,
                    ctx.stream, (int)cache_slots
                );
        } else {
            launch_attention_cached_fp16(
                    as_fp16_const(q),
                    as_fp16_const(k_cache),
                    as_fp16_const(v_cache),
                    as_fp16(output),
                    1, seq_len,
                    num_heads, num_kv_heads, head_dim,
                    max_seq_len, scale, window_size,
                    ctx.stream, (int)cache_slots
                );
        }
    });
    
    // ATTENTION_PREFILL_CACHED — S_new queries sobre el cache completo (causal)
    {
        engine.register_kernel(op::ATTENTION_PREFILL_CACHED(), [&engine](ExecContext& ctx, const Command& cmd) {
            TensorInfo* q = ctx.in(0);
            TensorInfo* k_cache = ctx.in(1);
            TensorInfo* v_cache = ctx.in(2);
            TensorInfo* output = ctx.output;
            if (!q || !k_cache || !v_cache || !output) {
                throw std::runtime_error("ATTENTION_PREFILL_CACHED: missing tensors");
            }

            uint32_t num_heads = cmd.get<uint32_t>("num_heads", 32);
            uint32_t num_kv_heads = cmd.get<uint32_t>("num_kv_heads", num_heads);
            uint32_t head_dim = cmd.get<uint32_t>("head_dim", 128);
            float scale = cmd.get<float>("scale", 1.0f / std::sqrt(float(head_dim)));
            uint32_t seq_new = cmd.get<uint32_t>("seq_len", 1);
            uint32_t past_len = cmd.get<uint32_t>("past_len", 0);
            uint32_t max_seq_len = cmd.get<uint32_t>("max_seq_len", 2048);
            uint32_t window_size = cmd.get<uint32_t>("window_size", 0);
            uint32_t cache_slots = cmd.get<uint32_t>("cache_slots", 0);
            const uint32_t bidir_begin = cmd.get<uint32_t>("bidir_begin", 0);
            const uint32_t bidir_end = cmd.get<uint32_t>("bidir_end", 0);
            if (head_dim == 0 || head_dim > 512 || num_kv_heads == 0 ||
                num_heads == 0 || num_heads % num_kv_heads != 0) {
                throw std::runtime_error(
                    "ATTENTION_PREFILL_CACHED: unsupported head geometry");
            }
            // Límite de claves (relleno del codificador de FLUX.2): solo lo sabe el kernel de
            // referencia, que es el que corre entonces.
            const uint32_t key_limit = cmd.get<uint32_t>("key_limit", 0);
            if (key_limit > 0) {
                if (bidir_end > bidir_begin || window_size > 0) {
                    throw std::runtime_error("ATTENTION_PREFILL_CACHED: key_limit sin bloque bidireccional ni ventana");
                }
                launch_attention_prefill_limited_fp16(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                    (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                    (int)max_seq_len, scale, (int)key_limit, ctx.stream, (int)cache_slots);
                return;
            }
            // Only the fused and GEMM paths know the image block; falling back
            // to a causal kernel would silently change what the model sees.
            if (bidir_end > bidir_begin) {
                // "flash": the caller asks for the fused kernel whatever the engine says (the
                // FLUX.2 DiT, whose whole sequence is one block).
                if ((engine.config().use_flash_prefill || cmd.get<uint32_t>("flash", 0)) &&
                    launch_attention_prefill_flash_fp16(
                        as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                        (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                        (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots,
                        (int)bidir_begin, (int)bidir_end)) {
                    return;
                }
                if (!launch_attention_prefill_gemm_fp16(
                        as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                        (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                        (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots,
                        (int)bidir_begin, (int)bidir_end)) {
                    throw std::runtime_error(
                        "ATTENTION_PREFILL_CACHED: bidirectional image block needs the GEMM prefill");
                }
                return;
            }

            if (engine.config().use_flash_prefill &&
                launch_attention_prefill_flash_fp16(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                    (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                    (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots)) {
                return;
            }
            // Tiny chunks are cheaper on the reference kernel than launching GEMMs.
            if (engine.config().use_gemm_prefill && seq_new >= 32 &&
                launch_attention_prefill_gemm_fp16(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                    (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                    (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots)) {
                return;
            }
            // Limit automatic dispatch to the measured Gemma 12B and E4B
            // geometries. Other shapes retain the original implementation.
            const bool coalesced = engine.config().use_coalesced_prefill &&
                ((num_heads == 16 &&
                ((num_kv_heads == 8 && head_dim == 256 && window_size == 1024) ||
                 (num_kv_heads == 1 && head_dim == 512 && window_size == 0))) ||
                 (num_heads == 8 && num_kv_heads == 2 &&
                 ((head_dim == 256 && window_size == 512) ||
                  (head_dim == 512 && window_size == 0))));
            const auto launch = coalesced
                ? launch_attention_prefill_cached_coalesced_fp16
                : launch_attention_prefill_cached_fp16;
            launch(
                as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache),
                as_fp16(output),
                (int)seq_new, (int)past_len,
                (int)num_heads, (int)num_kv_heads, (int)head_dim,
                (int)max_seq_len, scale, (int)window_size, ctx.stream,
                (int)cache_slots);
        });
    }

    // KV_CACHE_UPDATE - Update KV cache with new K/V
    engine.register_kernel(op::KV_CACHE_UPDATE(), [&engine](ExecContext& ctx, const Command& cmd) {
        TensorInfo* k_new = ctx.in(0);
        TensorInfo* v_new = ctx.in(1);
        TensorInfo* k_cache = ctx.in(2);
        TensorInfo* v_cache = ctx.in(3);
        
        if (!k_new || !v_new || !k_cache || !v_cache) {
            throw std::runtime_error("KV_CACHE_UPDATE: missing tensors");
        }
        
        uint32_t position = cmd.get<uint32_t>("position", 0);
        uint32_t max_seq_len = cmd.get<uint32_t>("max_seq_len", 2048);
        uint32_t kv_heads = cmd.get<uint32_t>("num_kv_heads", 2);
        uint32_t head_dim = cmd.get<uint32_t>("head_dim", 128);
        
        // Use explicit seq_len from command (preferred — scratch tensors are oversized)
        int batch = 1;
        int seq_len = cmd.get<uint32_t>("seq_len", (uint32_t)0);
        
        if (seq_len == 0) {
            // Fallback: deduce from tensor shape
            if (k_new->shape.size() >= 3) {
                batch = k_new->shape[0];
                seq_len = k_new->shape[1];
            } else if (k_new->shape.size() == 2) {
                int total = k_new->size_bytes / sizeof(half);
                int per_token = kv_heads * head_dim;
                seq_len = total / (per_token * batch);
                if (seq_len < 1) seq_len = 1;
            }
        } else {
            if (k_new->shape.size() >= 3) batch = k_new->shape[0];
        }
        
        // device_pos: position leído de device (permite CUDA Graph capture-once)
        if (cmd.get<uint32_t>("device_pos", 0) && engine.has_device_cache_pos()) {
            launch_kv_cache_update_dp(
                    as_fp16_const(k_new),
                    as_fp16_const(v_new),
                    as_fp16(k_cache),
                    as_fp16(v_cache),
                    batch, seq_len, kv_heads, head_dim,
                    max_seq_len, engine.device_cache_pos(),
                    ctx.stream
                );
        } else {
            launch_kv_cache_update(
                    as_fp16_const(k_new),
                    as_fp16_const(v_new),
                    as_fp16(k_cache),
                    as_fp16(v_cache),
                    batch, seq_len, kv_heads, head_dim,
                    max_seq_len, position,
                    ctx.stream
                );
        }
    });
}

// ============================================================================
// REGISTER ALL
// ============================================================================

// Qwen3.5: la capa Gated DeltaNet y la puerta de la atención. Las formas salen de los tensores;
// el comando solo trae lo que no se puede deducir de ellas.
void register_qwen35_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };

    engine.register_kernel(id("causal_conv_silu"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* weight = ctx.in(1); TensorInfo* state = ctx.in(2);
        TensorInfo* out = ctx.output;
        if (!x || !weight || !state || !out) throw std::runtime_error("CAUSAL_CONV_SILU: missing tensors");
        if (weight->shape.size() != 2 || state->dtype != dtype::FP32()) {
            throw std::runtime_error("CAUSAL_CONV_SILU: weight must be [C, K] and the state FP32");
        }
        const int C = static_cast<int>(weight->shape[0]), K = static_cast<int>(weight->shape[1]);
        const int L = static_cast<int>(cmd.get<uint32_t>("seq_len", 1));
        const int D = static_cast<int>(cmd.get<uint32_t>("dilation", 1));
        if (state->numel() != size_t(C) * D * (K - 1)) {
            throw std::runtime_error("CAUSAL_CONV_SILU: state must be [C, dilation*(K-1)]");
        }
        launch_causal_conv_silu(as_fp16_const(x), as_fp16_const(weight), static_cast<float*>(state->ptr),
                                as_fp16(out), L, C, K, ctx.stream, D);
    });

    engine.register_kernel(id("gated_delta_rule"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in[8];
        for (int i = 0; i < 8; ++i) { in[i] = ctx.in(i); if (!in[i]) throw std::runtime_error("GATED_DELTA_RULE: missing tensors"); }
        TensorInfo* out = ctx.output;
        if (!out) throw std::runtime_error("GATED_DELTA_RULE: missing output");
        TensorInfo* state = in[7];
        const int nk = static_cast<int>(cmd.get<uint32_t>("num_key_heads", 0));
        const int nv = static_cast<int>(cmd.get<uint32_t>("num_value_heads", 0));
        const int dk = static_cast<int>(cmd.get<uint32_t>("key_head_dim", 0));
        const int dv = static_cast<int>(cmd.get<uint32_t>("value_head_dim", 0));
        const int L = static_cast<int>(cmd.get<uint32_t>("seq_len", 1));
        if (state->dtype != dtype::FP32() || state->numel() != size_t(nv) * dk * dv) {
            throw std::runtime_error("GATED_DELTA_RULE: state must be FP32 [value heads, key dim, value dim]");
        }
        launch_gated_delta_rule(as_fp16_const(in[0]), as_fp16_const(in[1]), as_fp16_const(in[2]), as_fp16_const(in[3]),
                                as_fp16_const(in[4]), as_fp16_const(in[5]), as_fp16_const(in[6]),
                                static_cast<float*>(state->ptr), as_fp16(out),
                                L, nk, nv, dk, dv, cmd.get<float>("eps", 1e-6f), ctx.stream,
                                cmd.get<uint32_t>("gate_sigmoid", 0) != 0);
    });

    engine.register_kernel(id("split_query_gate"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* doubled = ctx.in(0); TensorInfo* gate = ctx.in(1); TensorInfo* query = ctx.output;
        if (!doubled || !gate || !query) throw std::runtime_error("SPLIT_QUERY_GATE: missing tensors");
        launch_split_query_gate(as_fp16_const(doubled), as_fp16(query), as_fp16(gate),
                                static_cast<int>(cmd.get<uint32_t>("seq_len", 1)),
                                static_cast<int>(cmd.get<uint32_t>("num_heads", 0)),
                                static_cast<int>(cmd.get<uint32_t>("head_dim", 0)), ctx.stream);
    });

    engine.register_kernel(id("moe_widen"), [](ExecContext& ctx, const Command&) {
        TensorInfo* input = ctx.in(0); TensorInfo* output = ctx.output;
        if (!input || !output || output->dtype != dtype::FP32() || output->numel() != input->numel()) {
            throw std::runtime_error("MOE_WIDEN: needs an FP16 input and an FP32 output of the same size");
        }
        launch_moe_widen(as_fp16_const(input), static_cast<float*>(output->ptr), input->numel(), ctx.stream);
    });

    engine.register_kernel(id("moe_add_gated_shared"), [](ExecContext& ctx, const Command&) {
        TensorInfo* input = ctx.in(0); TensorInfo* gate = ctx.in(1); TensorInfo* experts = ctx.in(2);
        TensorInfo* dense = ctx.output;
        if (!input || !gate || !experts || !dense) throw std::runtime_error("MOE_ADD_GATED_SHARED: missing tensors");
        const size_t width = gate->numel();
        if (width == 0 || input->numel() % width != 0 || experts->numel() != input->numel() ||
            dense->numel() != input->numel()) {
            throw std::runtime_error("MOE_ADD_GATED_SHARED: incompatible shapes");
        }
        launch_moe_add_gated_shared(as_fp16_const(input), as_fp16_const(gate), as_fp16_const(experts), as_fp16(dense),
                                    static_cast<int>(input->numel() / width), static_cast<int>(width), ctx.stream);
    });

    engine.register_kernel(id("sigmoid_mul"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* gate = ctx.in(1);
        if (!x || !gate) throw std::runtime_error("SIGMOID_MUL: missing tensors");
        launch_sigmoid_mul(as_fp16(x), as_fp16_const(gate), cmd.get<uint32_t>("count", 0), ctx.stream);
    });
}

// Qwen4 MoE: hyper-connections y PLE de n-gramas (kernels/hyper_conn.cu). `streams` es el
// número de corrientes y `width` el ancho del modelo; las filas salen del tamaño activo.
// FLUX.2 [klein]: las piezas del transformer de difusión (src/flux2_dit.cpp). Las filas salen de
// los tensores (vistas de los búferes del DiT); los anchos y desplazamientos, de los parámetros.
void register_flux2_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };
    const auto f32 = [](TensorInfo* t) { return static_cast<float*>(t->ptr); };
    const auto need = [](std::initializer_list<const TensorInfo*> ts, const char* what) {
        for (const TensorInfo* t : ts) if (!t) throw std::runtime_error(std::string(what) + ": missing tensors");
    };
    engine.register_kernel(id("flux2_ln_mod"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* mod = ctx.in(1); TensorInfo* out = ctx.output;
        need({x, mod, out}, "FLUX2_LN_MOD");
        const int width = int(cmd.get<uint32_t>("width", 0));
        const half* m = as_fp16_const(mod);
        // "no_shift": solo escala (la norma de Qwen-Image-2.1).
        launch_flux2_ln_mod(f32(x), cmd.get<uint32_t>("no_shift", 0) ? nullptr : m + size_t(cmd.get<uint32_t>("shift_at", 0)) * width,
                            m + size_t(cmd.get<uint32_t>("scale_at", 0)) * width, as_fp16(out), int(x->numel() / width), width,
                            cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("flux2_gated_add"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* mod = ctx.in(0); TensorInfo* y = ctx.in(1); TensorInfo* h = ctx.output;
        need({mod, y, h}, "FLUX2_GATED_ADD");
        const int width = int(cmd.get<uint32_t>("width", 0));
        launch_flux2_gated_add(f32(h), as_fp16_const(mod) + size_t(cmd.get<uint32_t>("gate_at", 0)) * width, as_fp16_const(y),
                               int(h->numel() / width), width, ctx.stream, cmd.get<uint32_t>("tanh", 0) != 0);
    });
    engine.register_kernel(id("flux2_to_f32"), [f32, need](ExecContext& ctx, const Command&) {
        TensorInfo* in = ctx.in(0); TensorInfo* out = ctx.output;
        need({in, out}, "FLUX2_TO_F32");
        launch_flux2_to_f32(as_fp16_const(in), f32(out), in->numel(), ctx.stream);
    });
    engine.register_kernel(id("flux2_swiglu"), [need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in = ctx.in(0); TensorInfo* out = ctx.output;
        need({in, out}, "FLUX2_SWIGLU");
        launch_flux2_swiglu(as_fp16_const(in) + cmd.get<uint32_t>("in_offset", 0), int(cmd.get<uint32_t>("in_stride", 0)),
                            as_fp16(out) + cmd.get<uint32_t>("out_offset", 0), int(cmd.get<uint32_t>("out_stride", 0)),
                            int(cmd.get<uint32_t>("rows", 0)), int(cmd.get<uint32_t>("half_width", 0)), ctx.stream);
    });
    engine.register_kernel(id("flux2_qk_prep"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* k = ctx.in(1); TensorInfo* v = ctx.in(2);
        TensorInfo* qn = ctx.in(3); TensorInfo* kn = ctx.in(4); TensorInfo* cos = ctx.in(5); TensorInfo* sin = ctx.in(6);
        TensorInfo* q_out = ctx.output;
        TensorInfo* k_out = ctx.registry->get(cmd.get<std::string>("k_out", ""));
        TensorInfo* v_out = ctx.registry->get(cmd.get<std::string>("v_out", ""));
        need({q, k, v, qn, kn, cos, sin, q_out, k_out, v_out}, "FLUX2_QK_PREP");
        launch_flux2_qk_prep(as_fp16_const(q) + cmd.get<uint32_t>("q_offset", 0), as_fp16_const(k) + cmd.get<uint32_t>("k_offset", 0),
                             as_fp16_const(v) + cmd.get<uint32_t>("v_offset", 0), int(cmd.get<uint32_t>("in_stride", 0)),
                             as_fp16(q_out), as_fp16(k_out), as_fp16(v_out), int(cmd.get<uint32_t>("out_stride", 0)),
                             as_fp16_const(qn), as_fp16_const(kn), f32(cos), f32(sin), int(cmd.get<uint32_t>("row0", 0)),
                             int(cmd.get<uint32_t>("rows", 0)), int(cmd.get<uint32_t>("heads", 0)),
                             int(cmd.get<uint32_t>("head_dim", 0)), cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("flux2_copy_cols"), [need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in = ctx.in(0); TensorInfo* out = ctx.output;
        need({in, out}, "FLUX2_COPY_COLS");
        const size_t width = cmd.get<uint32_t>("width", 0), rows = cmd.get<uint32_t>("rows", 0);
        if (cudaMemcpy2DAsync(as_fp16(out) + cmd.get<uint32_t>("out_offset", 0), size_t(cmd.get<uint32_t>("out_stride", 0)) * 2,
                              as_fp16_const(in), width * 2, width * 2, rows, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess)
            throw std::runtime_error("FLUX2_COPY_COLS: cudaMemcpy2DAsync");
    });
    engine.register_kernel(id("flux2_euler"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* velocity = ctx.in(0); TensorInfo* latents = ctx.output;
        TensorInfo* latents16 = ctx.registry->get(cmd.get<std::string>("latents16", ""));
        need({velocity, latents, latents16}, "FLUX2_EULER");
        launch_flux2_euler(f32(latents), as_fp16(latents16), as_fp16_const(velocity), cmd.get<float>("dt", 0.0f),
                           latents->numel(), ctx.stream);
    });
}

void register_qwen4_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };
    const auto rows_of = [](const TensorInfo* t, size_t width, const char* what) {
        if (width == 0 || t->numel() % width != 0) throw std::runtime_error(std::string(what) + ": incompatible shapes");
        return t->numel() / width;
    };
    engine.register_kernel(id("hc_rmsnorm"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
        if (!x || !w || !out) throw std::runtime_error("HC_RMSNORM: missing tensors");
        const int group = static_cast<int>(cmd.get<uint32_t>("group", 0));
        if (group <= 0 || w->numel() % group != 0) throw std::runtime_error("HC_RMSNORM: bad group");
        launch_hc_rmsnorm(as_fp16_const(x), as_fp16_const(w), as_fp16(out), rows_of(x, w->numel(), "HC_RMSNORM"),
                          group, static_cast<int>(w->numel() / group), cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("hc_expand"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* out = ctx.output;
        if (!x || !out) throw std::runtime_error("HC_EXPAND: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_hc_expand(as_fp16_const(x), as_fp16(out), rows_of(x, D, "HC_EXPAND"), n, D, ctx.stream);
    });
    engine.register_kernel(id("hc_act"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0);
        if (!x) throw std::runtime_error("HC_ACT: missing tensor");
        launch_hc_act(as_fp16(x), x->numel(), cmd.get<float>("scale", 1.0f),
                      static_cast<int>(cmd.get<uint32_t>("mode", 0)), ctx.stream);
    });
    engine.register_kernel(id("hc_mix"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* hn = ctx.in(0); TensorInfo* u = ctx.in(1); TensorInfo* out = ctx.output;
        if (!hn || !u || !out) throw std::runtime_error("HC_MIX: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_hc_mix(as_fp16_const(hn), as_fp16_const(u), as_fp16(out), rows_of(hn, size_t(n) * D, "HC_MIX"), n, D, ctx.stream);
    });
    engine.register_kernel(id("hc_inject"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* w = ctx.in(0); TensorInfo* y = ctx.in(1); TensorInfo* H = ctx.output;
        if (!w || !y || !H) throw std::runtime_error("HC_INJECT: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_hc_inject(as_fp16(H), as_fp16_const(w), as_fp16_const(y), rows_of(y, D, "HC_INJECT"), n, D, ctx.stream);
    });
    engine.register_kernel(id("ple_ngram"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* tokens = ctx.in(0); TensorInfo* hist = ctx.in(1); TensorInfo* params = ctx.in(2);
        TensorInfo* ids = ctx.output;
        if (!tokens || !hist || !params || !ids || hist->dtype != dtype::FP32() || params->dtype != dtype::INT32()) {
            throw std::runtime_error("PLE_NGRAM: needs INT32 tokens and params and an FP32 history");
        }
        launch_ple_ngram(static_cast<const int32_t*>(tokens->ptr), static_cast<float*>(hist->ptr),
                         static_cast<const int32_t*>(params->ptr), static_cast<int32_t*>(ids->ptr),
                         static_cast<int>(cmd.get<uint32_t>("seq_len", 1)), ctx.stream);
    });
    // Una por motor: el búfer de las filas cuando la tabla está en un fichero que la GPU no lee.
    auto staging = std::make_shared<PleStaging>();
    engine.register_kernel(id("ple_lookup"), [staging](ExecContext& ctx, const Command&) {
        TensorInfo* table = ctx.in(0); TensorInfo* ids = ctx.in(1); TensorInfo* out = ctx.output;
        if (!table || !ids || !out || table->shape.size() != 2) throw std::runtime_error("PLE_LOOKUP: missing tensors");
        PleTableFormat format;
        if (table->dtype == dtype::FP16()) format = PleTableFormat::FP16;
        else if (table->dtype == dtype::Q8B32()) format = PleTableFormat::Q8;
        else if (table->dtype == dtype::IQ4NLB32()) format = PleTableFormat::IQ4NL;
        else throw std::runtime_error("PLE_LOOKUP: the table must be fp16, q8_b32 or iq4nl_b32");
        if (table->host_only) {
            staging->lookup(table->ptr, table->shape[0], format, static_cast<const int32_t*>(ids->ptr), as_fp16(out),
                            out->numel(), static_cast<int>(table->shape[1]), ctx.stream);
            return;
        }
        launch_ple_lookup(table->ptr, format, static_cast<const int32_t*>(ids->ptr), as_fp16(out), out->numel(),
                          static_cast<int>(table->shape[1]), ctx.stream);
    });
    engine.register_kernel(id("ple_gate"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* kn = ctx.in(0); TensorInfo* qn = ctx.in(1); TensorInfo* v = ctx.in(2); TensorInfo* out = ctx.output;
        if (!kn || !qn || !v || !out) throw std::runtime_error("PLE_GATE: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_ple_gate(as_fp16_const(kn), as_fp16_const(qn), as_fp16_const(v), as_fp16(out),
                        rows_of(v, D, "PLE_GATE"), n, D, ctx.stream);
    });
}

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
}

} // namespace kernels
} // namespace helios
