// kernels/register_memory_kernels.cpp
// Registro de las ops de memoria (embedding, scatter, split) y del MoE.

#include "register_common.hpp"
#include "optype.hpp"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>

namespace helios {
namespace kernels {

// ============================================================================
// MEMORY KERNEL REGISTRATION
// ============================================================================

static bool moe_expert_dtype(const TensorInfo& tensor) {
    return tensor.dtype == dtype::FP16() || tensor.dtype == dtype::HQ44() || tensor.dtype == dtype::HQ52() ||
           tensor.dtype == dtype::NVFP4() || tensor.dtype == dtype::MXFP8();
}

static MoeWeights moe_weights(const TensorInfo& tensor) {
    if (tensor.dtype == dtype::HQ44()) return MoeWeights::HQ44;
    if (tensor.dtype == dtype::HQ52()) return MoeWeights::HQ52;
    if (tensor.dtype == dtype::NVFP4()) return MoeWeights::NVFP4;
    if (tensor.dtype == dtype::MXFP8()) return MoeWeights::MXFP8;
    return MoeWeights::FP16;
}

// El factor FP32 por experto de unos expertos NVFP4 va al lado de su peso, [E] en VRAM:
// `….moe.experts.gate_up.weight` → `….moe.expert_factors.gate_up` (fuera de `.moe.experts.` para que la
// caché de expertos no lo tome por uno). Se busca por el nombre del comando para no mover las entradas.
static const float* moe_factor(const ExecContext& ctx, const Command& cmd, size_t input, const TensorInfo& weights) {
    if (weights.dtype != dtype::NVFP4()) return nullptr;
    std::string name = cmd.inputs.at(input);
    const std::string experts = ".moe.experts.", suffix = ".weight";
    const size_t at = name.find(experts);
    if (at != std::string::npos) name.replace(at, experts.size(), ".moe.expert_factors.");
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        name.resize(name.size() - suffix.size());
    }
    const TensorInfo* factor = ctx.tensors.get(name);
    if (!factor || factor->dtype != dtype::FP32() || factor->numel() != weights.shape.at(0)) {
        throw std::runtime_error("MOE_EXPERTS: " + cmd.inputs.at(input) + " es NVFP4 y le falta su factor por experto (" + name + ")");
    }
    return static_cast<const float*>(factor->ptr);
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


// La activación de los expertos que pide el comando: `silu` 0 (GELU), 1 (SiLU) o 2 (Inkling 2, con
// `gate_cap` y `up_cap`).
static MoeActivation moe_activation(const Command& cmd) {
    const uint32_t kind = cmd.get<uint32_t>("silu", 0);
    if (kind == 2) return MoeActivation::inkling(cmd.get<float>("gate_cap", 0.0f), cmd.get<float>("up_cap", 0.0f));
    return MoeActivation(kind != 0);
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
            throw std::runtime_error("MOE_EXPERTS: experts must be FP16, HQ44, HQ52, NVFP4 or MXFP8");
        }
        const MoeExpertShape shape = moe_expert_shape(*input, *gate_up, *down, *output);
        MoeExpertCache cache;
        const MoeFactors factors{moe_factor(ctx, cmd, 3, *gate_up), moe_factor(ctx, cmd, 4, *down)};
        const uint32_t hidden = shape.hidden;
        const size_t tokens = input->numel() / hidden;
        if (tokens == 0 || indices->numel() % tokens != 0 ||
            indices->numel() != weights->numel()) {
            throw std::runtime_error("MOE_EXPERTS: indices and weights must be [tokens, top_k]");
        }
        run_moe_experts_reference(
            as_fp16_const(input), as_i32(indices), static_cast<const float*>(weights->ptr),
            gate_up->ptr, moe_weights(*gate_up), down->ptr, moe_weights(*down),
            as_fp16(output), static_cast<int>(tokens), static_cast<int>(shape.experts),
            static_cast<int>(indices->numel() / tokens), static_cast<int>(hidden),
            static_cast<int>(shape.inner), static_cast<int>(shape.physical), ctx.stream,
            moe_activation(cmd), moe_cache(ctx, 5, false, cache) ? &cache : nullptr, factors);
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
            throw std::runtime_error("MOE_EXPERTS_DECODE: experts must be FP16, HQ44, HQ52, NVFP4 or MXFP8");
        }
        const MoeFactors factors{moe_factor(ctx, cmd, 3, *gate_up), moe_factor(ctx, cmd, 4, *down)};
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
            gate_up->ptr, moe_weights(*gate_up), down->ptr, moe_weights(*down),
            as_fp16(gate_up_scratch), as_fp16(hidden_scratch), as_fp16(rows_scratch), as_fp16(output),
            static_cast<int>(top_k), static_cast<int>(shape.hidden), static_cast<int>(shape.inner),
            static_cast<int>(shape.physical), ctx.stream, moe_activation(cmd),
            moe_cache(ctx, 8, true, cache) ? &cache : nullptr, factors);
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

} // namespace kernels
} // namespace helios
