// kernels/register/register_attention_kernels.cpp
// Registro de la atención, la RoPE y la caché KV.

#include "register_common.hpp"
#include "optype.hpp"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>

namespace helios {
namespace kernels {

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
                if (kc->dtype == dtype::KV8()) {
                    // En 8 bits la K se guarda entera después de rotarla: dos lanzamientos.
                    const int32_t* d_position = dev_pos ? engine.device_cache_pos() : nullptr;
                    if (d_position) {
                        launch_qk_norm_rope_fp16_dp(as_fp16(q), as_fp16(k), as_fp16_const(qw), as_fp16_const(kw), 1, seq_len, H,
                                                    KVH, HD, rotary_dim, d_position, eps, theta, scaling_factor, ctx.stream,
                                                    positions3, axes3_limit);
                    } else {
                        launch_qk_norm_rope_fp16(as_fp16(q), as_fp16(k), as_fp16_const(qw), as_fp16_const(kw), 1, seq_len, H,
                                                 KVH, HD, rotary_dim, offset, eps, theta, scaling_factor, ctx.stream,
                                                 positions3, axes3_limit);
                    }
                    launch_kv8_store(as_fp16_const(k), as_fp16_const(v), static_cast<uint8_t*>(kc->ptr),
                                     static_cast<uint8_t*>(vc->ptr), int(seq_len), int(KVH), int(HD),
                                     int(cmd.get<uint32_t>("max_seq_len", 4096)), int(offset), d_position, ctx.stream);
                    return;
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
        
        if (cmd.get<uint32_t>("qsa_ratio", 0) &&
            (!cmd.get<uint32_t>("flash_splits", 0) || !cmd.get<uint32_t>("device_pos", 0) || !engine.has_device_cache_pos())) {
            throw std::runtime_error("ATTENTION_CACHED: QSA needs the flash decode");
        }
        const bool kv8 = k_cache->dtype == dtype::KV8();
        if (kv8 && (!cmd.get<uint32_t>("flash_splits", 0) || !cmd.get<uint32_t>("device_pos", 0) || !engine.has_device_cache_pos())) {
            throw std::runtime_error("ATTENTION_CACHED: the 8-bit KV needs the flash decode");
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
                if (!kv8 && cmd.get<uint32_t>("flash_grouped", 0) && !cmd.get<uint32_t>("qsa_ratio", 0) && device_has_m16n8k16() &&
                    num_heads == 16 && num_kv_heads == 1 && head_dim == 512 && window_size == 0 &&
                    slots >= max_seq_len) {
                    launch_attention_global_grouped_dp(
                        as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache),
                        as_fp16(output), static_cast<float*>(partials->ptr), engine.device_total_seq(),
                        scale, static_cast<int>(splits),
                        static_cast<int>(cmd.get<uint32_t>("flash_min_chunk", 64)), ctx.stream);
                    return;
                }
                // QSA del Qwen4 (qsa.cu): la lista de grupos elegidos, quinta entrada.
                const uint32_t qsa_ratio = cmd.get<uint32_t>("qsa_ratio", 0);
                TensorInfo* qsa = qsa_ratio ? ctx.in(4) : nullptr;
                if (qsa_ratio && (!qsa || qsa->dtype != dtype::INT32())) {
                    throw std::runtime_error("ATTENTION_CACHED: missing QSA list");
                }
                if (kv8) {
                    if (!launch_attention_flash_decode_kv8_dp(
                            as_fp16_const(q), static_cast<const uint8_t*>(k_cache->ptr), static_cast<const uint8_t*>(v_cache->ptr),
                            as_fp16(output), static_cast<float*>(partials->ptr), engine.device_total_seq(), num_heads,
                            num_kv_heads, head_dim, scale, window_size, int(slots), static_cast<int>(splits),
                            static_cast<int>(cmd.get<uint32_t>("flash_min_chunk", 64)), ctx.stream,
                            qsa ? static_cast<const int*>(qsa->ptr) : nullptr, int(qsa_ratio ? qsa_ratio : 4))) {
                        throw std::runtime_error("ATTENTION_CACHED: unsupported head geometry for the 8-bit KV");
                    }
                    return;
                }
                launch_attention_flash_decode_dp(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache),
                    as_fp16(output), static_cast<float*>(partials->ptr), engine.device_total_seq(),
                    num_heads, num_kv_heads, head_dim, scale, window_size,
                    cache_slots ? static_cast<int>(cache_slots) : static_cast<int>(max_seq_len),
                    static_cast<int>(splits), static_cast<int>(cmd.get<uint32_t>("flash_min_chunk", 64)),
                    ctx.stream, qsa ? static_cast<const int*>(qsa->ptr) : nullptr, int(qsa_ratio ? qsa_ratio : 4));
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
            if (k_cache->dtype == dtype::KV8()) {
                const uint32_t ratio = cmd.get<uint32_t>("qsa_ratio", 0);
                TensorInfo* mask = ratio ? ctx.in(3) : nullptr;
                if (cmd.get<uint32_t>("key_limit", 0) || (ratio && (!mask || mask->dtype != dtype::INT32() ||
                    mask->numel() < size_t(seq_new) * mask->shape.back()))) {
                    throw std::runtime_error("ATTENTION_PREFILL_CACHED: 8-bit KV with a key limit or without its QSA mask");
                }
                const uint8_t* k8 = static_cast<const uint8_t*>(k_cache->ptr);
                const uint8_t* v8 = static_cast<const uint8_t*>(v_cache->ptr);
                const int slots = int(cache_slots ? cache_slots : max_seq_len);
                if (!ratio && engine.config().attention.flash_prefill &&
                    launch_attention_prefill_flash_kv8(as_fp16_const(q), k8, v8, as_fp16(output), int(seq_new), int(past_len),
                        int(num_heads), int(num_kv_heads), int(head_dim), scale, int(window_size), ctx.stream, slots,
                        int(bidir_begin), int(bidir_end))) {
                    return;
                }
                if (!launch_attention_prefill_gemm_kv8(as_fp16_const(q), k8, v8, as_fp16(output), int(seq_new), int(past_len),
                        int(num_heads), int(num_kv_heads), int(head_dim), int(max_seq_len), scale, int(window_size), ctx.stream,
                        slots, int(bidir_begin), int(bidir_end), mask ? static_cast<const uint32_t*>(mask->ptr) : nullptr,
                        mask ? int(mask->shape.back()) : 0, int(ratio ? ratio : 4))) {
                    throw std::runtime_error("ATTENTION_PREFILL_CACHED: the 8-bit KV needs the GEMM prefill");
                }
                return;
            }
            // QSA del Qwen4 (qsa.cu): la máscara de grupos de cada fila, cuarta entrada. Solo la
            // entiende el prefill por GEMM.
            if (const uint32_t ratio = cmd.get<uint32_t>("qsa_ratio", 0)) {
                TensorInfo* mask = ctx.in(3);
                if (!mask || mask->dtype != dtype::INT32() || mask->numel() < size_t(seq_new) * mask->shape.back()) {
                    throw std::runtime_error("ATTENTION_PREFILL_CACHED: missing QSA mask");
                }
                if (!launch_attention_prefill_gemm_fp16(
                        as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                        (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                        (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots, 0, 0,
                        static_cast<const uint32_t*>(mask->ptr), (int)mask->shape.back(), (int)ratio)) {
                    throw std::runtime_error("ATTENTION_PREFILL_CACHED: the QSA mask needs the GEMM prefill");
                }
                return;
            }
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
                if ((engine.config().attention.flash_prefill || cmd.get<uint32_t>("flash", 0)) &&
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

            if (engine.config().attention.flash_prefill &&
                launch_attention_prefill_flash_fp16(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                    (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                    (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots)) {
                return;
            }
            // Tiny chunks are cheaper on the reference kernel than launching GEMMs.
            if (engine.config().attention.gemm_prefill && seq_new >= 32 &&
                launch_attention_prefill_gemm_fp16(
                    as_fp16_const(q), as_fp16_const(k_cache), as_fp16_const(v_cache), as_fp16(output),
                    (int)seq_new, (int)past_len, (int)num_heads, (int)num_kv_heads, (int)head_dim,
                    (int)max_seq_len, scale, (int)window_size, ctx.stream, (int)cache_slots)) {
                return;
            }
            // Limit automatic dispatch to the measured Gemma 12B and E4B
            // geometries. Other shapes retain the original implementation.
            const bool coalesced = engine.config().attention.coalesced_prefill &&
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
        
        if (k_cache->dtype == dtype::KV8()) {
            if (batch != 1) throw std::runtime_error("KV_CACHE_UPDATE: the 8-bit KV has no batches");
            const bool dev_pos = cmd.get<uint32_t>("device_pos", 0) && engine.has_device_cache_pos();
            launch_kv8_store(as_fp16_const(k_new), as_fp16_const(v_new), static_cast<uint8_t*>(k_cache->ptr),
                             static_cast<uint8_t*>(v_cache->ptr), seq_len, int(kv_heads), int(head_dim), int(max_seq_len),
                             int(position), dev_pos ? engine.device_cache_pos() : nullptr, ctx.stream);
            return;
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

} // namespace kernels
} // namespace helios
