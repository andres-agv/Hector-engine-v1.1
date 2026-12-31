// src/graph/graph_fuse.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: fusión de pesos
// ============================================================================
// Concatena al cargar los pesos q/k/v y gate/up separados (ver fuse_weights).

#include "graph_builder.hpp"
#include <algorithm>
#include <stdexcept>

namespace helios {

// ============================================================================
// WEIGHT FUSION — Runtime concatenation of separate weights
// ============================================================================
// For models with separate Q/K/V weights, create fused qkv_proj.weight tensors.
// For models with separate gate/up weights, create fused gate_up.weight tensors.
// This turns 3 matmuls + 0 splits → 1 matmul + 1 split (net: 2 fewer kernel launches per layer).

void GraphBuilder::fuse_weights(Engine& engine, ArchDescriptor& arch, const ModelConfig& config) {
    auto& reg = engine.tensors();
    uint32_t H = config.num_attention_heads();
    uint32_t KVH = config.num_key_value_heads();
    uint32_t HD = config.head_dim();
    uint32_t D = config.hidden_size();
    uint32_t I = config.intermediate_size();
    
    // ========================================================================
    // Fuse Q+K+V → qkv_proj (if separate)
    // ========================================================================
    if (!arch.has_fused_qkv) {
        uint32_t q_dim = H * HD;
        uint32_t k_dim = KVH * HD;
        uint32_t v_dim = KVH * HD;
        uint32_t fused_dim = q_dim + k_dim + v_dim;
        
        bool all_same_dtype = true;
        DTypeID qkv_dtype = 0;
        
        for (uint32_t i = 0; i < arch.num_layers; i++) {
            std::string q_name = W(arch, i, "attn.q_proj.weight");
            std::string k_name = W(arch, i, "attn.k_proj.weight");
            std::string v_name = W(arch, i, "attn.v_proj.weight");
            
            TensorInfo* q = reg.get(q_name);
            TensorInfo* k = reg.get(k_name);
            TensorInfo* v = reg.get(v_name);
            
            if (!q || !k || !v) continue;
            
            if (i == 0) qkv_dtype = q->dtype;
            if (k->dtype != qkv_dtype || v->dtype != qkv_dtype) {
                all_same_dtype = false;
                break;
            }
        }
        
        if (all_same_dtype && qkv_dtype != 0) {
            // CRITICAL: Cannot fuse quantized tensors by simple byte concatenation!
            // HQ4.1/HQ5.1 data is organized in superblocks per-row. Concatenating
            // Q_blob + K_blob + V_blob does NOT produce a valid [Q+K+V, K] quantized tensor.
            // The dequant kernel would index into wrong rows.
            // Only fuse FP16/FP32 tensors where rows are simple contiguous memory.
            bool is_quantized = dtype_is_quantized(qkv_dtype);
            
            if (is_quantized) {
                // printf("  [FUSE] Skipping QKV fusion for quantized dtype=%s (superblock layout incompatible)\n",
                //        dtype_name(qkv_dtype));
            } else {
            // printf("  [FUSE] Fusing Q+K+V weights → qkv_proj (%d layers, dtype=%s)\n",
            //        arch.num_layers, dtype_name(qkv_dtype));
            
            for (uint32_t i = 0; i < arch.num_layers; i++) {
                std::string q_name = W(arch, i, "attn.q_proj.weight");
                std::string k_name = W(arch, i, "attn.k_proj.weight");
                std::string v_name = W(arch, i, "attn.v_proj.weight");
                std::string fused_name = W(arch, i, "attn.qkv_proj.weight");
                
                TensorInfo* q = reg.get(q_name);
                TensorInfo* k = reg.get(k_name);
                TensorInfo* v = reg.get(v_name);
                
                if (!q || !k || !v) continue;
                
                // Allocate fused tensor
                size_t fused_bytes = q->size_bytes + k->size_bytes + v->size_bytes;
                void* fused_ptr = nullptr;
                cudaMalloc(&fused_ptr, fused_bytes);
                
                // Copy Q, K, V contiguously
                uint8_t* dst = static_cast<uint8_t*>(fused_ptr);
                cudaMemcpy(dst, q->ptr, q->size_bytes, cudaMemcpyDeviceToDevice);
                dst += q->size_bytes;
                cudaMemcpy(dst, k->ptr, k->size_bytes, cudaMemcpyDeviceToDevice);
                dst += k->size_bytes;
                cudaMemcpy(dst, v->ptr, v->size_bytes, cudaMemcpyDeviceToDevice);
                
                // Register fused tensor
                TensorInfo fused;
                fused.ptr = fused_ptr;
                fused.shape = {fused_dim, (uint32_t)(q->shape.size() > 1 ? q->shape[1] : D)};
                fused.dtype = qkv_dtype;
                fused.size_bytes = fused_bytes;
                fused.owns_memory = true;
                reg.register_tensor(fused_name, fused);
            }
            
            // Fuse biases too if present
            if (arch.has_qkv_bias) {
                for (uint32_t i = 0; i < arch.num_layers; i++) {
                    std::string qb = W(arch, i, "attn.q_proj.bias");
                    std::string kb = W(arch, i, "attn.k_proj.bias");
                    std::string vb = W(arch, i, "attn.v_proj.bias");
                    std::string fb = W(arch, i, "attn.qkv_proj.bias");
                    
                    TensorInfo* q = reg.get(qb);
                    TensorInfo* k = reg.get(kb);
                    TensorInfo* v = reg.get(vb);
                    
                    if (!q || !k || !v) continue;
                    
                    size_t fused_bytes = q->size_bytes + k->size_bytes + v->size_bytes;
                    void* fused_ptr = nullptr;
                    cudaMalloc(&fused_ptr, fused_bytes);
                    
                    uint8_t* dst = static_cast<uint8_t*>(fused_ptr);
                    cudaMemcpy(dst, q->ptr, q->size_bytes, cudaMemcpyDeviceToDevice);
                    dst += q->size_bytes;
                    cudaMemcpy(dst, k->ptr, k->size_bytes, cudaMemcpyDeviceToDevice);
                    dst += k->size_bytes;
                    cudaMemcpy(dst, v->ptr, v->size_bytes, cudaMemcpyDeviceToDevice);
                    
                    TensorInfo fused;
                    fused.ptr = fused_ptr;
                    fused.shape = {fused_dim};
                    fused.dtype = q->dtype;
                    fused.size_bytes = fused_bytes;
                    fused.owns_memory = true;
                    reg.register_tensor(fb, fused);
                }
            }
            
            arch.has_fused_qkv = true;
            // printf("  [FUSE] ✓ QKV fusion complete\n");
            } // end else (non-quantized)
        }
    }
    
    // ========================================================================
    // Fuse gate+up → gate_up (if separate)
    // ========================================================================
    if (!arch.has_fused_gate_up && arch.has_gate) {
        DTypeID gate_dtype = 0;
        bool ok = true;
        
        for (uint32_t i = 0; i < arch.num_layers && ok; i++) {
            std::string g = W(arch, i, "mlp." + arch.mlp_gate_name + ".weight");
            std::string u = W(arch, i, "mlp." + arch.mlp_up_name + ".weight");
            TensorInfo* gt = reg.get(g);
            TensorInfo* ut = reg.get(u);
            if (!gt || !ut) { ok = false; break; }
            if (i == 0) gate_dtype = gt->dtype;
            if (gt->dtype != gate_dtype || ut->dtype != gate_dtype) ok = false;
        }
        
        if (ok && gate_dtype != 0) {
            bool is_quantized = dtype_is_quantized(gate_dtype);
            
            if (is_quantized) {
                // printf("  [FUSE] Skipping gate+up fusion for quantized dtype=%s\n",
                //        dtype_name(gate_dtype));
            } else {
            // printf("  [FUSE] Fusing gate+up → gate_up (%d layers, dtype=%s)\n",
            //        arch.num_layers, dtype_name(gate_dtype));
            
            for (uint32_t i = 0; i < arch.num_layers; i++) {
                std::string g_name = W(arch, i, "mlp." + arch.mlp_gate_name + ".weight");
                std::string u_name = W(arch, i, "mlp." + arch.mlp_up_name + ".weight");
                std::string fused_name = W(arch, i, "mlp.gate_up.weight");
                
                TensorInfo* gt = reg.get(g_name);
                TensorInfo* ut = reg.get(u_name);
                
                if (!gt || !ut) continue;
                
                size_t fused_bytes = gt->size_bytes + ut->size_bytes;
                void* fused_ptr = nullptr;
                cudaMalloc(&fused_ptr, fused_bytes);
                
                uint8_t* dst = static_cast<uint8_t*>(fused_ptr);
                cudaMemcpy(dst, gt->ptr, gt->size_bytes, cudaMemcpyDeviceToDevice);
                dst += gt->size_bytes;
                cudaMemcpy(dst, ut->ptr, ut->size_bytes, cudaMemcpyDeviceToDevice);
                
                uint32_t K_dim = gt->shape.size() > 1 ? gt->shape[1] : D;
                TensorInfo fused;
                fused.ptr = fused_ptr;
                fused.shape = {2 * I, K_dim};
                fused.dtype = gate_dtype;
                fused.size_bytes = fused_bytes;
                fused.owns_memory = true;
                reg.register_tensor(fused_name, fused);
            }
            
            arch.has_fused_gate_up = true;
            arch.mlp_gate_name = "gate_up";
            // printf("  [FUSE] ✓ gate_up fusion complete\n");
            } // end else (non-quantized)
        }
    }
}

} // namespace helios
