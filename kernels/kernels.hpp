// kernels/kernels.hpp
// ============================================================================
// HELIOS KERNELS - Public API
// ============================================================================
// Registra todos los kernels CUDA en el Engine.
// Diseño polimórfico: kernels se registran por OpTypeID + DTypeID
//

// Las declaraciones de los lanzadores van por familias en kernels_*.hpp; este
// fichero las reúne, así que basta con seguir incluyendo kernels.hpp.

#pragma once

#include "engine.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "kernels_matmul.hpp"
#include "kernels_vision.hpp"
#include "kernels_elementwise.hpp"
#include "kernels_norm_rope.hpp"
#include "kernels_attention.hpp"
#include "kernels_memory.hpp"
#include "kernels_moe.hpp"
#include "kernels_sampling.hpp"
#include "kernels_qwen.hpp"
#include "kernels_flux2.hpp"

namespace helios {
namespace kernels {

// ============================================================================
// KERNEL REGISTRATION
// ============================================================================

// Register all available kernels
void register_all_kernels(Engine& engine);

// Register by category (for selective loading)
void register_elementwise_kernels(Engine& engine);
void register_activation_kernels(Engine& engine);
void register_norm_kernels(Engine& engine);
void register_linear_kernels(Engine& engine);    // matmul
void register_attention_kernels(Engine& engine);
void register_memory_kernels(Engine& engine);    // copy, embedding
void register_qwen35_kernels(Engine& engine);  // register_qwen_kernels.cpp
void register_qwen4_kernels(Engine& engine);
void register_flux2_kernels(Engine& engine);   // register_flux2_kernels.cpp
void register_wan22_kernels(Engine& engine);   // register_wan22_kernels.cpp
void register_inkling2_kernels(Engine& engine); // register_inkling2_kernels.cpp
void register_glimmer_kernels(Engine& engine);  // register_glimmer_kernels.cpp

} // namespace kernels
} // namespace helios
