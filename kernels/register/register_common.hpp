// kernels/register/register_common.hpp
// Lo que comparten los register_*_kernels.cpp: el acceso tipado a los tensores.

#pragma once

#include "kernels.hpp"
#include "dtype.hpp"
#include <stdexcept>
#include <string>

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

} // namespace kernels
} // namespace helios
