// src/graph/graph_builder_internal.hpp
// Lo que comparten los ficheros de GraphBuilder y no forma parte de su interfaz.
#pragma once

#include <cstdint>

namespace helios {

// Sequence splits per head for the experimental decode; bounds the workspace
// independently of context length.
constexpr uint32_t kFlashDecodeSplits = 64;

} // namespace helios
