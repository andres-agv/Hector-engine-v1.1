// Referencia de CPU de una capa real de Gemma 4 y subida de sus tensores, para capa_real.cu.
#pragma once

#include "comun.hpp"

#include "hnf_loader.hpp"

namespace gemma4_graph_test {

const helios::TensorEntry& tensor_named(const helios::HnfLoader& loader,
                                         const std::string& name);

std::vector<uint8_t> read_bytes(const std::string& path, uint64_t offset,
                                size_t size);

std::vector<float> cpu_real_mlp_ple_tail(
    const helios::HnfLoader& loader,
    const std::string& path,
    uint32_t layer_index,
    std::vector<float> hidden,
    const std::vector<float>& ple_segment);

std::vector<float> cpu_real_layer_reference(
    const helios::HnfLoader& loader,
    const std::string& path,
    uint32_t layer_index,
    std::vector<float> hidden,
    const std::vector<float>& ple_segment);

helios::DTypeID dtype_id(const std::string& dtype);

void upload_bytes(helios::Engine& engine, const std::string& name,
                  const std::vector<uint32_t>& shape, helios::DTypeID dtype,
                  const std::vector<uint8_t>& bytes);

void upload_tensor(helios::Engine& engine, const helios::HnfLoader& loader,
                   const std::string& path, const std::string& name);

void execute_checked_fp16(helios::Engine& engine,
                          const helios::CommandBuffer& commands,
                          const std::string& label);

}  // namespace gemma4_graph_test
