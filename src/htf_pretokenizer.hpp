// htf_pretokenizer.hpp
// Normalización NFC y troceo previo del BPE a nivel de byte (regex de Qwen2/Qwen3).
// Va aparte del tokenizer porque solo depende de las tablas Unicode.

#pragma once

#include <string>
#include <vector>

namespace helios::htf_text {

// Composición canónica (NFC) de un texto escrito casi todo ya compuesto.
std::string nfc(const std::string& text);

// Trozos de la regex de división de Qwen2/Qwen3; el BPE solo fusiona dentro de cada uno.
std::vector<std::string> pretokenize_byte_level(const std::string& text);

} // namespace helios::htf_text
