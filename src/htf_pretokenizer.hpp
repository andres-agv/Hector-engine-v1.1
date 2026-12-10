// htf_pretokenizer.hpp
// Normalización NFC y troceo previo del BPE a nivel de byte (regex de Qwen2/Qwen3 o de tipo o200k).
// Va aparte del tokenizer porque solo depende de las tablas Unicode.

#pragma once

#include <string>
#include <vector>

namespace helios::htf_text {

// Composición canónica (NFC) de un texto escrito casi todo ya compuesto.
std::string nfc(const std::string& text);

// Trozos de la regex de división de Qwen2/Qwen3; el BPE solo fusiona dentro de cada uno.
std::vector<std::string> pretokenize_byte_level(const std::string& text);

// Pretokenizador de tipo 3 (MiniCPM5): primero los números, en grupos de hasta tres cifras
// (\p{N}{1,3}, de izquierda a derecha), y luego el resto con la regex de Qwen (en un texto sin números
// da los mismos trozos que la de MiniCPM5, que lleva \p{N}+). Sin NFC: ese tokenizer no normaliza.
std::vector<std::string> pretokenize_digits3(const std::string& text);

// Trozos de la regex de tipo o200k (GPT-4o, Inkling 2): palabras con mayúsculas y minúsculas por
// separado y las marcas dentro de la palabra, números de 1 a 3 cifras.
std::vector<std::string> pretokenize_o200k(const std::string& text);

} // namespace helios::htf_text
